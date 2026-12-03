"""Popularidad de las bandas de la cola de DeathGrind en metal-tracker: cuántas descargas suman sus lanzamientos.

`python -m senales metal-tracker bandas` busca cada banda de la cola (en el orden de la cola), suma las
descargas de sus lanzamientos y escribe `config.RUTA_POPULARIDAD_BANDAS` (ver docs/senales.md). `buscar` usa ese
archivo para alternar el álbum de la banda más bajada con el del orden de siempre.

Solo metadatos y con la cortesía del colector (`senales.metal_tracker`): nunca pide torrents, espera entre
peticiones, se corta en HTTP 429/503 y respeta el tope de peticiones de la corrida.
"""
import json
import logging
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

import config
import registro_publicados
from senales import metal_tracker as mt

DIAS_VIGENCIA = 30       # una banda o un lanzamiento consultados hace menos de esto no se vuelven a pedir
MAX_PAGINAS_BUSQUEDA = 3  # páginas de resultados por banda (12 filas cada una)
FILAS_POR_PAGINA = 12
TOP = 10
# Un lanzamiento solo cuenta si su estilo trae alguna de estas palabras: descarta a los homónimos de otro género
# (por ejemplo "Chimo", estilo "Rock (Другой (Other))"). Es una suposición, no una regla del sitio.
PALABRAS_DE_ESTILO = ("metal", "grind", "core", "death", "black", "thrash", "doom", "sludge", "crust", "noise",
                      "punk", "gore")

registro = logging.getLogger(__name__)


def estilo_valido(estilo):
    """True si el estilo (por ejemplo "Death Metal (Doom Death Metal)") trae alguna de `PALABRAS_DE_ESTILO`."""
    texto = (estilo or "").casefold()
    return any(palabra in texto for palabra in PALABRAS_DE_ESTILO)


def cola_deathgrind():
    """Los nombres de las carpetas de la cola en el orden de hoy: cada origen de render en su orden, lo más nuevo primero."""
    import pipeline_agente  # pesado (Google, Playwright): solo cuando se usa la cola real

    return [nombre for origen in config.DIRS_ORIGEN_RENDER
            for nombre in pipeline_agente.ordenar_por_anio(pipeline_agente.listar_carpetas(origen))]


def _bandas_de_la_cola(nombres):
    """[(clave, texto de la banda)] en el orden de la cola, una vez por clave de banda."""
    vistas = {}
    for nombre in nombres:
        clave = registro_publicados.clave_banda(nombre)
        if clave and clave not in vistas:
            vistas[clave] = registro_publicados.banda(nombre)
    return list(vistas.items())


def _leer_popularidad(ruta):
    """Las bandas ya consultadas. Un archivo que falta o no se lee es un archivo vacío: se rehace."""
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:  # ValueError: JSON roto o bytes que no son UTF-8
        registro.warning("No se pudo leer %s (%s): se rehace desde cero", ruta, error)
        return {}
    guardadas = datos.get("bandas") if isinstance(datos, dict) else None
    return {k: v for k, v in guardadas.items() if isinstance(v, dict)} if isinstance(guardadas, dict) else {}


def _por_consultar(bandas_cola, guardadas, ahora):
    """Las bandas de la cola que toca consultar: primero las nunca consultadas, luego las de más de 30 días."""
    limite = ahora - timedelta(days=DIAS_VIGENCIA)
    nunca, vencidas = [], []
    for clave, nombre in bandas_cola:
        consultada = mt.fecha_iso((guardadas.get(clave) or {}).get("consultada"))
        if consultada is None:
            nunca.append((clave, nombre))
        elif consultada < limite:
            vencidas.append((clave, nombre))
    return nunca + vencidas


class _Consulta:
    """Las peticiones de una banda: sus páginas de búsqueda y las fichas que hagan falta."""

    def __init__(self, cliente, almacen):
        self.cliente = cliente
        self.almacen = almacen
        self.fichas_ilegibles_seguidas = 0
        self.almacen_cambiado = False

    def buscar(self, texto_banda):
        """Las filas de la búsqueda por nombre: hasta 3 páginas, y se corta en la primera que trae menos de 12."""
        filas = []
        for pagina in range(MAX_PAGINAS_BUSQUEDA):
            _, html = self.cliente.obtener(mt.URL_LISTADO, {
                "SearchTorrentsForm[nameTorrent]": texto_banda, "SearchTorrentsForm[page]": str(pagina),
                "SearchTorrentsForm[sort]": "date", "SearchTorrentsForm[sortType]": "DESC"})
            try:
                de_la_pagina = mt.parsear_busqueda(html)
            except mt.ErrorPagina as error:
                raise mt.ErrorSitio(
                    "metal-tracker devolvió una página de búsqueda con una estructura que no se reconoce: el diseño "
                    "cambió o pide iniciar sesión; se detiene la corrida en vez de guardar ceros") from error
            filas.extend(de_la_pagina)
            if len(de_la_pagina) < FILAS_POR_PAGINA:
                break
        return filas

    def lanzamiento(self, id_lanzamiento, ahora):
        """La entrada del almacén de un lanzamiento: la guardada si tiene menos de 30 días, si no la pide y la guarda."""
        entrada = self.almacen.lanzamientos.get(str(id_lanzamiento))
        foto = mt.ultima_foto(entrada) if entrada else None
        if foto and entrada.get("descargas") is not None and foto[0] > ahora - timedelta(days=DIAS_VIGENCIA):
            return entrada
        estado, html = self.cliente.obtener(mt.url_lanzamiento(id_lanzamiento), permitir_404=True)
        if estado == 404:
            registro.warning("Lanzamiento %s: la página ya no existe, se omite", id_lanzamiento)
            return None
        try:
            datos = mt.parsear_lanzamiento(html, id_lanzamiento)
        except mt.ErrorPagina as error:
            self.fichas_ilegibles_seguidas += 1
            registro.warning("Lanzamiento %s: página ilegible (%s)", id_lanzamiento, error)
            if self.fichas_ilegibles_seguidas >= mt.FALLOS_SEGUIDOS_MAX:
                raise mt.ErrorSitio(
                    f"metal-tracker devolvió {mt.FALLOS_SEGUIDOS_MAX} fichas seguidas con una estructura que no se "
                    "reconoce: el diseño del sitio cambió o pide iniciar sesión; se detiene la corrida") from error
            return None
        self.fichas_ilegibles_seguidas = 0
        self.almacen_cambiado = True
        return mt.guardar_lanzamiento(self.almacen, datos, ahora)

    def consultar(self, texto_banda, ahora):
        """El resultado de una banda: `{"banda", "descargas", "lanzamientos", "estilo"}` (sin la fecha)."""
        buscada = registro_publicados.clave_banda(mt.quitar_parentesis(texto_banda))
        propios, ids = [], set()
        for fila in self.buscar(mt.quitar_parentesis(texto_banda)):
            if (fila["banda"] and registro_publicados.clave_banda(fila["banda"]) == buscada
                    and estilo_valido(fila["estilo"]) and fila["id"] not in ids):
                ids.add(fila["id"])
                propios.append(fila)
        descargas, lanzamientos, estilos = 0, 0, Counter()
        for fila in propios:
            entrada = self.lanzamiento(fila["id"], ahora)
            if entrada is None:
                continue
            lanzamientos += 1
            descargas += entrada.get("descargas") or 0
            estilos[entrada.get("estilo") or fila["estilo"]] += 1
        estilo = estilos.most_common(1)[0][0] if estilos else ""
        return {"banda": texto_banda, "descargas": descargas, "lanzamientos": lanzamientos, "estilo": estilo}


def consultar_bandas(pedir=None, dormir=None, ahora=None, listar_cola=None, ruta_popularidad=None, ruta_almacen=None,
                     max_peticiones=mt.MAX_PETICIONES):
    """Una corrida: busca en metal-tracker las bandas de la cola que faltan o tienen más de 30 días y escribe su popularidad.

    - `listar_cola() -> [nombre de carpeta]` en el orden de la cola (por defecto `cola_deathgrind`). Las bandas
      se toman en ese orden, una vez por `clave_banda`: primero las nunca consultadas, luego las vencidas.
    - `pedir(url, datos=None) -> (código, html)`, `dormir(segundos)` y `ahora` (None, un datetime con zona o una
      función que lo devuelve) como en `metal_tracker.recolectar`.
    - `ruta_popularidad`: por defecto `config.RUTA_POPULARIDAD_BANDAS`. `ruta_almacen`: el de los lanzamientos,
      por defecto el del colector: lo que se pide aquí queda ahí, y `tendencias` también lo ve.
    - Se escribe el archivo de popularidad (atómico) después de cada banda: una corrida cortada conserva lo hecho.
      Al llegar a `max_peticiones` termina sin error y la banda a medias no se escribe (se rehace entera después).
      En HTTP 429/503 u otro error del sitio levanta `ErrorSitio`, sin reintentar, y deja guardado lo anterior.

    Devuelve un resumen: consultadas, encontradas (con lanzamientos), pendientes, peticiones, limite_alcanzado,
    total_cola (bandas distintas) y top (las 10 bandas de la cola con más descargas).
    """
    if max_peticiones < 1:
        raise ValueError("max_peticiones debe ser al menos 1")
    ruta_popularidad = Path(ruta_popularidad or config.RUTA_POPULARIDAD_BANDAS)
    almacen = mt.Almacen(ruta_almacen or mt.RUTA_ALMACEN)
    cliente = mt.Cliente(pedir or mt.pedir_http, dormir or time.sleep, max_peticiones)
    bandas_cola = _bandas_de_la_cola((listar_cola or cola_deathgrind)())
    guardadas = _leer_popularidad(ruta_popularidad)
    pendientes = _por_consultar(bandas_cola, guardadas, mt.resolver_ahora(ahora))
    resumen = {"consultadas": 0, "encontradas": 0, "pendientes": 0, "peticiones": 0, "limite_alcanzado": False,
               "total_cola": len(bandas_cola), "top": []}
    consulta = _Consulta(cliente, almacen)
    try:
        for clave, texto_banda in pendientes:
            momento = mt.resolver_ahora(ahora)
            try:
                resultado = consulta.consultar(texto_banda, momento)
            except mt.TopeDePeticiones:
                resumen["limite_alcanzado"] = True
                registro.warning("Se llegó al tope de %d peticiones de esta corrida", max_peticiones)
                break
            resultado["consultada"] = momento.isoformat(timespec="seconds")
            guardadas[clave] = resultado
            if consulta.almacen_cambiado:   # primero las fichas: si se corta, la banda se rehace sin pedirlas otra vez
                almacen.guardar()
                consulta.almacen_cambiado = False
            mt.escribir_json_atomico(ruta_popularidad, {
                "actualizado": momento.isoformat(timespec="seconds"), "bandas": guardadas})
            resumen["consultadas"] += 1
            resumen["encontradas"] += 1 if resultado["lanzamientos"] else 0
            registro.info("%s: %d lanzamiento(s), %d descargas", texto_banda, resultado["lanzamientos"],
                          resultado["descargas"])
    finally:
        if consulta.almacen_cambiado:       # también al fallar o al topar: lo ya bajado no se pierde
            almacen.guardar()
    resumen["pendientes"] = len(pendientes) - resumen["consultadas"]
    resumen["peticiones"] = cliente.peticiones
    en_la_cola = {clave for clave, _ in bandas_cola}
    ranking = sorted((v for k, v in guardadas.items() if k in en_la_cola and v.get("descargas")),
                     key=lambda v: (-v["descargas"], v.get("banda", "")))
    resumen["top"] = ranking[:TOP]
    return resumen
