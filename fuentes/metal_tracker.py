"""Qué lanzamiento de metal-tracker se le ofrece al usuario, y cómo se baja su portada.

`siguiente_candidato` recorre el listado "All torrents" del más nuevo al más viejo y devuelve el primer
lanzamiento que cumple todos los filtros (2026-12-04: «tienen que ser albumes mas recientes para no perder
tiempo»; los demás son las reglas que ya aplican a la cola):

1. reciente: del año de `hoy` o del anterior;
2. estilo: el principal o un adicional contiene el nombre de un género de `generos_activos.txt`, y ninguno
   contiene "porn" (el 2026-12-02 el canal recibió un strike por un álbum de porngrind);
3. formato: "320 mp3" o "FLAC" y nada más (no "YouTube rip", no "VBR spectre", no video);
4. no está ya publicado, ni es de una banda de `lista_negra_bandas.txt` (solo se lee, jamás se edita), ni está
   ya en una carpeta de la cola (`config.DIRS_ORIGEN_RENDER` y `config.DIR_METAL_TRACKER`);
5. su id no está en `config.METAL_TRACKER_OFRECIDOS`: lo que el servicio ya ofreció, saltó o bajó (`anotar`).

Solo lee páginas públicas de metadatos (listado y ficha) con el cliente de `senales.metal_tracker`: su espera
entre peticiones, su tope y su corte en HTTP 429/503. Nunca pide un `/torrents/download/`: eso es de otro módulo.
La única otra petición es la imagen de la portada (`bajar_portada`), con su propia guarda.

El listado ya trae año, formato y estilo de cada fila: con eso se descartan los lanzamientos sin pedir su ficha
(una petición cada 3,5 s). La ficha se pide solo para las filas que el listado no descarta, y sus datos son los
que mandan: se vuelven a aplicar todos los filtros.
"""
import http.client
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path

import config
import registro_publicados
from senales import metal_tracker as mt

RUTA_GENEROS = config.PROJECT_ROOT / "generos_activos.txt"
ESTADOS = ("ofrecido", "saltado", "descargado", "ya_en_youtube")
FORMATOS_VALIDOS = ("320 mp3", "flac")
FILAS_POR_PAGINA = 12
EXTENSIONES_PORTADA = (".jpg", ".jpeg", ".png", ".webp")
MAX_BYTES_PORTADA = 10_000_000  # el tope de una foto en Telegram

registro = logging.getLogger(__name__)
_CANDADO_OFRECIDOS = threading.Lock()  # leer y escribir los ofrecidos es una sola operación


def _decir(mensaje):
    print(f"[metal-tracker] {mensaje}", flush=True)


# --- análisis de las páginas -------------------------------------------------------------------------

def _campos_de_las_filas(html):
    """{id: {"anio", "formato"}} de cada fila del listado. Lo que la fila no trae queda en None."""
    campos = {}
    for fragmento in re.split(r'(?=<div\b[^>]*\bclass="smallalbum")', html)[1:]:
        id_fila = re.search(r'\bid="torrent(\d+)"', fragmento[:400])
        if not id_fila:
            continue
        detalle = fragmento.split("Type:", 1)[-1]  # lo que va después del título: el título puede traer cualquier texto
        anio = re.search(r"Year:\s*((?:19|20)\d{2})\b", detalle)
        formato = re.search(r"Format:([^<]*)", detalle)
        campos[int(id_fila.group(1))] = {
            "anio": int(anio.group(1)) if anio else None,
            "formato": re.sub(r"\s+", " ", formato.group(1)).strip() or None if formato else None,
        }
    return campos


def parsear_filas_listado(html):
    """Las filas de una página del listado: `[{"id", "titulo", "anio", "formato", "estilo"}]`, en su orden.

    El `estilo` es el texto de "Style:" tal cual ("Sympho Death Metal (Black Metal)": el principal y, entre
    paréntesis, los adicionales). Lo que una fila no trae (las discografías no tienen año) queda en None.
    Una página que no es un listado (sin su tabla) levanta `ErrorPagina`; un listado sin filas da `[]`.
    """
    filas = mt.parsear_busqueda(html)
    campos = _campos_de_las_filas(html)
    return [{"id": fila["id"], "titulo": fila["titulo"], "anio": campos.get(fila["id"], {}).get("anio"),
             "formato": campos.get(fila["id"], {}).get("formato"), "estilo": fila["estilo"]} for fila in filas]


def parsear_portada(html):
    """La URL absoluta de la portada de una ficha, o None si la página no trae ninguna.

    Prefiere la imagen grande (el enlace del bloque de la portada, `/torrents/images/<id>0.jpg`) y, si no la
    hay, la miniatura de la página (`/cache_images/details/...`). Solo mira el bloque `torrent_cover_main`: las
    otras imágenes de la página son de "similares" y de la descripción.
    """
    bloque = re.search(r"""<div\b[^>]*\bclass=['"]torrent_cover_main['"][^>]*>(.*?)</div>""", html, flags=re.DOTALL)
    if not bloque:
        return None
    enlace = re.search(r'<a\b[^>]*\bhref="([^"]+)"', bloque.group(1))
    imagen = re.search(r'<img\b[^>]*\bsrc="([^"]+)"', bloque.group(1))
    for encontrado in (enlace, imagen):
        if encontrado:
            ruta = encontrado.group(1).strip()
            if urllib.parse.urlsplit(ruta).path.lower().endswith(EXTENSIONES_PORTADA):
                return urllib.parse.urljoin(mt.BASE_URL + "/", ruta)
    return None


# --- nombres y ofrecidos -----------------------------------------------------------------------------

def nombre_album(datos):
    """"Banda - Álbum (año)" como se nombran las carpetas de la cola, de un candidato o de una fila del listado.

    Sin la etiqueta de país de la banda ("Suppuration(UKR)") ni el "(Lossless)" del álbum: no son parte del
    nombre con el que el álbum se publica. Sin año, sin el paréntesis final.
    """
    banda = mt.quitar_parentesis(datos["banda"])
    album = re.sub(r"\s*\(\s*lossless\s*\)\s*$", "", datos["album"], flags=re.IGNORECASE).strip() or datos["album"]
    return f"{banda} - {album} ({datos['anio']})" if datos.get("anio") else f"{banda} - {album}"


def leer_ofrecidos():
    """Los ids ya anotados: `{"<id>": {"estado", "fecha"}}`. Un archivo que falta es un registro vacío.

    Un archivo ilegible (JSON roto, otra forma) tampoco tumba nada: se trata como vacío y se dice en español.
    """
    ruta = Path(config.METAL_TRACKER_OFRECIDOS)
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:  # ValueError: JSON roto o bytes que no son UTF-8
        _decir(f"no se pudo leer {ruta} ({error}): se trata como vacío; los ids ya ofrecidos podrían repetirse")
        return {}
    if not isinstance(datos, dict):
        _decir(f"{ruta} no es un objeto JSON: se trata como vacío; los ids ya ofrecidos podrían repetirse")
        return {}
    return {clave: valor for clave, valor in datos.items() if isinstance(valor, dict)}


def anotar(id_lanzamiento, estado):
    """Anota el id con su estado ("ofrecido", "saltado", "descargado" o "ya_en_youtube") y la fecha, sin tocar los demás.

    Se escribe a un temporal junto al archivo y se renombra: un corte deja el registro anterior entero.
    """
    if estado not in ESTADOS:
        raise ValueError(f"estado desconocido: {estado!r} (opciones: {', '.join(ESTADOS)})")
    clave = str(int(id_lanzamiento))
    with _CANDADO_OFRECIDOS:
        datos = leer_ofrecidos()
        datos[clave] = {"estado": estado, "fecha": datetime.now().astimezone().isoformat(timespec="seconds")}
        mt.escribir_json_atomico(config.METAL_TRACKER_OFRECIDOS, datos)


def leer_generos(ruta=None):
    """Los nombres de `generos_activos.txt` (tabuladores: ID, Articulos, Nombre), sin el encabezado."""
    texto = Path(ruta or RUTA_GENEROS).read_text(encoding="utf-8")
    nombres = (linea.rstrip("\r").split("\t") for linea in texto.split("\n"))
    return [columnas[2].strip() for columnas in nombres
            if len(columnas) >= 3 and columnas[2].strip() and columnas[2].strip().casefold() != "nombre"]


# --- los filtros -------------------------------------------------------------------------------------

def _pipeline():
    import pipeline_agente  # pesado (Google, Playwright): solo cuando se usa la cola real

    return pipeline_agente


def _datos_de_fila(fila):
    """Una fila del listado con la forma de los datos de una ficha (lo que no trae queda en None)."""
    banda, separador, album = fila["titulo"].partition(" - ")
    return {"id": fila["id"], "banda": banda.strip() if separador and banda.strip() else None,
            "album": album.strip() if separador else fila["titulo"], "anio": fila["anio"],
            "formato": fila["formato"], "estilo": fila["estilo"], "estilos_extra": []}


class _Filtros:
    """Todo lo que se lee una vez por búsqueda: el registro, la lista negra, las colas, los ofrecidos y los géneros."""

    def __init__(self, hoy, generos):
        pipeline = _pipeline()
        self.anio_minimo = hoy.year - 1
        self.generos = [genero.casefold() for genero in generos]
        self.palabras_bloqueadas = tuple(palabra.casefold() for palabra in pipeline.PALABRAS_GENERO_BLOQUEADO)
        self.publicados = registro_publicados.leer(pipeline.REGISTRO_PUBLICADOS)
        # Se lee en cada búsqueda, como en el servicio: agregar una banda no necesita reiniciar nada.
        self.bandas_negras = registro_publicados.leer_bandas(pipeline.LISTA_NEGRA_BANDAS)
        carpetas = (nombre for origen in (*config.DIRS_ORIGEN_RENDER, config.DIR_METAL_TRACKER)
                    for nombre in pipeline.listar_carpetas(Path(origen)))
        self.en_cola = {registro_publicados.clave(nombre) for nombre in carpetas} - {None}
        self.ofrecidos = leer_ofrecidos()

    def motivo_descarte(self, datos, definitivo):
        """Por qué el lanzamiento no se ofrece, o None si pasa.

        Con `definitivo` falso (una fila del listado) un dato que falta no descarta: la ficha lo dirá. Con
        `definitivo` verdadero (la ficha) un dato que falta descarta: sin año no se sabe que sea reciente.
        """
        if str(datos["id"]) in self.ofrecidos:
            return "ya anotado (ofrecido, saltado, descargado o ya en YouTube)"
        anio = datos.get("anio")
        if anio is None:
            if definitivo:
                return "sin año"
        elif anio < self.anio_minimo:
            return f"de {anio}: no es reciente"
        formato = re.sub(r"\s+", " ", datos.get("formato") or "").strip().casefold()
        if not formato:
            if definitivo:
                return "sin formato"
        elif formato not in FORMATOS_VALIDOS:
            return f"formato {datos['formato']!r}"
        estilos = [e.casefold() for e in (datos.get("estilo"), *(datos.get("estilos_extra") or ())) if e]
        if not estilos:
            if definitivo:
                return "sin estilo"
        else:
            if any(palabra in estilo for palabra in self.palabras_bloqueadas for estilo in estilos):
                return f"estilo bloqueado ({datos.get('estilo')})"
            if not any(genero in estilo for genero in self.generos for estilo in estilos):
                return f"estilo fuera de los géneros activos ({datos.get('estilo')})"
        if not datos.get("banda"):
            return "sin banda en el título" if definitivo else None
        nombre = nombre_album(datos)
        if registro_publicados.clave_banda(nombre) in self.bandas_negras:
            return "banda de la lista negra"
        if self.publicados.buscar(nombre) is not None:
            return "ya publicado"
        if registro_publicados.clave(nombre) in self.en_cola:
            return "ya está en una carpeta de la cola"
        return None


# --- la selección ------------------------------------------------------------------------------------

def _pedir_listado(cliente, pagina):
    # Un GET con la página devuelve siempre la 1 sin avisar: el listado solo se pagina con este POST.
    _, html = cliente.obtener(mt.URL_LISTADO, {
        "SearchTorrentsForm[page]": str(pagina), "SearchTorrentsForm[sort]": "date",
        "SearchTorrentsForm[sortType]": "DESC"})
    try:
        return parsear_filas_listado(html)
    except mt.ErrorPagina as error:
        raise mt.ErrorSitio(
            "metal-tracker devolvió un listado con una estructura que no se reconoce: el diseño cambió o pide "
            "iniciar sesión; no se ofrece nada") from error


def _candidato(datos, html):
    campos = ("id", "banda", "album", "anio", "estilo", "estilos_extra", "pais", "formato", "tamano", "descargas",
              "agregado")
    return {**{campo: datos[campo] for campo in campos}, "url": mt.url_lanzamiento(datos["id"]),
            "portada_url": parsear_portada(html)}


def siguiente_candidato(cliente=None, hoy=None, max_paginas=5):
    """El primer lanzamiento del listado (el más nuevo primero) que pasa todos los filtros, o None.

    - `cliente`: un `senales.metal_tracker.Cliente` (por defecto uno real, con su espera y su tope).
    - `hoy`: una fecha; son recientes los lanzamientos de su año y del anterior (por defecto, hoy).
    - `max_paginas`: cuántas páginas del listado se miran como máximo (12 lanzamientos cada una).

    Devuelve un dict: id, banda, album, anio, estilo, estilos_extra, pais, formato, tamano, descargas, agregado
    (ISO con el UTC+3 del sitio), url (la ficha) y portada_url (None si la ficha no trae portada). No anota
    el id: quien lo ofrece llama `anotar(id, "ofrecido")`.

    Un registro de ofrecidos ilegible se trata como vacío y se avisa. Sin lista de géneros o al llegar al tope
    de peticiones devuelve None y lo dice. El sitio que corta (HTTP 429/503) o que cambió de estructura levanta
    `ErrorSitio`: quien llama decide cuándo reintentar.
    """
    if max_paginas < 1:
        raise ValueError("max_paginas debe ser al menos 1")
    hoy = hoy or date.today()
    try:
        generos = leer_generos()
    except (OSError, ValueError) as error:
        _decir(f"no se pudo leer la lista de géneros {RUTA_GENEROS} ({error}): no se ofrece nada")
        return None
    if not generos:
        _decir(f"{RUTA_GENEROS} no tiene géneros: no se ofrece nada")
        return None
    filtros = _Filtros(hoy, generos)
    cliente = cliente or mt.Cliente(mt.pedir_http, time.sleep, max_paginas * (FILAS_POR_PAGINA + 1))
    vistos, ilegibles_seguidas = set(), 0
    try:
        for pagina in range(max_paginas):
            filas = _pedir_listado(cliente, pagina)
            if not filas:
                if pagina == 0:
                    raise mt.ErrorSitio("metal-tracker devolvió un listado sin lanzamientos: ¿cambió el diseño del sitio?")
                break
            for fila in filas:
                if fila["id"] in vistos:
                    continue
                vistos.add(fila["id"])
                motivo = filtros.motivo_descarte(_datos_de_fila(fila), definitivo=False)
                if motivo:
                    registro.info("Lanzamiento %s (%s) descartado en el listado: %s", fila["id"], fila["titulo"], motivo)
                    continue
                estado, html = cliente.obtener(mt.url_lanzamiento(fila["id"]), permitir_404=True)
                if estado == 404:
                    registro.warning("Lanzamiento %s: la página ya no existe, se omite", fila["id"])
                    continue
                try:
                    datos = mt.parsear_lanzamiento(html, fila["id"])
                except mt.ErrorPagina as error:
                    ilegibles_seguidas += 1
                    _decir(f"lanzamiento {fila['id']}: página ilegible ({error}), se omite")
                    if ilegibles_seguidas >= mt.FALLOS_SEGUIDOS_MAX:
                        raise mt.ErrorSitio(
                            f"metal-tracker devolvió {mt.FALLOS_SEGUIDOS_MAX} fichas seguidas con una estructura que "
                            "no se reconoce: el diseño del sitio cambió o pide iniciar sesión") from error
                    continue
                ilegibles_seguidas = 0
                motivo = filtros.motivo_descarte(datos, definitivo=True)
                if motivo:
                    registro.info("Lanzamiento %s (%s) descartado en la ficha: %s", fila["id"], fila["titulo"], motivo)
                    continue
                return _candidato(datos, html)
    except mt.TopeDePeticiones:
        _decir(f"se llegó al tope de {cliente.max_peticiones} peticiones: no se ofrece nada en esta vuelta")
    return None


# --- la portada --------------------------------------------------------------------------------------

def validar_url_portada(url):
    """Solo la imagen https del propio sitio: levanta ValueError con cualquier otra cosa.

    La portada de una ficha vive en el mismo host que la ficha (`/torrents/images/...` y `/cache_images/...`).
    Nunca un host ajeno, nunca una ruta de `/download/` y nunca algo que no sea una imagen.
    """
    partes = urllib.parse.urlsplit(url)
    if (partes.scheme != "https" or partes.netloc.lower() != mt.HOST or partes.query or partes.fragment
            or "/download/" in partes.path.lower() or ".." in partes.path.split("/")
            or not partes.path.lower().endswith(EXTENSIONES_PORTADA)):
        raise ValueError(f"URL de portada no permitida: {url!r}")


def _es_imagen(datos):
    return (datos.startswith(b"\xff\xd8\xff") or datos.startswith(b"\x89PNG\r\n\x1a\n")
            or (datos[:4] == b"RIFF" and datos[8:12] == b"WEBP"))


def _pedir_imagen(url):
    """GET de la imagen -> (código HTTP, bytes). Sin cookies ni redirecciones, como el resto del cliente."""
    solicitud = urllib.request.Request(url, headers={"User-Agent": mt.USER_AGENT, "Accept": "image/*"})
    try:
        with mt._ABRIDOR.open(solicitud, timeout=mt.TIMEOUT_S) as respuesta:
            return respuesta.status, respuesta.read(MAX_BYTES_PORTADA + 1)
    except urllib.error.HTTPError as error:
        error.close()
        return error.code, b""
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as error:
        raise mt.ErrorSitio(f"No se pudo bajar la portada de metal-tracker: {error}") from error


def bajar_portada(url, destino, pedir=None):
    """Guarda la portada en `destino` (un archivo) y devuelve su ruta, o None si algo falla (y lo dice).

    `pedir(url) -> (código HTTP, bytes)`: por defecto un GET real, que antes espera lo mismo que el cliente entre
    peticiones. Se rechaza todo lo que no sea una imagen https del sitio (`validar_url_portada`), una respuesta
    que no sea 200, vacía, demasiado grande o que no empiece como un JPEG, un PNG o un WebP. El archivo se
    escribe a un temporal y se renombra: nunca queda uno a medias.
    """
    destino = Path(destino)
    try:
        validar_url_portada(url)
    except ValueError as error:
        _decir(f"no se baja la portada: {error}")
        return None
    if pedir is None:
        time.sleep(mt.ESPERA_S)  # la ficha se acaba de pedir: la misma cortesía que entre dos peticiones
        pedir = _pedir_imagen
    try:
        codigo, datos = pedir(url)
    except (mt.ErrorSitio, OSError) as error:
        _decir(f"no se bajó la portada {url}: {error}")
        return None
    if codigo != 200 or not datos or len(datos) > MAX_BYTES_PORTADA or not _es_imagen(datos):
        _decir(f"no se bajó la portada {url}: HTTP {codigo}, {len(datos or b'')} bytes, "
               "o lo recibido no es una imagen")
        return None
    temporal = destino.with_name(f"{destino.name}.{os.getpid()}.tmp")
    try:
        destino.parent.mkdir(parents=True, exist_ok=True)
        temporal.write_bytes(datos)
        temporal.replace(destino)
    except OSError as error:
        _decir(f"no se pudo guardar la portada en {destino}: {error}")
        return None
    finally:
        temporal.unlink(missing_ok=True)
    return destino
