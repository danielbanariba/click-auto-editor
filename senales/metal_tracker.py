"""Colector de señales de en.metal-tracker.com: solo metadatos, con límites de cortesía.

Qué lee: el listado de lanzamientos nuevos (o los charts) y la página de cada lanzamiento: banda, álbum, año,
estilo, país, formato, tamaño, fecha, descargas, duración y lista de pistas. Con eso se calcula qué crece más.

Qué nunca hace (docs/senales.md): pedir un torrent o cualquier URL de descarga, iniciar sesión, enviar cookies,
hablar con un cliente de torrents ni bajar audio. `validar_url` deja pasar solo tres tipos de página, y el
cliente HTTP no guarda cookies ni sigue redirecciones.

Cortesía: al menos 3 s entre peticiones, un User-Agent de navegador genérico, la corrida se corta en HTTP 429 o
503 (sin reintentar), tope de páginas de listado y tope de peticiones por corrida.
"""
import html as html_lib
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
from datetime import datetime, timedelta, timezone
from pathlib import Path

from paises import canonicalizar_pais

BASE_URL = "https://en.metal-tracker.com"
URL_LISTADO = f"{BASE_URL}/torrents/search.html"  # "All torrents": 12 por página, el más nuevo primero
URL_CHARTS = f"{BASE_URL}/torrents/top.html"      # "Charts": una sola página con 20 lanzamientos
FUENTES = ("nuevos", "charts")
HOST = "en.metal-tracker.com"
# Solo estas rutas se piden jamás: el listado, los charts y la página de un lanzamiento.
_RUTA_PERMITIDA = re.compile(r"/torrents/(?:search|top|\d+)\.html")

# Un navegador común, sin nombre ni correo de nadie.
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
ESPERA_MIN_S = 3.0   # mínimo entre dos peticiones
ESPERA_S = 3.5       # lo que se duerme de verdad (con margen sobre el mínimo)
MAX_PAGINAS = 10     # páginas de listado por corrida (12 lanzamientos cada una)
MAX_PETICIONES = 150  # peticiones por corrida, contando listados y lanzamientos
VENTANA_SEGUIMIENTO_DIAS = 14  # un lanzamiento se vuelve a pedir mientras tenga menos de estos días
REFRESCO_MIN_HORAS = 12        # y no más de una vez cada tanto
FALLOS_SEGUIDOS_MAX = 3        # páginas ilegibles seguidas antes de dar por cambiado el sitio
MIN_DIAS_TASA = 0.25           # fotos muy juntas no disparan la tasa: el mínimo es 6 horas
TIMEOUT_S = 30
MAX_BYTES = 3_000_000
ZONA_SITIO = timezone(timedelta(hours=3))  # el sitio muestra la hora de Moscú (UTC+3, sin horario de verano)
RUTA_ALMACEN = Path(__file__).resolve().parents[1] / "data" / "senales" / "metal_tracker.json"

registro = logging.getLogger(__name__)


class ErrorSitio(Exception):
    """El sitio o la red no dejan seguir: HTTP 429/503/otro error, sin conexión o estructura cambiada."""


class ErrorPagina(ValueError):
    """Una página no tiene la estructura esperada (no es un lanzamiento legible)."""


class ErrorAlmacen(Exception):
    """El archivo de datos no se puede leer."""


class TopeDePeticiones(Exception):
    """Se llegó al máximo de peticiones de la corrida (no es un error)."""


def validar_url(url):
    """Rechaza todo lo que no sea el listado, los charts o la página de un lanzamiento de metal-tracker.

    Es la guarda de "solo metadatos": una URL de descarga (`/torrents/download/...`) nunca pasa.
    """
    partes = urllib.parse.urlsplit(url)
    if (partes.scheme != "https" or partes.netloc != HOST or partes.query or partes.fragment
            or not _RUTA_PERMITIDA.fullmatch(partes.path)):
        raise ValueError(f"URL no permitida (solo metadatos de metal-tracker): {url}")


def url_lanzamiento(id_lanzamiento):
    return f"{BASE_URL}/torrents/{int(id_lanzamiento)}.html"


# --- análisis de las páginas -------------------------------------------------------------------------

def _texto(fragmento):
    """HTML a texto: los <br> son saltos de línea, las etiquetas se van y las entidades se resuelven."""
    con_saltos = re.sub(r"<br\s*/?>", "\n", fragmento, flags=re.IGNORECASE)
    return html_lib.unescape(re.sub(r"<[^>]+>", "", con_saltos)).replace("\xa0", " ")


def parsear_listado(html):
    """Ids de los lanzamientos de una página de listado (o de charts), en el orden de la página, sin repetir."""
    ids = []
    for etiqueta in re.findall(r'<div\b[^>]*\bclass="smallalbum"[^>]*>', html):
        encontrado = re.search(r'\bid="torrent(\d+)"', etiqueta)
        if encontrado and int(encontrado.group(1)) not in ids:
            ids.append(int(encontrado.group(1)))
    return ids


def quitar_parentesis(texto):
    """El texto sin las partes entre paréntesis ("Suppuration(UKR)" -> "Suppuration") y con los espacios compactos.

    Si no queda nada, devuelve el texto original compactado.
    """
    sin_etiquetas = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", texto)).strip()
    return sin_etiquetas or re.sub(r"\s+", " ", texto).strip()


_FILA_BUSQUEDA = re.compile(r'<div\b[^>]*\bclass="smallalbum"[^>]*\bid="torrent(\d+)"[^>]*>'
                            r'|<div\b[^>]*\bid="torrent(\d+)"[^>]*\bclass="smallalbum"[^>]*>')


def parsear_busqueda(html):
    """Las filas de una página de resultados de búsqueda: `[{"id", "titulo", "banda", "estilo"}]`, en su orden.

    - `titulo`: "Banda - Álbum ..." tal cual. `banda`: la parte antes de " - " sin lo que va entre paréntesis
      (la etiqueta de país de "Suppuration(UKR) - ..."); None si el título no tiene " - ".
    - `estilo`: el texto de "Style:" (por ejemplo "Heavy Power Metal (Thrash Metal)"); None si la fila no lo trae.
    - Los dos números pequeños de la fila son seeders y leechers, no descargas: no se leen. Las descargas
      solo están en la ficha (`parsear_lanzamiento`).
    - Una página sin la tabla de resultados no es una búsqueda: levanta `ErrorPagina`. Una búsqueda sin
      resultados ("Torrents not found") devuelve una lista vacía.
    """
    if "id='torrenttable'" not in html and 'id="torrenttable"' not in html:
        raise ErrorPagina("la página no es un resultado de búsqueda de metal-tracker")
    inicios = [(m.start(), int(m.group(1) or m.group(2))) for m in _FILA_BUSQUEDA.finditer(html)]
    filas, vistos = [], set()
    for i, (inicio, id_fila) in enumerate(inicios):
        if id_fila in vistos:
            continue
        vistos.add(id_fila)
        fin = inicios[i + 1][0] if i + 1 < len(inicios) else len(html)
        fragmento = html[inicio:fin]
        # El título sale del atributo del enlace (con las comillas escapadas), no del <h3>: su atributo
        # va entre comillas simples y un apóstrofe sin escapar ("Don't") lo rompe.
        enlace = re.search(r'<a\s+title="([^"]*)"\s+href="/torrents/\d+\.html"', fragmento)
        encabezado = re.search(r"<h3\b[^>]*>(.*?)</h3>", fragmento, flags=re.DOTALL)
        titulo = html_lib.unescape(enlace.group(1)) if enlace else _texto(encabezado.group(1)) if encabezado else ""
        titulo = re.sub(r"\s+", " ", titulo.replace("\xa0", " ")).strip()
        banda, separador, _ = titulo.partition(" - ")
        estilo = re.search(r"Style:(.*?)(?:<br|</div>|</td>|$)", fragmento, flags=re.DOTALL)
        texto_estilo = _texto(estilo.group(1)) if estilo else ""
        # Restos sueltos de etiquetas rotas: un ">" solo no es parte del estilo.
        texto_estilo = re.sub(r"(?:^|\s)>+(?=\s|$)", " ", texto_estilo)
        filas.append({
            "id": id_fila,
            "titulo": titulo,
            "banda": quitar_parentesis(banda) if separador and banda.strip() else None,
            "estilo": re.sub(r"\s+", " ", texto_estilo).strip() or None,
        })
    return filas


def _filas_info(html):
    """Filas `<td class="header">Etiqueta:</td><td>valor</td>` de la ficha: {etiqueta: [html del valor, ...]}."""
    filas = {}
    for etiqueta, valor in re.findall(r'<td class="header">([^<]*?):</td><td>(.*?)</td>', html, flags=re.DOTALL):
        filas.setdefault(etiqueta.strip(), []).append(valor)
    return filas


def _descripcion(html):
    """El HTML de la descripción: lo que sigue a "Description:" hasta las gracias o el cierre de la tabla."""
    inicio = re.search(r'Description:</td>.*?<td colspan="2">', html, flags=re.DOTALL)
    if not inicio:
        return ""
    resto = html[inicio.end():]
    fin = len(resto)
    for marca in ("</td></tr><tr><td colspan='2'>", '<td class="header">Thanks:', "</table>"):
        posicion = resto.find(marca)
        if posicion != -1:
            fin = min(fin, posicion)
    return resto[:fin]


def _duracion_s(texto):
    encontrado = re.search(r"(?:Length|Продолжительность)[^\d\n]*?(\d{1,2}(?::\d{2}){1,2})", texto)
    if not encontrado:
        return None
    segundos = 0
    for parte in encontrado.group(1).split(":"):
        segundos = segundos * 60 + int(parte)
    return segundos


# El encabezado abre la línea ("Tracks / Треклист:"): "Rip type / Тип рипа: Tracks" no es un encabezado.
_ENCABEZADO_PISTAS = re.compile(r"\s*(?:tracks?\b|track\s?list|треклист)", re.IGNORECASE)
_LINEA_PISTA = re.compile(r"^\(?\d{1,3}(?!\d)(?:\s*[.)\-–:]\s*|\s+)(\S.*)$")  # "01. X", "1) X", "01 - X" o "01 X"
_TIEMPO_FINAL = re.compile(r"\s*(?:[(\[]\s*\d{1,2}:\d{2}(?::\d{2})?\s*[)\]]|-\s*\d{1,2}:\d{2}(?::\d{2})?)\s*$")


def _pistas(texto):
    """Pistas numeradas que siguen al encabezado "Tracks / Треклист:"; se cortan en la primera línea que no lo es."""
    lineas = [linea.strip() for linea in texto.split("\n")]
    for i, linea in enumerate(lineas):
        if not _ENCABEZADO_PISTAS.match(linea) or _LINEA_PISTA.match(linea):
            continue
        pistas = []
        for siguiente in lineas[i + 1:]:
            if not siguiente and not pistas:
                continue
            encontrado = _LINEA_PISTA.match(siguiente)
            if not encontrado:
                break
            pistas.append(_TIEMPO_FINAL.sub("", encontrado.group(1)).strip())
        if pistas:
            return pistas
    return []


def _fecha_sitio(texto):
    """"dd/mm/aaaa hh:mm:ss" (hora del sitio, UTC+3) a ISO con su desplazamiento."""
    encontrado = re.search(r"(\d{2})/(\d{2})/(\d{4})\s+(\d{2}):(\d{2}):(\d{2})", texto)
    if not encontrado:
        return None
    dia, mes, anio, hora, minuto, segundo = (int(g) for g in encontrado.groups())
    try:
        return datetime(anio, mes, dia, hora, minuto, segundo, tzinfo=ZONA_SITIO).isoformat()
    except ValueError:
        return None


def _entero_inicial(texto):
    encontrado = re.match(r"\s*(\d+(?:[.,]\d{3})*)", texto)
    return int(re.sub(r"[.,]", "", encontrado.group(1))) if encontrado else None


def parsear_lanzamiento(html, id_lanzamiento=None):
    """La ficha de un lanzamiento (sin iniciar sesión) como dict.

    Claves: id, banda, album, anio, estilo, estilos_extra, pais, formato, tamano, agregado (ISO con el UTC+3 del
    sitio), descargas, duracion_s, pistas. Lo que la página no trae queda en None (o lista vacía). Si la página no
    es una ficha de lanzamiento levanta `ErrorPagina`.
    """
    titulo = re.search(r'<h1 class="details">(.*?)</h1>', html, flags=re.DOTALL)
    if not titulo:
        raise ErrorPagina("la página no tiene el título de un lanzamiento")
    if id_lanzamiento is None:
        encontrado = (re.search(r"Respect\((\d+)\)", html)
                      or re.search(r"/torrents/(?:files|peers|downloaded)/id/(\d+)\.html", html))
        if not encontrado:
            raise ErrorPagina("la página no dice el id del lanzamiento")
        id_lanzamiento = int(encontrado.group(1))

    nombre = _texto(titulo.group(1)).strip()
    banda, separador, album = nombre.partition(" - ")
    if not separador:
        banda, album = None, nombre
    filas = _filas_info(html)

    def celda(etiqueta):
        valores = filas.get(etiqueta)
        return _texto(valores[0]).strip() if valores else None

    estilos = re.findall(r">([^<]+)</a>", " ".join(filas.get("Style", [])))
    extras = re.findall(r">([^<]+)</a>", " ".join(filas.get("Additional", [])))
    anio = celda("Year")
    descripcion = _texto(_descripcion(html))
    descargas = celda("Downloaded")
    return {
        "id": int(id_lanzamiento),
        "banda": banda.strip() if banda else None,
        "album": album.strip(),
        "anio": int(anio) if anio and anio.isdigit() else None,
        "estilo": estilos[0].strip() if estilos else None,
        "estilos_extra": [e.strip() for e in estilos[1:] + extras],
        "pais": celda("Country") or None,
        "formato": celda("Format") or None,
        "tamano": celda("Size") or None,
        "agregado": _fecha_sitio(celda("Added") or ""),
        "descargas": _entero_inicial(descargas) if descargas else None,
        "duracion_s": _duracion_s(descripcion),
        "pistas": _pistas(descripcion),
    }


# --- almacén -----------------------------------------------------------------------------------------

def escribir_json_atomico(ruta, datos):
    """Escribe `datos` como JSON a un temporal junto a `ruta` y lo renombra: un corte deja el archivo anterior entero."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_name(f"{ruta.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(temporal, "w", encoding="utf-8") as archivo:
            json.dump(datos, archivo, ensure_ascii=False, indent=1)
            archivo.flush()
            os.fsync(archivo.fileno())
        temporal.replace(ruta)
    finally:
        temporal.unlink(missing_ok=True)


class Almacen:
    """Los lanzamientos vistos, en un JSON: `{"version": 1, "lanzamientos": {"<id>": {...}}}`.

    Cada entrada trae los campos de `parsear_lanzamiento` más `historial: [[fecha_iso, descargas], ...]`.
    """

    def __init__(self, ruta=RUTA_ALMACEN):
        self.ruta = Path(ruta)
        self.lanzamientos = {}
        self.cargar()

    def cargar(self):
        if not self.ruta.exists():
            self.lanzamientos = {}
            return
        try:
            datos = json.loads(self.ruta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ErrorAlmacen(f"No se pudo leer {self.ruta}: {error}") from error
        lanzamientos = datos.get("lanzamientos") if isinstance(datos, dict) else None
        if not isinstance(lanzamientos, dict):
            raise ErrorAlmacen(f"{self.ruta} no tiene el formato esperado (falta 'lanzamientos')")
        self.lanzamientos = lanzamientos

    def guardar(self):
        """Escribe todo a un temporal junto al archivo y lo renombra: un corte deja el archivo anterior entero."""
        escribir_json_atomico(self.ruta, {"version": 1, "lanzamientos": self.lanzamientos})


def fecha_iso(texto):
    try:
        fecha = datetime.fromisoformat(texto)
    except (TypeError, ValueError):
        return None
    return fecha if fecha.tzinfo else fecha.replace(tzinfo=timezone.utc)


def resolver_ahora(ahora):
    """`ahora` puede ser None (el momento real), un datetime con zona o una función que lo devuelve."""
    if ahora is None:
        return datetime.now(timezone.utc)
    return ahora() if callable(ahora) else ahora


def _fotos(entrada):
    """Historial como [(datetime, descargas)] en orden de fecha; las filas mal formadas se ignoran."""
    fotos = []
    for fila in entrada.get("historial") or []:
        try:
            fecha, descargas = fecha_iso(fila[0]), int(fila[1])
        except (IndexError, TypeError, ValueError):
            continue
        if fecha is not None:
            fotos.append((fecha, descargas))
    return sorted(fotos)


def ultima_foto(entrada):
    """(fecha, descargas) de la foto más reciente de un lanzamiento guardado, o None si no tiene ninguna."""
    fotos = _fotos(entrada)
    return fotos[-1] if fotos else None


def guardar_lanzamiento(almacen, datos, ahora=None):
    """Guarda en el almacén los `datos` de `parsear_lanzamiento` y suma una foto de descargas al historial.

    Un dato que esta vez no vino no borra el que ya se tenía. Devuelve la entrada guardada. No escribe el
    archivo: quien llama decide cuándo hacer `almacen.guardar()`.
    """
    entrada = almacen.lanzamientos.setdefault(str(datos["id"]), {"historial": []})
    historial = entrada.setdefault("historial", [])
    entrada.update({k: v for k, v in datos.items() if v is not None or k not in entrada})
    if datos["descargas"] is not None:
        historial.append([resolver_ahora(ahora).isoformat(timespec="seconds"), datos["descargas"]])
    return entrada


# --- cliente HTTP ------------------------------------------------------------------------------------

class _SinRedirecciones(urllib.request.HTTPRedirectHandler):
    """Una redirección no se sigue: no hay forma de acabar en otra URL que la validada."""

    def redirect_request(self, *args, **kwargs):
        return None


# `build_opener` sin HTTPCookieProcessor: no se guardan ni se devuelven cookies (el sitio pone PHPSESSID).
_ABRIDOR = urllib.request.build_opener(_SinRedirecciones())


def pedir_http(url, datos=None, timeout=TIMEOUT_S):
    """Una petición (GET, o POST de formulario si hay `datos`) -> (código HTTP, HTML).

    Sin cookies, sin sesión, sin redirecciones: un 3xx vuelve como código. Los fallos de red levantan `ErrorSitio`.
    """
    cuerpo = urllib.parse.urlencode(datos).encode("ascii") if datos else None
    cabeceras = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml", "Accept-Language": "en-US,en;q=0.8"}
    if cuerpo is not None:
        cabeceras["Content-Type"] = "application/x-www-form-urlencoded"
    solicitud = urllib.request.Request(url, data=cuerpo, headers=cabeceras)
    try:
        with _ABRIDOR.open(solicitud, timeout=timeout) as respuesta:
            crudo = respuesta.read(MAX_BYTES + 1)
            estado = respuesta.status
    except urllib.error.HTTPError as error:
        error.close()
        return error.code, ""
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as error:
        raise ErrorSitio(f"No se pudo conectar con metal-tracker: {error}") from error
    if len(crudo) > MAX_BYTES:
        raise ErrorSitio("metal-tracker devolvió una página demasiado grande; se descarta")
    return estado, crudo.decode("utf-8", errors="replace")


class Cliente:
    """Todas las peticiones de una corrida pasan por aquí: URL validada, espera, tope y corte en 429/503."""

    def __init__(self, pedir, dormir, max_peticiones):
        self.pedir = pedir
        self.dormir = dormir
        self.max_peticiones = max_peticiones
        self.peticiones = 0

    def obtener(self, url, datos=None, permitir_404=False):
        validar_url(url)
        if self.peticiones >= self.max_peticiones:
            raise TopeDePeticiones()
        if self.peticiones > 0:
            self.dormir(ESPERA_S)
        self.peticiones += 1
        estado, html = self.pedir(url, datos)
        if estado == 200:
            return estado, html
        if estado == 404 and permitir_404:
            return estado, ""
        if estado in (429, 503):
            raise ErrorSitio(
                f"metal-tracker respondió HTTP {estado} (límite de peticiones o sitio saturado): se detiene la "
                "corrida sin reintentar; vuelve a probar más tarde y con menos páginas")
        raise ErrorSitio(f"metal-tracker respondió HTTP {estado} en {url}")


# --- recolección -------------------------------------------------------------------------------------

class _Corrida:
    def __init__(self, almacen, cliente, ahora):
        self.almacen = almacen
        self.cliente = cliente
        self.ahora = ahora
        self.fallos_seguidos = 0
        self.cambios = False
        self.resumen = {"paginas": 0, "peticiones": 0, "nuevos": 0, "actualizados": 0, "omitidos": 0,
                        "limite_alcanzado": False, "total": 0}

    def tomar(self, id_lanzamiento, nuevo):
        """Pide la página de un lanzamiento, la guarda y suma una foto de descargas al historial."""
        estado, html = self.cliente.obtener(url_lanzamiento(id_lanzamiento), permitir_404=True)
        if estado == 404:
            registro.warning("Lanzamiento %s: la página ya no existe, se omite", id_lanzamiento)
            self.resumen["omitidos"] += 1
            return
        try:
            datos = parsear_lanzamiento(html, id_lanzamiento)
        except ErrorPagina as error:
            self.fallos_seguidos += 1
            self.resumen["omitidos"] += 1
            registro.warning("Lanzamiento %s: página ilegible (%s)", id_lanzamiento, error)
            if self.fallos_seguidos >= FALLOS_SEGUIDOS_MAX:
                raise ErrorSitio(
                    f"metal-tracker devolvió {FALLOS_SEGUIDOS_MAX} páginas seguidas con una estructura que no se "
                    "reconoce: el diseño del sitio cambió o pide iniciar sesión; se detiene la corrida") from error
            return
        self.fallos_seguidos = 0
        guardar_lanzamiento(self.almacen, datos, self.ahora)
        self.cambios = True
        self.resumen["nuevos" if nuevo else "actualizados"] += 1
        registro.info("%s %s: %s - %s (%s descargas)", "Nuevo" if nuevo else "Actualizado", id_lanzamiento,
                      datos["banda"], datos["album"], datos["descargas"])

    def por_refrescar(self):
        """Ids guardados con menos de 14 días y sin foto de las últimas 12 horas; la foto más vieja primero."""
        ahora = resolver_ahora(self.ahora)
        no_antes_de = ahora - timedelta(days=VENTANA_SEGUIMIENTO_DIAS)
        foto_reciente = ahora - timedelta(hours=REFRESCO_MIN_HORAS)
        candidatos = []
        for clave, entrada in self.almacen.lanzamientos.items():
            agregado = fecha_iso(entrada.get("agregado"))
            if agregado is None or agregado < no_antes_de:
                continue
            fotos = _fotos(entrada)
            if fotos and fotos[-1][0] > foto_reciente:
                continue
            candidatos.append((fotos[-1][0] if fotos else datetime.min.replace(tzinfo=timezone.utc), int(clave)))
        return [id_ for _, id_ in sorted(candidatos)]

    def recorrer(self, fuente, paginas):
        vistos = set()
        for numero in range(paginas if fuente == "nuevos" else 1):
            if fuente == "nuevos":
                estado, html = self.cliente.obtener(
                    URL_LISTADO, {"SearchTorrentsForm[page]": str(numero), "SearchTorrentsForm[sort]": "date",
                                  "SearchTorrentsForm[sortType]": "DESC"})
            else:
                estado, html = self.cliente.obtener(URL_CHARTS)
            self.resumen["paginas"] += 1
            ids = parsear_listado(html)
            registro.info("Listado %s (página %d): %d lanzamientos", fuente, numero + 1, len(ids))
            if not ids:
                if numero == 0:
                    raise ErrorSitio("metal-tracker devolvió un listado sin lanzamientos: ¿cambió el diseño del sitio?")
                break
            for id_ in ids:
                if id_ in vistos or str(id_) in self.almacen.lanzamientos:
                    continue
                vistos.add(id_)
                self.tomar(id_, nuevo=True)
        for id_ in self.por_refrescar():
            self.tomar(id_, nuevo=False)


def recolectar(almacen, paginas=3, pedir=None, dormir=None, ahora=None, fuente="nuevos", max_peticiones=MAX_PETICIONES):
    """Una corrida: lee hasta `paginas` listados, toma cada lanzamiento nuevo y refresca los de menos de 14 días.

    - `pedir(url, datos=None) -> (código, html)`: por defecto `pedir_http`. `dormir(segundos)`: por defecto `time.sleep`.
    - `ahora`: None, un datetime con zona o una función que lo devuelve (cada foto lleva la hora en que se tomó).
    - Los nuevos de cada página se toman antes de pasar a la siguiente; los refrescos van al final, el más viejo primero.
    - Se corta con `ErrorSitio` en HTTP 429/503 (o cualquier otro error HTTP), sin reintentar; lo ya recolectado
      queda guardado. Al llegar a `max_peticiones` termina sin error (`limite_alcanzado`).

    Devuelve un resumen: paginas, peticiones, nuevos, actualizados, omitidos, limite_alcanzado y total guardado.
    """
    if fuente not in FUENTES:
        raise ValueError(f"fuente desconocida: {fuente!r} (opciones: {', '.join(FUENTES)})")
    if not 1 <= paginas <= MAX_PAGINAS:
        raise ValueError(f"paginas debe estar entre 1 y {MAX_PAGINAS}, no {paginas}")
    if max_peticiones < 1:
        raise ValueError("max_peticiones debe ser al menos 1")
    cliente = Cliente(pedir or pedir_http, dormir or time.sleep, max_peticiones)
    corrida = _Corrida(almacen, cliente, ahora)
    try:
        try:
            corrida.recorrer(fuente, paginas)
        except TopeDePeticiones:
            corrida.resumen["limite_alcanzado"] = True
            registro.warning("Se llegó al tope de %d peticiones de esta corrida", max_peticiones)
    finally:
        if corrida.cambios:
            almacen.guardar()  # también al fallar: lo ya bajado no se pierde
    corrida.resumen["peticiones"] = cliente.peticiones
    corrida.resumen["total"] = len(almacen.lanzamientos)
    return corrida.resumen


# --- consultas ---------------------------------------------------------------------------------------

def _mismo_pais(pais_entrada, pais_pedido):
    if not pais_entrada or not pais_pedido:
        return False
    a, b = canonicalizar_pais(pais_entrada), canonicalizar_pais(pais_pedido)
    if a and b:
        return a == b
    return pais_entrada.strip().casefold() == pais_pedido.strip().casefold()


def _con_estilo(entrada, estilo):
    buscado = estilo.strip().casefold()
    estilos = [entrada.get("estilo") or "", *(entrada.get("estilos_extra") or [])]
    return any(buscado in e.casefold() for e in estilos)


def _tasa(entrada, ventana_desde):
    """(descargas ganadas por día, método, descargas actuales) o None si no hay cómo medirlo en la ventana.

    - Con 2 o más fotos: de la primera foto dentro de la ventana a la última (si solo hay una dentro, de la
      anterior a la última): método "crecimiento".
    - Con una sola foto: descargas por día desde que se agregó: método "desde_agregado".
    - Sin ninguna foto dentro de la ventana no se puede saber si hoy crece: queda fuera.
    """
    fotos = _fotos(entrada)
    en_ventana = [f for f in fotos if f[0] >= ventana_desde]
    if not en_ventana:
        return None
    ultima_fecha, ultima = fotos[-1]
    if len(fotos) == 1:
        agregado = fecha_iso(entrada.get("agregado"))
        if agregado is None:
            return None
        dias = max((ultima_fecha - agregado).total_seconds() / 86400, MIN_DIAS_TASA)
        return ultima / dias, "desde_agregado", ultima
    base_fecha, base = en_ventana[0] if len(en_ventana) >= 2 else fotos[-2]
    dias = max((ultima_fecha - base_fecha).total_seconds() / 86400, MIN_DIAS_TASA)
    return max(ultima - base, 0) / dias, "crecimiento", ultima


def tendencias(almacen, dias=7, pais=None, estilo=None, limite=20, ahora=None):
    """Los lanzamientos que más descargas ganan por día en los últimos `dias`, de mayor a menor.

    `pais` acepta el nombre en inglés o español (se resuelve a un país); `estilo` es un texto que debe estar en
    el estilo principal o en alguno adicional, sin distinguir mayúsculas. Cada fila: id, banda, album, pais,
    estilo, descargas, por_dia, metodo ("crecimiento" o "desde_agregado") y agregado.
    """
    desde = resolver_ahora(ahora) - timedelta(days=dias)
    filas = []
    for entrada in almacen.lanzamientos.values():
        if pais and not _mismo_pais(entrada.get("pais"), pais):
            continue
        if estilo and not _con_estilo(entrada, estilo):
            continue
        medida = _tasa(entrada, desde)
        if medida is None:
            continue
        por_dia, metodo, descargas = medida
        filas.append({
            "id": entrada.get("id"), "banda": entrada.get("banda"), "album": entrada.get("album"),
            "pais": entrada.get("pais"), "estilo": entrada.get("estilo"), "descargas": descargas,
            "por_dia": por_dia, "metodo": metodo, "agregado": entrada.get("agregado"),
        })
    filas.sort(key=lambda f: (-f["por_dia"], -f["descargas"], f["id"] or 0))
    return filas[:limite]


def por_pais(almacen, dias=30, ahora=None):
    """Por país: cuántos lanzamientos se agregaron en los últimos `dias` y cuántas descargas suman. Más descargas primero."""
    desde = resolver_ahora(ahora) - timedelta(days=dias)
    paises = {}
    for entrada in almacen.lanzamientos.values():
        agregado = fecha_iso(entrada.get("agregado"))
        if agregado is None or agregado < desde:
            continue
        fila = paises.setdefault(entrada.get("pais") or "Desconocido", {"lanzamientos": 0, "descargas": 0})
        fila["lanzamientos"] += 1
        fila["descargas"] += entrada.get("descargas") or 0
    filas = [{"pais": pais, **fila} for pais, fila in paises.items()]
    filas.sort(key=lambda f: (-f["descargas"], -f["lanzamientos"], f["pais"]))
    return filas
