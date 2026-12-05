"""Descarga de un lanzamiento de metal-tracker con el qBittorrent del usuario.

Pasos de `descargar`: credenciales (`METAL_TRACKER_USUARIO` y `METAL_TRACKER_CLAVE` ya cargadas en el entorno
por el servicio; este módulo nunca abre `.env` ni imprime la clave), login en metal-tracker, el `.torrent`, su
alta en qBittorrent (categoría `metal-tracker`, etiqueta `mt-<id>`, sin compartir al terminar), espera, y por
último la carpeta terminada se mueve a `raiz/Banda - Album (Año)`.

La guarda `validar_url_descarga` deja pasar una sola URL (`/torrents/download/id/<dígitos>.html`). Es aparte de
`senales.metal_tracker.validar_url`, que sigue siendo solo de metadatos.

Cada fallo es un `ErrorDescarga` con un `motivo`, y `descargar` lo devuelve como `{"ok": False, "motivo": ...}`,
igual que los pasos de `pipeline_agente`. `descargar` siempre devuelve un diccionario: nada se escapa como excepción.
"""
import html.parser
import json
import os
import re
import shutil
import time
import urllib.parse
from pathlib import Path, PurePosixPath

import requests

import config

HOST = "en.metal-tracker.com"
BASE_URL = f"https://{HOST}"
URL_LOGIN = f"{BASE_URL}/user/login.html"
_ID = re.compile(r"[0-9]+")
_RUTA_DESCARGA = re.compile(r"/torrents/download/id/([0-9]+)\.html")

# Un navegador común, sin nombre ni correo de nadie (el mismo criterio que `senales.metal_tracker`).
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
ESPERA_ENTRE_PETICIONES_S = 3.5  # el sitio pide al menos unos segundos entre peticiones
TIMEOUT_S = 30
MAX_BYTES_TORRENT = 10_000_000
# Una página HTML que no es la de login, en lugar del .torrent, se pide una vez más tras esta espera.
# El 2026-12-05 el sitio devolvió una así y 15 minutos después el mismo pedido trajo el torrent.
ESPERA_REINTENTO_TORRENT_S = 60
MAX_CARACTERES_PAGINA_EN_LOG = 600

INTERVALO_CONSULTA_S = 30
ESPERA_APARICION_S = 120         # un torrent recién agregado puede tardar en salir en la lista
FALLOS_DE_CONSULTA_MAX = 3       # consultas seguidas sin respuesta del qBittorrent antes de rendirse
CONSULTAS_CON_ERROR_MAX = 3      # consultas seguidas con `error`/`missingFiles` antes de darlo por fallido
REDIRECCIONES_MAX = 5            # saltos que se siguen tras el POST del login
# Estados de qBittorrent en los que no hay avance por una razón que no es falta de semillas: la cola, la
# verificación, el movimiento de archivos y la pausa que el usuario pone a mano (`stoppedDL` en qBittorrent 5,
# `pausedDL` en 4.x; un torrent detenido no tiene pares y se leería como «sin semillas»).
ESTADOS_SIN_AVANCE_ESPERADO = frozenset({"queuedDL", "queuedUP", "checkingDL", "checkingUP",
                                         "checkingResumeData", "allocating", "moving", "stoppedDL", "pausedDL"})
ESTADOS_DE_ERROR = frozenset({"error", "missingFiles"})
# Con el progreso en 1.0, estos estados significan que ya bajó todo (lo que sigue es subir, esperar o mover).
ESTADOS_TERMINADO = frozenset({"queuedUP", "checkingUP", "moving", "stoppedUP", "pausedUP", "uploading",
                               "stalledUP", "forcedUP"})
# Fallos de la espera tras los que el torrent se quita del cliente (sin sus archivos).
MOTIVOS_DE_ABANDONO = ("sin_semillas", "tiempo_agotado", "error_qbittorrent", "torrent_perdido")
# De esos, los que nunca borran la carpeta de trabajo: el error de qBittorrent puede ser pasajero o de un mapeo
# de rutas, y lo bajado sirve para recuperarlo.
MOTIVOS_QUE_CONSERVAN = ("error_qbittorrent",)
MAX_BYTES_NOMBRE = 200           # tope del nombre de la carpeta final (los discos admiten 255 bytes por nombre)
_ANIO = re.compile(r"[0-9]{4}")
_CARACTERES_INVALIDOS = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


class ErrorDescarga(Exception):
    """Un paso de la descarga falló. `motivo` es el código que `descargar` devuelve; `detalle`, la explicación."""

    def __init__(self, motivo, detalle=""):
        super().__init__(f"{motivo}: {detalle}" if detalle else motivo)
        self.motivo = motivo
        self.detalle = detalle


# Fallos de la red (no del programa). `requests` ya envuelve en `ConnectionError` los OSError de socket; el resto
# (`TooManyRedirects`, `ContentDecodingError`, `InvalidURL`...) también son `RequestException` y salen igual.
ERRORES_DE_RED = (requests.RequestException,)


def credenciales():
    """`(usuario, clave)` del entorno, o None si falta alguna. La clave nunca se imprime."""
    usuario = os.environ.get("METAL_TRACKER_USUARIO", "")
    clave = os.environ.get("METAL_TRACKER_CLAVE", "")
    if not usuario or not clave:
        return None
    return usuario, clave


def validar_url_descarga(url):
    """Deja pasar solo `https://en.metal-tracker.com/torrents/download/id/<dígitos>.html`; si no, ValueError."""
    partes = urllib.parse.urlsplit(url)
    if (partes.scheme != "https" or partes.netloc != HOST or partes.query or partes.fragment
            or not _RUTA_DESCARGA.fullmatch(partes.path)):
        raise ValueError(f"URL de descarga no permitida: {url}")
    return url


def _url_del_sitio(url):
    """Si `url` es https y del host de metal-tracker (sin usuario ni puerto)."""
    partes = urllib.parse.urlsplit(url)
    return partes.scheme == "https" and partes.netloc == HOST


class _Formularios(html.parser.HTMLParser):
    """Junta los formularios de una página: su acción, su clase y sus campos `(nombre, tipo, valor)`."""

    def __init__(self):
        super().__init__()
        self.formularios = []

    def handle_starttag(self, etiqueta, atributos):
        atributos = dict(atributos)
        if etiqueta == "form":
            self.formularios.append({"action": atributos.get("action") or "", "clase": atributos.get("class") or "",
                                     "campos": []})
        elif etiqueta == "input" and self.formularios and atributos.get("name"):
            self.formularios[-1]["campos"].append(
                (atributos["name"], (atributos.get("type") or "text").lower(), atributos.get("value") or ""))


def _formulario_de_login(pagina):
    """El formulario con campo de clave (el de clase `loginform` primero) o None."""
    analizador = _Formularios()
    analizador.feed(pagina)
    con_clave = [f for f in analizador.formularios if any(tipo == "password" for _, tipo, _ in f["campos"])]
    preferidos = [f for f in con_clave if "loginform" in f["clase"].split()]
    return (preferidos or con_clave or [None])[0]


def _datos_de_login(formulario, usuario, clave):
    """Los campos a enviar: usuario y clave en los campos del formulario, más los ocultos (token) y el botón."""
    datos = {}
    usuario_puesto = False
    for nombre, tipo, valor in formulario["campos"]:
        if tipo == "password":
            datos[nombre] = clave
        elif tipo in ("text", "email") and not usuario_puesto:
            datos[nombre] = usuario
            usuario_puesto = True
        elif tipo in ("hidden", "submit"):
            datos[nombre] = valor
    return datos


def _es_torrent(datos):
    return datos.startswith(b"d") and datos.endswith(b"e") and b"4:infod" in datos


def _texto_visible(pagina):
    """El texto que se lee en una página HTML (título incluido), sin scripts ni estilos, recortado."""
    texto = re.sub(r"(?is)<(script|style)\b.*?</\1\s*>", " ", pagina)
    texto = html.unescape(re.sub(r"(?s)<[^>]+>", " ", texto))
    return re.sub(r"\s+", " ", texto).strip()[:MAX_CARACTERES_PAGINA_EN_LOG]


def _es_html(datos):
    inicio = datos[:512].lstrip().lower()
    return inicio.startswith(b"<") or b"<html" in inicio


class SesionMetalTracker:
    """Una sesión con cuenta en metal-tracker: `iniciar()` entra y `bajar_torrent(id)` trae el `.torrent`."""

    def __init__(self, usuario, clave, sesion=None, dormir=time.sleep):
        self._usuario = usuario
        self._clave = clave
        self._http = sesion if sesion is not None else requests.Session()
        self._http.headers["User-Agent"] = USER_AGENT
        self._dormir = dormir
        self._peticiones = 0

    def _pedir(self, metodo, url, **kwargs):
        """Una petición con la espera de cortesía; los cortes de red salen como `sin_conexion`."""
        if self._peticiones:
            self._dormir(ESPERA_ENTRE_PETICIONES_S)
        self._peticiones += 1
        try:
            return self._http.request(metodo, url, timeout=TIMEOUT_S, **kwargs)
        except ERRORES_DE_RED as exc:
            raise ErrorDescarga("sin_conexion", f"metal-tracker: {type(exc).__name__}") from exc

    def iniciar(self):
        """Entra con la cuenta del usuario, con los campos que trae la página de login (token incluido)."""
        pagina = self._pedir("GET", URL_LOGIN)
        if pagina.status_code != 200:
            raise ErrorDescarga("sin_conexion", f"la página de login respondió HTTP {pagina.status_code}")
        formulario = _formulario_de_login(pagina.text)
        if formulario is None:
            raise ErrorDescarga("login_fallido", "la página de login no tiene un formulario con clave")
        destino = urllib.parse.urljoin(URL_LOGIN, formulario["action"])
        if not _url_del_sitio(destino):
            raise ErrorDescarga("login_fallido", "el formulario de login apunta fuera de metal-tracker")
        # Sin seguir redirecciones solas: un 307 o 308 reenvía el cuerpo (la clave) al host que diga `Location`.
        respuesta = self._pedir("POST", destino, data=_datos_de_login(formulario, self._usuario, self._clave),
                                headers={"Referer": URL_LOGIN}, allow_redirects=False)
        respuesta = self._seguir_redirecciones(respuesta, destino)
        campo_clave = next(nombre for nombre, tipo, _ in formulario["campos"] if tipo == "password")
        otro = _formulario_de_login(respuesta.text)
        if respuesta.status_code >= 400 or (otro and any(n == campo_clave for n, _, _ in otro["campos"])):
            raise ErrorDescarga("login_fallido", "metal-tracker no aceptó el usuario o la clave")

    def _seguir_redirecciones(self, respuesta, url):
        """Sigue las redirecciones del login a mano: solo hacia https de metal-tracker, y siempre con un GET sin
        cuerpo (la clave viaja una sola vez, en el POST). Una redirección sin `Location` se deja como está."""
        for _ in range(REDIRECCIONES_MAX):
            ubicacion = respuesta.headers.get("Location", "")
            if not 300 <= respuesta.status_code < 400 or not ubicacion:
                return respuesta
            url = urllib.parse.urljoin(url, ubicacion)
            if not _url_del_sitio(url):
                raise ErrorDescarga("login_fallido", "el login redirige fuera de metal-tracker; no se sigue")
            respuesta = self._pedir("GET", url, allow_redirects=False)
        ubicacion = respuesta.headers.get("Location", "")
        if 300 <= respuesta.status_code < 400 and ubicacion:
            raise ErrorDescarga("login_fallido", "el login da demasiadas redirecciones")
        return respuesta

    def bajar_torrent(self, id_lanzamiento):
        """Los bytes del `.torrent` del lanzamiento; la URL pasa por `validar_url_descarga`.

        Si el sitio devuelve una página HTML que no es la de login, lo que dice queda en el log y se pide
        una vez más tras `ESPERA_REINTENTO_TORRENT_S`; si vuelve a salir, es `torrent_invalido`.
        """
        id_texto = str(id_lanzamiento)
        if not _ID.fullmatch(id_texto):
            raise ValueError(f"id de lanzamiento inválido: {id_texto!r}")
        url = validar_url_descarga(f"{BASE_URL}/torrents/download/id/{id_texto}.html")
        datos = self._pedir_torrent(url)
        if datos is None:
            self._dormir(ESPERA_REINTENTO_TORRENT_S)
            datos = self._pedir_torrent(url)
        if datos is None:
            raise ErrorDescarga("torrent_invalido", "metal-tracker devolvió una página HTML, no un torrent")
        if len(datos) > MAX_BYTES_TORRENT or not _es_torrent(datos):
            raise ErrorDescarga("torrent_invalido", "la respuesta no es un archivo .torrent")
        return datos

    def _pedir_torrent(self, url):
        """El cuerpo de la descarga, o None si el sitio devolvió una página HTML que no es la de login."""
        respuesta = self._pedir("GET", url, allow_redirects=False)
        estado = respuesta.status_code
        if 300 <= estado < 400:
            if "/user/login" in respuesta.headers.get("Location", ""):
                raise ErrorDescarga("login_fallido", "metal-tracker mandó a la página de login")
            raise ErrorDescarga("torrent_invalido", f"redirección inesperada (HTTP {estado})")
        if estado in (401, 403):
            raise ErrorDescarga("login_fallido", f"metal-tracker negó la descarga (HTTP {estado})")
        if estado == 429 or estado >= 500:
            raise ErrorDescarga("sin_conexion", f"metal-tracker respondió HTTP {estado}")
        if estado != 200:
            raise ErrorDescarga("torrent_invalido", f"la descarga respondió HTTP {estado}")
        datos = respuesta.content
        if _es_html(datos):
            if _formulario_de_login(respuesta.text):
                raise ErrorDescarga("login_fallido", "metal-tracker devolvió la página de login, no un torrent")
            print(f"metal-tracker devolvió una página HTML en lugar del .torrent: {_texto_visible(respuesta.text)}")
            return None
        return datos


# --- rutas y nombres ------------------------------------------------------------------------------------------


def ruta_contenedor(ruta_host):
    """La ruta que el contenedor de qBittorrent ve para una ruta del host bajo `config.QBITTORRENT_RUTA_HOST`.

    ValueError si la ruta no es absoluta o queda fuera de esa raíz (también con `..`).
    """
    ruta = Path(os.path.normpath(ruta_host))
    raiz = Path(os.path.normpath(config.QBITTORRENT_RUTA_HOST))
    if not ruta.is_absolute():
        raise ValueError(f"la ruta no es absoluta: {ruta_host}")
    try:
        relativa = ruta.relative_to(raiz)
    except ValueError:
        raise ValueError(f"la ruta {ruta_host} está fuera de {raiz}, que es lo que el contenedor ve") from None
    return str(PurePosixPath(config.QBITTORRENT_RUTA_CONTENEDOR, *relativa.parts))


def _limpiar_nombre(texto):
    """Sin caracteres que un nombre de carpeta no admite, con los espacios colapsados y sin puntos en las puntas."""
    texto = " ".join(str(texto or "").split())  # tabuladores y saltos de línea cuentan como espacios
    texto = _CARACTERES_INVALIDOS.sub("", texto)
    return " ".join(texto.split()).strip(". ")


def _anio_valido(anio):
    """El año como texto si es un entero de 1 a 9999 o cuatro dígitos ASCII; si no, None (se deja fuera)."""
    if isinstance(anio, int) and not isinstance(anio, bool):
        return str(anio) if 0 < anio <= 9999 else None
    if isinstance(anio, str) and _ANIO.fullmatch(anio.strip()):
        return anio.strip()
    return None


def _cortar_bytes(texto, maximo):
    """`texto` recortado a `maximo` bytes de UTF-8 sin partir un carácter (y sin ` `, `.` ni `-` al final del corte)."""
    crudo = texto.encode("utf-8")
    if len(crudo) <= maximo:
        return texto
    return crudo[:maximo].decode("utf-8", errors="ignore").rstrip(". -")


def nombre_carpeta(lanzamiento):
    """«Banda - Album (Año)» de un lanzamiento (`banda`, `album`, `anio`); sin banda o sin año, sin esa parte.

    El año solo entra si es un entero o cuatro dígitos (nunca texto libre: no puede traer `/` ni `..`), y el nombre
    entero no pasa de `MAX_BYTES_NOMBRE` bytes de UTF-8: si se pasa, se recorta la banda y el álbum, no el año.
    """
    banda = _limpiar_nombre(lanzamiento.get("banda"))
    album = _limpiar_nombre(lanzamiento.get("album"))
    nombre = " - ".join(parte for parte in (banda, album) if parte)
    if not nombre:
        raise ValueError("el lanzamiento no tiene ni banda ni álbum")
    anio = _anio_valido(lanzamiento.get("anio"))
    sufijo = f" ({anio})" if anio else ""
    nombre = _cortar_bytes(nombre, MAX_BYTES_NOMBRE - len(sufijo.encode("utf-8")))
    if not nombre:
        raise ValueError("el lanzamiento no tiene ni banda ni álbum")
    return f"{nombre}{sufijo}"


# --- qBittorrent ----------------------------------------------------------------------------------------------


def _alta_fallida(cuerpo):
    """Si el cuerpo de `torrents/add` (que sale con HTTP 200 aunque falle) dice que no se agregó: «Fails.» en
    texto, o `failure_count` mayor que 0 en el JSON de qBittorrent 5.x."""
    cuerpo = (cuerpo or "").strip()
    if cuerpo.lower().startswith("fail"):
        return True
    try:
        datos = json.loads(cuerpo)
    except ValueError:
        return False  # «Ok.» o vacío
    fallos = datos.get("failure_count") if isinstance(datos, dict) else None
    return isinstance(fallos, int) and not isinstance(fallos, bool) and fallos > 0


class QBittorrent:
    """La Web API v2 de qBittorrent (5.2.1). Desde esta máquina responde sin login.

    Docs: https://github.com/qbittorrent/qBittorrent/wiki/WebUI-API-(qBittorrent-5.0)
    Todo torrent que toca este cliente lleva la categoría `config.QBITTORRENT_CATEGORIA` y una etiqueta propia:
    nunca se lista, pausa ni quita nada del resto de la biblioteca del usuario.
    """

    def __init__(self, url=config.QBITTORRENT_URL, sesion=None):
        self._url = url.rstrip("/")
        self._http = sesion if sesion is not None else requests.Session()

    def _pedir(self, metodo, ruta, **kwargs):
        try:
            respuesta = self._http.request(metodo, f"{self._url}/api/v2/{ruta}", timeout=TIMEOUT_S, **kwargs)
        except ERRORES_DE_RED as exc:
            raise ErrorDescarga("qbittorrent_caido", f"no responde ({type(exc).__name__})") from exc
        if respuesta.status_code >= 500:
            raise ErrorDescarga("qbittorrent_caido", f"respondió HTTP {respuesta.status_code}")
        return respuesta

    def agregar(self, torrent_bytes, ruta_host, etiqueta):
        """Agrega el torrent con su descarga en `ruta_host`, sin pausar y sin compartir al terminar (S1)."""
        datos = {
            "savepath": ruta_contenedor(ruta_host),
            "category": config.QBITTORRENT_CATEGORIA,
            "tags": etiqueta,
            "ratioLimit": "0",
            "seedingTimeLimit": "0",
            "shareLimitAction": "Stop",  # sin esto vale la acción global del usuario (puede ser borrar archivos)
            "stopped": "false",          # qBittorrent 5.x; `paused` es el nombre de las versiones 4.x
            "paused": "false",
            "autoTMM": "false",          # con la gestión automática, qBittorrent ignora el savepath
            "contentLayout": "Original",
        }
        archivos = [("torrents", (f"{etiqueta}.torrent", torrent_bytes, "application/x-bittorrent"))]
        respuesta = self._pedir("POST", "torrents/add", data=datos, files=archivos)
        if respuesta.status_code == 415:
            raise ErrorDescarga("torrent_invalido", "qBittorrent dice que el archivo no es un torrent válido")
        if respuesta.status_code not in (200, 202):
            raise ErrorDescarga("qbittorrent_rechazo", f"no agregó el torrent (HTTP {respuesta.status_code})")
        if _alta_fallida(respuesta.text):
            raise ErrorDescarga("qbittorrent_rechazo", "qBittorrent contestó 200 pero no agregó el torrent")

    def info(self, etiqueta):
        """`{hash, progress, state, num_seeds, content_path}` del torrent con esa etiqueta, o None si no está."""
        respuesta = self._pedir("GET", "torrents/info", params={"tag": etiqueta, "category": config.QBITTORRENT_CATEGORIA})
        if respuesta.status_code != 200:
            raise ErrorDescarga("qbittorrent_rechazo", f"no dio la lista (HTTP {respuesta.status_code})")
        try:
            torrents = respuesta.json()
        except requests.exceptions.JSONDecodeError as exc:
            raise ErrorDescarga("qbittorrent_rechazo", "la lista de torrents no es JSON") from exc
        if not torrents:
            return None
        torrent = torrents[0]
        return {campo: torrent.get(campo) for campo in ("hash", "progress", "state", "num_seeds", "content_path")}

    def quitar(self, hash_):
        """Quita el torrent del cliente SIN borrar los archivos descargados."""
        if not re.fullmatch(r"[0-9a-fA-F]+", hash_ or ""):
            raise ValueError(f"hash de torrent inválido: {hash_!r}")
        respuesta = self._pedir("POST", "torrents/delete", data={"hashes": hash_, "deleteFiles": "false"})
        if respuesta.status_code != 200:
            raise ErrorDescarga("qbittorrent_rechazo", f"no quitó el torrent (HTTP {respuesta.status_code})")


# --- el paso completo -----------------------------------------------------------------------------------------


def _decir(id_texto, texto):
    print(f"Metal-tracker {id_texto}: {texto}", flush=True)


def _borrar_staging(staging):
    """Borra la carpeta de trabajo (y `.descargando` si quedó vacía). Un fallo del disco solo se avisa."""
    try:
        shutil.rmtree(staging)
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(f"No se pudo borrar {staging}: {exc.strerror or type(exc).__name__}", flush=True)
        return
    try:
        staging.parent.rmdir()
    except OSError:
        pass  # no está vacía (otra descarga) o ya no existe


def _contenido(staging):
    """Lo que hay dentro de la carpeta de trabajo (nada si no existe)."""
    return list(staging.iterdir()) if staging.is_dir() else []


def _mover_contenido(staging, destino):
    """Lleva lo descargado a `destino`: la carpeta única del torrent se renombra, los archivos sueltos van con
    toda la carpeta de trabajo. Ambos son renombres dentro del mismo disco: no queda un destino a medias.

    Se baja por cada carpeta que es lo único de la anterior: metal-tracker arma sus torrents como
    «Banda (País)/Año - Álbum/temas», y el render solo busca audio en el primer nivel (2026-12-05). Las
    carpetas que quedan vacías arriba se van con la carpeta de trabajo.
    """
    entradas = _contenido(staging)
    if not entradas:
        raise ErrorDescarga("sin_archivos", f"el torrent está al 100 % pero {staging} está vacía "
                                            "(revisa el mapeo de rutas del contenedor)")
    origen = staging
    while len(entradas) == 1 and entradas[0].is_dir() and _contenido(entradas[0]):
        origen = entradas[0]
        entradas = _contenido(origen)
    shutil.move(str(origen), str(destino))


def _quitar(qbit, hash_):
    """Quita el torrent del cliente (sin sus archivos). None si salió bien; si no, el `ErrorDescarga` del fallo."""
    try:
        qbit.quitar(hash_)
    except ErrorDescarga as exc:
        return exc
    except ValueError:
        return ErrorDescarga("qbittorrent_rechazo", "qBittorrent dio un hash de torrent que no es válido")
    return None


def _esperar(qbit, etiqueta, id_texto, dormir, reloj, espera_max_s, sin_avance_s):
    """Consulta el torrent hasta que termina. Devuelve `(info, None, maximo)` al terminar o
    `(ultima_info, fallo, maximo)`; `maximo` es el mayor progreso que se vio (1.0 = bajó completo).

    Los estados de error se miran antes que el progreso, y solo cuentan tras `CONSULTAS_CON_ERROR_MAX` consultas
    seguidas: un `missingFiles` pasajero (el contenedor reiniciando antes de montar el disco) no es el final.
    """
    inicio = ultimo_avance = reloj()
    mejor = maximo = 0.0
    visto, ausente_desde, fallos, con_error, ultimo_aviso = None, None, 0, 0, None
    while True:
        try:
            info = qbit.info(etiqueta)
        except ErrorDescarga as exc:
            fallos += 1
            if exc.motivo != "qbittorrent_caido" or fallos >= FALLOS_DE_CONSULTA_MAX:
                return visto, exc, maximo
            dormir(INTERVALO_CONSULTA_S)
            continue
        fallos = 0
        ahora = reloj()
        if info is None:
            con_error = 0
            ausente_desde = ahora if ausente_desde is None else ausente_desde
            if ahora - ausente_desde >= ESPERA_APARICION_S:
                return visto, ErrorDescarga("torrent_perdido", "el torrent ya no está en qBittorrent"), maximo
        else:
            ausente_desde, visto = None, info
            progreso, estado = info["progress"] or 0.0, info["state"]
            maximo = max(maximo, progreso)
            if estado in ESTADOS_DE_ERROR:
                con_error += 1
                ultimo_avance = ahora  # un error del cliente no es falta de semillas: el reloj de «sin avance» espera
                if con_error >= CONSULTAS_CON_ERROR_MAX:
                    return info, ErrorDescarga(
                        "error_qbittorrent", f"qBittorrent marcó el torrent como {estado} "
                                             f"en {con_error} consultas seguidas"), maximo
                _decir(id_texto, f"qBittorrent marcó el torrent como {estado}; se vuelve a mirar para confirmarlo")
            else:
                con_error = 0
                if progreso >= 1.0 and estado in ESTADOS_TERMINADO:
                    return info, None, maximo
                if progreso > mejor or estado in ESTADOS_SIN_AVANCE_ESPERADO:
                    mejor, ultimo_avance = max(mejor, progreso), ahora
                aviso = (int(progreso * 100), estado)
                if aviso != ultimo_aviso:
                    _decir(id_texto, f"{aviso[0]} % ({estado}, {info['num_seeds']} semillas)")
                    ultimo_aviso = aviso
                if ahora - ultimo_avance >= sin_avance_s:
                    return info, ErrorDescarga(
                        "sin_semillas",
                        f"sin avance en {int(sin_avance_s // 60)} min ({info['num_seeds']} semillas)"), maximo
        if ahora - inicio >= espera_max_s:
            return visto, ErrorDescarga("tiempo_agotado", f"no terminó en {espera_max_s / 3600:g} h"), maximo
        dormir(INTERVALO_CONSULTA_S)


def _fallo(motivo, id_lanzamiento, detalle="", preservado_en=None):
    resultado = {"ok": False, "motivo": motivo, "id": id_lanzamiento}
    if detalle:
        resultado["detalle"] = detalle
    if preservado_en is not None:
        resultado["preservado_en"] = str(preservado_en)
    return resultado


def descargar(lanzamiento, raiz=config.DIR_METAL_TRACKER, qbittorrent=None, sesion=None, dormir=time.sleep,
              reloj=time.monotonic, espera_max_s=6 * 3600, sin_avance_s=1800):
    """Baja un lanzamiento con qBittorrent y lo deja en `raiz/Banda - Album (Año)`.

    `lanzamiento` trae `id`, `banda`, `album` y `anio` (como `senales.metal_tracker`). `sesion` es una
    `SesionMetalTracker` (si no viene, se arma con `credenciales()`); `qbittorrent`, un `QBittorrent`.
    Devuelve siempre un diccionario: `{"ok": True, "carpeta": ..., "id": ...}` o `{"ok": False, "motivo": ...}`;
    los motivos: sin_credenciales_metal_tracker, lanzamiento_incompleto, configuracion_invalida (la `raiz` no
    está bajo el disco que ve el contenedor), no_se_pudo_preparar (la carpeta de trabajo no se pudo crear),
    login_fallido, torrent_invalido, sin_conexion (metal-tracker), qbittorrent_caido, qbittorrent_rechazo,
    error_qbittorrent, torrent_perdido, sin_semillas, tiempo_agotado, ya_existe, sin_archivos y
    no_se_pudo_mover. Si hay `preservado_en`, ahí quedó lo descargado (y no se borró nada).
    """
    id_lanzamiento = lanzamiento.get("id")
    id_texto = str(id_lanzamiento)
    try:
        if not _ID.fullmatch(id_texto):
            raise ValueError(f"id de lanzamiento inválido: {id_texto!r}")
        nombre = nombre_carpeta(lanzamiento)
    except ValueError as exc:
        return _fallo("lanzamiento_incompleto", id_lanzamiento, str(exc))
    raiz = Path(raiz)
    if sesion is None:
        datos = credenciales()
        if datos is None:
            print("Metal-tracker: faltan METAL_TRACKER_USUARIO y METAL_TRACKER_CLAVE en el entorno.", flush=True)
            return {"ok": False, "motivo": "sin_credenciales_metal_tracker"}
        sesion = SesionMetalTracker(*datos)
    staging = raiz / ".descargando" / id_texto
    try:
        ruta_contenedor(staging)  # antes de gastar un login: si el contenedor no ve esta ruta, nada se puede bajar
    except ValueError as exc:
        return _fallo("configuracion_invalida", id_lanzamiento, str(exc))
    destino = raiz / nombre
    try:
        if destino.exists():
            return _fallo("ya_existe", id_lanzamiento, f"{destino} ya existe", preservado_en=None)
        staging_nuevo = not staging.exists()
    except OSError as exc:
        return _fallo("no_se_pudo_preparar", id_lanzamiento, f"{type(exc).__name__}: {exc.strerror or exc}")
    qbit = qbittorrent if qbittorrent is not None else QBittorrent()
    etiqueta = f"mt-{id_texto}"

    def fallo_al_preparar(motivo, detalle):
        if staging_nuevo:
            _borrar_staging(staging)  # nada se llegó a agregar: no queda nadie escribiendo ahí
        return _fallo(motivo, id_lanzamiento, detalle)

    try:
        if qbit.info(etiqueta):
            _decir(id_texto, "el torrent ya está en qBittorrent; se retoma la espera")
        else:
            _decir(id_texto, f"iniciando sesión para bajar «{nombre}»")
            sesion.iniciar()
            torrent = sesion.bajar_torrent(id_texto)
            staging.mkdir(parents=True, exist_ok=True)
            qbit.agregar(torrent, staging, etiqueta)
            _decir(id_texto, "agregado a qBittorrent")
    except ErrorDescarga as exc:
        return fallo_al_preparar(exc.motivo, exc.detalle)
    except requests.RequestException as exc:  # antes que OSError y ValueError: es subclase de las dos
        return fallo_al_preparar("sin_conexion", type(exc).__name__)
    except ValueError as exc:  # p. ej. `ruta_contenedor` dentro de `agregar`
        return fallo_al_preparar("configuracion_invalida", str(exc))
    except OSError as exc:  # p. ej. `staging.mkdir`
        return fallo_al_preparar("no_se_pudo_preparar", f"{type(exc).__name__}: {exc.strerror or exc}")

    info, fallo, maximo = _esperar(qbit, etiqueta, id_texto, dormir, reloj, espera_max_s, sin_avance_s)
    if fallo is not None:
        return _abandonar(qbit, info, staging, fallo, id_lanzamiento, completo=maximo >= 1.0)

    # Antes de quitar el torrent se comprueba que lo bajado está donde se espera: si el mapeo de rutas del
    # contenedor está mal, el torrent (con su `content_path`) es lo único que dice dónde cayeron los archivos.
    try:
        hay_archivos = bool(_contenido(staging))
    except OSError as exc:
        _decir(id_texto, f"no se pudo leer {staging}; el torrent se deja en qBittorrent")
        return _fallo("no_se_pudo_mover", id_lanzamiento, f"{type(exc).__name__}: {exc.strerror or exc}",
                      preservado_en=staging)
    if not hay_archivos:
        detalle = f"el torrent está al 100 % pero {staging} está vacía (revisa el mapeo de rutas del contenedor)"
        if info.get("content_path"):
            detalle += f"; qBittorrent dice que los dejó en {info['content_path']}"
        _decir(id_texto, "completa pero sin archivos en la carpeta de trabajo; el torrent se queda en qBittorrent")
        return _fallo("sin_archivos", id_lanzamiento, detalle, preservado_en=staging)

    _decir(id_texto, "descarga completa; se quita el torrent de qBittorrent (los archivos se quedan)")
    error_quitar = _quitar(qbit, info["hash"])
    if error_quitar is not None:
        return _fallo(error_quitar.motivo, id_lanzamiento, error_quitar.detalle, preservado_en=staging)
    if destino.exists():
        _decir(id_texto, f"{destino} ya existe; lo descargado queda en {staging}")
        return _fallo("ya_existe", id_lanzamiento, f"{destino} apareció mientras se bajaba", preservado_en=staging)
    try:
        _mover_contenido(staging, destino)
    except ErrorDescarga as exc:  # la carpeta se vació entre la comprobación y el movimiento
        return _fallo(exc.motivo, id_lanzamiento, exc.detalle, preservado_en=staging)
    except OSError as exc:
        _decir(id_texto, f"no se pudo mover a {destino}; lo descargado queda en {staging}")
        return _fallo("no_se_pudo_mover", id_lanzamiento, f"{type(exc).__name__}: {exc.strerror or exc}",
                      preservado_en=staging)
    _borrar_staging(staging)
    _decir(id_texto, f"listo en {destino}")
    return {"ok": True, "carpeta": str(destino), "id": id_lanzamiento}


def _abandonar(qbit, info, staging, fallo, id_lanzamiento, completo=False):
    """Cierra una descarga que no terminó: quita el torrent (sin sus archivos) y, salvo que haya motivo para
    conservarla, borra su carpeta de trabajo.

    La carpeta se conserva (y el resultado trae `preservado_en`) cuando: qBittorrent no dejó quitar el torrent (puede
    seguir vivo y escribiendo ahí), el torrent nunca se vio (sin hash no se puede quitar, y puede aparecer),
    el fallo es `error_qbittorrent` (puede ser pasajero o de un mapeo de rutas) o el torrent llegó al 100 %
    (`completo`): ahí hay una descarga entera que no se debe tirar por un estado raro o por el tiempo.
    """
    id_texto = str(id_lanzamiento)
    _decir(id_texto, f"se da por fallida: {fallo.motivo}")
    if fallo.motivo not in MOTIVOS_DE_ABANDONO:
        return _fallo(fallo.motivo, id_lanzamiento, fallo.detalle, preservado_en=staging)
    if fallo.motivo != "torrent_perdido":  # si ya no está en el cliente, no hay nada que quitar
        hash_ = (info or {}).get("hash")
        if not hash_:
            _decir(id_texto, "el torrent no llegó a verse en qBittorrent; se deja la carpeta de trabajo")
            return _fallo(fallo.motivo, id_lanzamiento, fallo.detalle, preservado_en=staging)
        error_quitar = _quitar(qbit, hash_)
        if error_quitar is not None:
            _decir(id_texto, f"no se pudo quitar el torrent ({error_quitar.motivo}); se deja la carpeta de trabajo")
            return _fallo(fallo.motivo, id_lanzamiento, fallo.detalle, preservado_en=staging)
    if completo or fallo.motivo in MOTIVOS_QUE_CONSERVAN:
        _decir(id_texto, f"lo descargado queda en {staging}")
        return _fallo(fallo.motivo, id_lanzamiento, fallo.detalle, preservado_en=staging)
    _borrar_staging(staging)
    return _fallo(fallo.motivo, id_lanzamiento, fallo.detalle)
