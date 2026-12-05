"""Tests de `fuentes/torrent.py`: la descarga de un lanzamiento de metal-tracker por el qBittorrent del usuario.

Ninguna prueba toca la red ni el qBittorrent real: el HTTP va por un adaptador falso montado en una
`requests.Session` verdadera (así se ve el cuerpo exacto que viajaría), y `descargar` se prueba con un
qBittorrent y una sesión de metal-tracker en memoria. Toda la carpeta de trabajo es un directorio temporal.

Cada prueba dice en un comentario qué defecto de producción atraparía.
"""
import email.parser
import io
import json
import shutil
import tempfile
import urllib.parse
from pathlib import Path

import pytest
import requests

import config
from fuentes import torrent as tr

FIXTURES = Path(__file__).parent / "fixtures" / "metal_tracker"
HOST = "https://en.metal-tracker.com"
USUARIO = "usuario-de-prueba"
CLAVE = "clave-secreta-de-prueba"


def _leer(nombre):
    return (FIXTURES / nombre).read_text(encoding="utf-8")


PAGINA_LOGIN = _leer("login_form.html")
PAGINA_INICIO = "<html><body><div class='loginbox'>Hola, usuario-de-prueba</div></body></html>"


def _bencode(valor):
    if isinstance(valor, int):
        return b"i%de" % valor
    if isinstance(valor, bytes):
        return b"%d:%s" % (len(valor), valor)
    if isinstance(valor, str):
        return _bencode(valor.encode("utf-8"))
    if isinstance(valor, list):
        return b"l" + b"".join(_bencode(v) for v in valor) + b"e"
    return b"d" + b"".join(_bencode(k) + _bencode(v) for k, v in sorted(valor.items())) + b"e"


TORRENT = _bencode({
    "announce": "http://tracker.example/announce",
    "info": {"name": "Banda - Album", "piece length": 16384, "pieces": b"a" * 20, "length": 3},
})


class AdaptadorFalso(requests.adapters.BaseAdapter):
    """Responde cada petición con lo que dicte `responder(request)`: `(estado, cuerpo, cabeceras)` o una excepción."""

    def __init__(self, responder):
        super().__init__()
        self.responder = responder
        self.peticiones = []

    def send(self, request, **kwargs):
        self.peticiones.append(request)
        resultado = self.responder(request)
        if isinstance(resultado, Exception):
            raise resultado
        estado, cuerpo, cabeceras = (tuple(resultado) + (None,))[:3]
        if isinstance(cuerpo, str):
            cuerpo = cuerpo.encode("utf-8")
        respuesta = requests.Response()
        respuesta.status_code = estado
        respuesta._content = cuerpo
        respuesta._content_consumed = True
        respuesta.raw = io.BytesIO(cuerpo)
        respuesta.headers.update(cabeceras or {})
        respuesta.url = request.url
        respuesta.request = request
        respuesta.encoding = "utf-8"
        return respuesta

    def close(self):
        pass


def http_falso(responder):
    adaptador = AdaptadorFalso(responder)
    sesion = requests.Session()
    sesion.mount("https://", adaptador)
    sesion.mount("http://", adaptador)
    return sesion, adaptador


def sitio_falso(login="ok", descarga=(200, TORRENT, {})):
    """metal-tracker de mentira: la página de login, el POST del login y la descarga del torrent."""

    def responder(request):
        if request.url == f"{HOST}/user/login.html" and request.method == "GET":
            return 200, PAGINA_LOGIN
        if request.url == f"{HOST}/user/login.html" and request.method == "POST":
            if login == "ok":
                return 302, "", {"Location": "/"}
            return 200, PAGINA_LOGIN
        if request.url == f"{HOST}/":
            return 200, PAGINA_INICIO
        if "/torrents/download/id/" in request.url:
            # Una lista se sirve en orden, una respuesta por pedido.
            return descarga.pop(0) if isinstance(descarga, list) else descarga
        return 404, "no existe"

    return http_falso(responder)


def sesion_mt(login="ok", descarga=(200, TORRENT, {})):
    http, adaptador = sitio_falso(login, descarga)
    return tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=lambda s: None), adaptador


def campos_multipart(peticion):
    """Los campos de un cuerpo multipart/form-data: `{nombre: bytes}`, y aparte los nombres de archivo."""
    cuerpo = peticion.body if isinstance(peticion.body, bytes) else peticion.body.read()
    cabecera = b"Content-Type: " + peticion.headers["Content-Type"].encode() + b"\r\n\r\n"
    mensaje = email.parser.BytesParser().parsebytes(cabecera + cuerpo)
    campos, archivos = {}, {}
    for parte in mensaje.get_payload():
        nombre = parte.get_param("name", header="content-disposition")
        campos[nombre] = parte.get_payload(decode=True)
        archivo = parte.get_filename()
        if archivo:
            archivos[nombre] = archivo
    return campos, archivos


# --- credenciales y sesión de metal-tracker -------------------------------------------------------------------


@pytest.mark.parametrize("entorno", [
    {},
    {"METAL_TRACKER_USUARIO": USUARIO},
    {"METAL_TRACKER_CLAVE": CLAVE},
    {"METAL_TRACKER_USUARIO": "", "METAL_TRACKER_CLAVE": CLAVE},
    {"METAL_TRACKER_USUARIO": USUARIO, "METAL_TRACKER_CLAVE": ""},
])
def test_credenciales_incompletas_son_none(monkeypatch, entorno):
    # Defecto que atrapa: un .env a medias (solo el usuario, o la clave vacía) se tomaría por válido y el
    # login se intentaría con una clave vacía, que el sitio cuenta como intento fallido de la cuenta.
    monkeypatch.delenv("METAL_TRACKER_USUARIO", raising=False)
    monkeypatch.delenv("METAL_TRACKER_CLAVE", raising=False)
    for nombre, valor in entorno.items():
        monkeypatch.setenv(nombre, valor)
    assert tr.credenciales() is None


def test_credenciales_completas(monkeypatch):
    # Defecto que atrapa: leer las variables con otro nombre y no encontrar nunca las del usuario.
    monkeypatch.setenv("METAL_TRACKER_USUARIO", USUARIO)
    monkeypatch.setenv("METAL_TRACKER_CLAVE", CLAVE)
    assert tr.credenciales() == (USUARIO, CLAVE)


@pytest.mark.parametrize("url", [
    f"{HOST}/torrents/download/id/370492.html?x=1",           # con consulta
    f"{HOST}/torrents/download/id/370492.html#a",             # con fragmento
    f"{HOST}/torrents/download/id/abc.html",                  # id que no son dígitos
    f"{HOST}/torrents/download/id/.html",                     # sin id
    f"{HOST}/torrents/download/id/370492.html/",              # ruta más larga
    f"{HOST}/torrents/download/id/3704/92.html",              # id con barra
    f"{HOST}/torrents/download/id/../370492.html",            # salto de ruta
    f"{HOST}/torrents/370492.html",                           # página de lanzamiento, no descarga
    f"{HOST}/user/login.html",                                # otra página del sitio
    "http://en.metal-tracker.com/torrents/download/id/370492.html",         # sin https
    "https://www.metal-tracker.com/torrents/download/id/370492.html",       # otro subdominio
    "https://en.metal-tracker.com.evil.example/torrents/download/id/1.html",  # host con el nuestro de prefijo
    "https://usuario@en.metal-tracker.com/torrents/download/id/370492.html",  # credenciales en la URL
    "https://en.metal-tracker.com:8443/torrents/download/id/370492.html",   # otro puerto
    "https://evil.example/torrents/download/id/370492.html",
    "",
])
def test_guarda_rechaza_toda_url_que_no_sea_la_descarga(url):
    # Defecto que atrapa: una guarda floja (prefijo de host, consulta, otro esquema) deja que el módulo que
    # lleva la clave del usuario pida páginas o hosts ajenos.
    with pytest.raises(ValueError):
        tr.validar_url_descarga(url)


def test_guarda_acepta_la_url_de_descarga():
    # Defecto que atrapa: una guarda tan estricta que rechaza la única URL que sí debe pedirse.
    url = f"{HOST}/torrents/download/id/370492.html"
    assert tr.validar_url_descarga(url) == url


def test_bajar_torrent_pide_exactamente_la_url_de_descarga():
    # Defecto que atrapa: armar la URL de otra forma (con consulta, otro host) o devolver algo distinto de los bytes.
    sesion, adaptador = sesion_mt()
    sesion.iniciar()
    assert sesion.bajar_torrent(370492) == TORRENT
    ultima = adaptador.peticiones[-1]
    assert (ultima.method, ultima.url) == ("GET", f"{HOST}/torrents/download/id/370492.html")


@pytest.mark.parametrize("id_", ["12/../x", "12.html?a=1", "abc", "", "-5", "1 2"])
def test_bajar_torrent_con_id_raro_no_pide_nada(id_):
    # Defecto que atrapa: un id sin validar que se cuela en la URL antes de la guarda y pide otra página.
    sesion, adaptador = sesion_mt()
    with pytest.raises(ValueError):
        sesion.bajar_torrent(id_)
    assert adaptador.peticiones == []


def test_login_pagina_de_login_en_vez_de_torrent_es_login_fallido():
    # Defecto que atrapa: guardar la página HTML de login como si fuera un .torrent y dársela a qBittorrent,
    # en vez de avisar que la sesión no sirve.
    sesion, _ = sesion_mt(descarga=(200, PAGINA_LOGIN, {"Content-Type": "text/html"}))
    sesion.iniciar()
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.bajar_torrent(370492)
    assert exc.value.motivo == "login_fallido"


def test_redireccion_a_login_es_login_fallido():
    # Defecto que atrapa: tratar la redirección del sitio hacia /user/login.html como un torrent vacío o seguirla.
    sesion, _ = sesion_mt(descarga=(302, "", {"Location": "/user/login.html"}))
    sesion.iniciar()
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.bajar_torrent(370492)
    assert exc.value.motivo == "login_fallido"


@pytest.mark.parametrize("cuerpo", [
    b"",
    b"<html><body>Error</body></html>",
    b"d3:fooi1ee",                    # diccionario sin `info`
    b"d8:announce3:abce",             # idem
    b"l4:infodee",                    # empieza por `l`, no por `d`
    b"x" * 50,
])
def test_respuesta_que_no_es_torrent_es_torrent_invalido(cuerpo):
    # Defecto que atrapa: aceptar cualquier cuerpo 200 como torrent y fallar recién dentro de qBittorrent.
    sesion, _ = sesion_mt(descarga=(200, cuerpo, {}))
    sesion.iniciar()
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.bajar_torrent(370492)
    assert exc.value.motivo == "torrent_invalido"


PAGINA_PASAJERA = ("<html><head><title>Aviso</title><script>var x = 1;</script></head>"
                   "<body><p>Servidor ocupado: probá de nuevo en un minuto</p></body></html>")
HTML = {"Content-Type": "text/html"}


def descargas_pedidas(adaptador):
    return [p for p in adaptador.peticiones if "/torrents/download/id/" in p.url]


def test_una_pagina_html_pasajera_se_vuelve_a_pedir_una_vez(capsys):
    # Defecto que atrapa (2026-12-05): una página HTML pasajera del sitio en lugar del .torrent hacía fallar la
    # descarga aprobada, y el estreno no se volvía a ofrecer; 15 minutos después el mismo pedido traía el torrent.
    esperas = []
    http, adaptador = sitio_falso(descarga=[(200, PAGINA_PASAJERA, HTML), (200, TORRENT, {})])
    sesion = tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=esperas.append)
    sesion.iniciar()

    assert sesion.bajar_torrent(370492) == TORRENT

    assert len(descargas_pedidas(adaptador)) == 2
    assert tr.ESPERA_REINTENTO_TORRENT_S in esperas
    # Lo que decía la página queda en el log del paso, sin el código de la página.
    salida = capsys.readouterr().out
    assert "Servidor ocupado: probá de nuevo en un minuto" in salida
    assert "var x" not in salida


def test_si_la_pagina_html_vuelve_a_salir_no_insiste_mas():
    # Defecto que atrapa: insistir sin fin contra un sitio que pide no hacerlo.
    sesion, adaptador = sesion_mt(descarga=(200, PAGINA_PASAJERA, HTML))
    sesion.iniciar()
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.bajar_torrent(370492)
    assert exc.value.motivo == "torrent_invalido"
    assert len(descargas_pedidas(adaptador)) == 2


def test_la_pagina_de_login_no_se_reintenta():
    # Defecto que atrapa: esperar un minuto y volver a pedir con una sesión que ya no sirve.
    sesion, adaptador = sesion_mt(descarga=(200, PAGINA_LOGIN, HTML))
    sesion.iniciar()
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.bajar_torrent(370492)
    assert exc.value.motivo == "login_fallido"
    assert len(descargas_pedidas(adaptador)) == 1


@pytest.mark.parametrize("estado, motivo", [(404, "torrent_invalido"), (403, "login_fallido"),
                                            (429, "sin_conexion"), (503, "sin_conexion")])
def test_estado_http_de_la_descarga_se_traduce_a_un_motivo(estado, motivo):
    # Defecto que atrapa: leer el cuerpo de un 404/503 como si fuera el torrent, o reintentar a ciegas un 429
    # (el sitio pide no insistir) y no dejar claro si el fallo es del sitio o de la cuenta.
    sesion, _ = sesion_mt(descarga=(estado, "no", {}))
    sesion.iniciar()
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.bajar_torrent(370492)
    assert exc.value.motivo == motivo


def test_iniciar_usa_los_campos_del_formulario_de_la_pagina():
    # Defecto que atrapa: hardcodear nombres de campo que no son los del formulario real (UserLogin[...]) y que el
    # login falle siempre; o mandar la clave a otra ruta que la del formulario.
    sesion, adaptador = sesion_mt()
    sesion.iniciar()
    get, post = adaptador.peticiones[0], adaptador.peticiones[1]
    assert (get.method, get.url) == ("GET", f"{HOST}/user/login.html")
    assert (post.method, post.url) == ("POST", f"{HOST}/user/login.html")
    cuerpo = requests.utils.unquote(post.body).replace("+", " ")
    assert f"UserLogin[username]={USUARIO}" in cuerpo
    assert f"UserLogin[password]={CLAVE}" in cuerpo


def test_iniciar_lee_el_token_csrf_del_formulario():
    # Defecto que atrapa: ignorar un campo oculto (token CSRF) del formulario, y que el sitio rechace el login.
    pagina = PAGINA_LOGIN.replace(
        '<div class="row submit">', '<input type="hidden" name="YII_CSRF_TOKEN" value="token-de-prueba"/>'
        '<div class="row submit">')
    assert "token-de-prueba" in pagina

    def responder(request):
        if request.url == f"{HOST}/":
            return 200, PAGINA_INICIO
        if request.method == "GET":
            return 200, pagina
        return 302, "", {"Location": "/"}

    http, adaptador = http_falso(responder)
    tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=lambda s: None).iniciar()
    assert "YII_CSRF_TOKEN=token-de-prueba" in adaptador.peticiones[1].body


def test_iniciar_no_manda_la_clave_a_un_formulario_de_otro_sitio():
    # Defecto que atrapa: publicar la clave del usuario en la `action` de un formulario que apunta fuera del sitio
    # (página alterada, redirección de un proxy).
    pagina = PAGINA_LOGIN.replace('class="loginform" id="yw0" action="/user/login.html"',
                                  'class="loginform" id="yw0" action="https://evil.example/robar"')
    assert "evil.example" in pagina
    http, adaptador = http_falso(lambda request: (200, pagina))
    sesion = tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=lambda s: None)
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.iniciar()
    assert exc.value.motivo == "login_fallido"
    assert [p.method for p in adaptador.peticiones] == ["GET"]


def test_iniciar_con_clave_mala_es_login_fallido_y_no_filtra_la_clave(capsys):
    # Defecto que atrapa: seguir como si nada cuando el sitio vuelve a mostrar el formulario (clave mala), y dejar
    # la clave en el mensaje del error o en lo que se imprime.
    sesion, _ = sesion_mt(login="mal")
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.iniciar()
    assert exc.value.motivo == "login_fallido"
    visible = capsys.readouterr().out + str(exc.value) + repr(exc.value) + exc.value.detalle
    assert CLAVE not in visible


def test_sin_conexion_con_metal_tracker():
    # Defecto que atrapa: dejar escapar la excepción de `requests` y tumbar el servicio en vez de informar
    # `sin_conexion` para reintentar más tarde.
    http, _ = http_falso(lambda request: requests.ConnectionError("sin red"))
    sesion = tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=lambda s: None)
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.iniciar()
    assert exc.value.motivo == "sin_conexion"


def test_pide_con_cortesia_entre_peticiones():
    # Defecto que atrapa: lanzar login, POST y descarga seguidos contra un sitio que pide al menos unos segundos
    # entre peticiones.
    esperas = []
    http, _ = sitio_falso()
    sesion = tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=esperas.append)
    sesion.iniciar()
    sesion.bajar_torrent(370492)
    assert len(esperas) >= 2 and min(esperas) >= 3


# --- rutas y nombre de la carpeta -----------------------------------------------------------------------------


@pytest.fixture
def raiz_temporal(monkeypatch):
    """Un «disco compartido» temporal: el host ve `<tmp>/disco` y el contenedor lo ve como `/data`."""
    base = Path(tempfile.mkdtemp(prefix="test_torrent_"))
    disco = base / "disco"
    (disco / "metal-tracker").mkdir(parents=True)
    monkeypatch.setattr(config, "QBITTORRENT_RUTA_HOST", disco)
    monkeypatch.setattr(config, "QBITTORRENT_RUTA_CONTENEDOR", "/data")
    yield disco / "metal-tracker"
    shutil.rmtree(base, ignore_errors=True)


def test_ruta_contenedor_traduce_la_ruta_del_host(raiz_temporal):
    # Defecto que atrapa: mandarle a qBittorrent la ruta del host (que el contenedor no ve) como carpeta de
    # descarga, y que el archivo caiga en una ruta que no existe en el disco compartido.
    ruta = raiz_temporal / ".descargando" / "370492"
    assert tr.ruta_contenedor(ruta) == "/data/metal-tracker/.descargando/370492"
    assert tr.ruta_contenedor(raiz_temporal.parent) == "/data"


@pytest.mark.parametrize("fuera", ["/etc/passwd", "/tmp/otra", "{raiz}/../../fuera", "relativa/carpeta"])
def test_ruta_contenedor_fuera_de_la_raiz_es_value_error(raiz_temporal, fuera):
    # Defecto que atrapa: una ruta que sale del disco compartido (también con `..`) traducida a un `/data/...`
    # inventado, en vez de avisar que qBittorrent no puede escribir ahí.
    with pytest.raises(ValueError):
        tr.ruta_contenedor(fuera.format(raiz=raiz_temporal))


@pytest.mark.parametrize("lanzamiento, esperado", [
    ({"banda": "Suppuration", "album": "Cult Of Pain", "anio": 2025}, "Suppuration - Cult Of Pain (2025)"),
    ({"banda": "AC/DC", "album": "Who Made Who: Live?", "anio": 2026}, "ACDC - Who Made Who Live (2026)"),
    ({"banda": "  Dos   Espacios ", "album": "El\tAlbum", "anio": 2025}, "Dos Espacios - El Album (2025)"),
    ({"banda": "Sin Año", "album": "Demo", "anio": None}, "Sin Año - Demo"),
    ({"banda": 'Comillas "x" <y>|z', "album": "..Oculto.", "anio": 2025}, "Comillas x yz - Oculto (2025)"),
])
def test_nombre_carpeta(lanzamiento, esperado):
    # Defecto que atrapa: un nombre con `/` (crea subcarpetas o sale de la raíz), con caracteres que el disco
    # rechaza o con espacios dobles que luego no calzan con el nombre que busca el resto del pipeline.
    assert tr.nombre_carpeta(lanzamiento) == esperado


# --- qBittorrent ----------------------------------------------------------------------------------------------


def qbit_falso(responder):
    http, adaptador = http_falso(responder)
    return tr.QBittorrent("http://localhost:8090", sesion=http), adaptador


def test_agregar_manda_ruta_del_contenedor_categoria_etiqueta_y_limites_en_cero(raiz_temporal):
    # Defecto que atrapa: dejar que qBittorrent siga sembrando tras terminar (S1: ratio y tiempo en 0), guardar en la
    # categoría equivocada, perder la etiqueta con la que luego se busca el torrent, o pedirlo pausado.
    qbit, adaptador = qbit_falso(lambda request: (200, '{"success_count":1,"failure_count":0,"pending_count":0}'))
    qbit.agregar(TORRENT, raiz_temporal / ".descargando" / "370492", "mt-370492")
    peticion = adaptador.peticiones[0]
    assert (peticion.method, peticion.url) == ("POST", "http://localhost:8090/api/v2/torrents/add")
    campos, archivos = campos_multipart(peticion)
    assert campos["torrents"] == TORRENT and archivos["torrents"].endswith(".torrent")
    assert campos["savepath"] == b"/data/metal-tracker/.descargando/370492"
    assert campos["category"] == config.QBITTORRENT_CATEGORIA.encode()
    assert campos["tags"] == b"mt-370492"
    assert campos["ratioLimit"] == b"0" and campos["seedingTimeLimit"] == b"0"
    assert campos["shareLimitAction"] == b"Stop"      # sin esto, el límite usa la acción global del usuario
    assert campos["stopped"] == b"false" and campos["paused"] == b"false"
    assert campos["autoTMM"] == b"false"              # con TMM, qBittorrent ignora el savepath
    assert campos["contentLayout"] == b"Original"     # la carpeta del torrent tal cual, sin envolverla de nuevo


def test_agregar_traduce_los_rechazos_de_qbittorrent(raiz_temporal):
    # Defecto que atrapa: tomar por agregado un torrent que qBittorrent rechazó (415 archivo malo, 409 ya estaba),
    # y quedarse esperando uno que nunca va a existir.
    for estado, motivo in ((415, "torrent_invalido"), (409, "qbittorrent_rechazo"), (400, "qbittorrent_rechazo")):
        qbit, _ = qbit_falso(lambda request, e=estado: (e, "no"))
        with pytest.raises(tr.ErrorDescarga) as exc:
            qbit.agregar(TORRENT, raiz_temporal / "x", "mt-1")
        assert exc.value.motivo == motivo


@pytest.mark.parametrize("fallo", [requests.ConnectionError("conexión rechazada"), requests.Timeout("lento"),
                                   (502, "bad gateway"), (503, "")])
def test_qbittorrent_caido(raiz_temporal, fallo):
    # Defecto que atrapa: tumbar el servicio con la excepción cruda de `requests` cuando el contenedor está apagado
    # o reiniciando, en vez de informar `qbittorrent_caido` y seguir con otra cosa.
    qbit, _ = qbit_falso(lambda request: fallo)
    for llamada in (lambda: qbit.agregar(TORRENT, raiz_temporal / "x", "mt-1"),
                    lambda: qbit.info("mt-1"), lambda: qbit.quitar("abc")):
        with pytest.raises(tr.ErrorDescarga) as exc:
            llamada()
        assert exc.value.motivo == "qbittorrent_caido"


def test_info_devuelve_los_cinco_datos_del_torrent_de_esa_etiqueta():
    # Defecto que atrapa: leer la lista completa del usuario y tomar el torrent de otra app (sin filtrar por la
    # etiqueta y la categoría), o perder algún dato que el bucle de espera necesita.
    cuerpo = json.dumps([{"hash": "abc123", "progress": 0.5, "state": "downloading", "num_seeds": 4,
                          "content_path": "/data/x", "name": "ruido", "tags": "mt-370492"}])
    qbit, adaptador = qbit_falso(lambda request: (200, cuerpo))
    assert qbit.info("mt-370492") == {"hash": "abc123", "progress": 0.5, "state": "downloading", "num_seeds": 4,
                                      "content_path": "/data/x"}
    peticion = adaptador.peticiones[0]
    consulta = urllib_consulta(peticion.url)
    assert peticion.method == "GET" and peticion.url.startswith("http://localhost:8090/api/v2/torrents/info?")
    assert consulta["tag"] == ["mt-370492"] and consulta["category"] == [config.QBITTORRENT_CATEGORIA]


def test_info_sin_torrent_es_none():
    # Defecto que atrapa: indexar una lista vacía (IndexError) cuando el torrent aún no aparece o el usuario lo quitó.
    qbit, _ = qbit_falso(lambda request: (200, "[]"))
    assert qbit.info("mt-1") is None


@pytest.mark.parametrize("hash_", ["all", "", "abc|def", "../x", "abc def"])
def test_quitar_rechaza_lo_que_no_es_un_hash(hash_):
    # Defecto que atrapa: mandar `hashes=all` (o una lista con `|`) y quitar del cliente los torrents de otras
    # apps del usuario por un hash vacío o mal armado.
    qbit, adaptador = qbit_falso(lambda request: (200, ""))
    with pytest.raises(ValueError):
        qbit.quitar(hash_)
    assert adaptador.peticiones == []


def test_quitar_no_borra_los_archivos():
    # Defecto que atrapa: borrar del disco lo recién descargado al quitar el torrent (deleteFiles=true), o
    # quitar todos los torrents del usuario por mandar `hashes=all`.
    qbit, adaptador = qbit_falso(lambda request: (200, ""))
    qbit.quitar("abc123")
    peticion = adaptador.peticiones[0]
    assert (peticion.method, peticion.url) == ("POST", "http://localhost:8090/api/v2/torrents/delete")
    assert urllib_consulta("?" + peticion.body) == {"hashes": ["abc123"], "deleteFiles": ["false"]}


def urllib_consulta(url):
    return urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)


# --- descargar: el paso completo ------------------------------------------------------------------------------

LANZAMIENTO = {"id": 370492, "banda": "Eleine", "album": "The Water Taste Of Blood", "anio": 2025}
NOMBRE = "Eleine - The Water Taste Of Blood (2025)"
CONTENIDO_CARPETA = {"Eleine - The Water Taste Of Blood [320]/01 - Intro.mp3": b"a",
                     "Eleine - The Water Taste Of Blood [320]/02 - Tema.mp3": b"bb"}
CONTENIDO_SUELTO = {"01 - Intro.mp3": b"a", "02 - Tema.mp3": b"bb"}
# Como arma metal-tracker sus torrents: «Banda (País)/Año - Álbum/temas».
CONTENIDO_BANDA_Y_DISCO = {"Eleine (Sweden)/2025 - The Water Taste Of Blood/01 - Intro.mp3": b"a",
                           "Eleine (Sweden)/2025 - The Water Taste Of Blood/02 - Tema.mp3": b"bb"}
GUION_NORMAL = [(0.3, "downloading", 5), (0.7, "downloading", 5), (1.0, "stalledUP", 0)]


class Reloj:
    """El tiempo es de mentira: `dormir` lo adelanta y nadie espera de verdad."""

    def __init__(self):
        self.t = 0.0

    def ahora(self):
        return self.t

    def dormir(self, segundos):
        self.t += segundos


class QbitEnMemoria:
    """qBittorrent de mentira: `guion` son los `(progreso, estado, semillas)` que irá viendo `info`."""

    def __init__(self, guion=GUION_NORMAL, contenido=CONTENIDO_CARPETA, parcial=False, caido_en=None,
                 cortes=(), ruta_previa=None, al_completar=None, quitar_falla=None, content_path="/data/x"):
        self.guion = list(guion)
        self.quitar_falla = quitar_falla  # excepción que lanza `quitar` (el cliente no deja quitar el torrent)
        self.content_path = content_path
        self.contenido = contenido
        self.parcial = parcial
        self.caido_en = caido_en
        self.cortes = list(cortes)  # una entrada por consulta a `info`: True si esa consulta falla
        self.al_completar = al_completar
        self.ruta = Path(ruta_previa) if ruta_previa else None
        self.llamadas = []
        self.agregados = []
        self.quitados = []
        self.contenido_al_quitar = None

    def _escribir(self, relativos):
        for relativa, datos in relativos.items():
            archivo = self.ruta / relativa
            archivo.parent.mkdir(parents=True, exist_ok=True)
            archivo.write_bytes(datos)

    def agregar(self, torrent_bytes, ruta_host, etiqueta):
        self.llamadas.append("agregar")
        if self.caido_en == "agregar":
            raise tr.ErrorDescarga("qbittorrent_caido", "no responde")
        self.agregados.append((torrent_bytes, Path(ruta_host), etiqueta))
        self.ruta = Path(ruta_host)
        if self.parcial:
            self._escribir({"Eleine - The Water Taste Of Blood [320]/01 - Intro.mp3.part": b"x"})

    def info(self, etiqueta):
        self.llamadas.append("info")
        if self.caido_en == "info" or (self.cortes and self.cortes.pop(0)):
            raise tr.ErrorDescarga("qbittorrent_caido", "no responde")
        if self.ruta is None:
            return None
        paso = self.guion.pop(0) if len(self.guion) > 1 else self.guion[0]
        if paso is None:
            return None
        progreso, estado, semillas = paso
        if progreso >= 1.0 and self.contenido:
            self._escribir(self.contenido)
            if self.al_completar:
                self.al_completar()
        return {"hash": "abc123", "progress": progreso, "state": estado, "num_seeds": semillas,
                "content_path": self.content_path}

    def quitar(self, hash_):
        self.llamadas.append("quitar")
        if self.quitar_falla is not None:
            raise self.quitar_falla
        self.quitados.append(hash_)
        self.contenido_al_quitar = sorted(p.name for p in self.ruta.iterdir()) if self.ruta.exists() else None


class SesionFalsa:
    def __init__(self, iniciar_falla=None, bajar_falla=None):
        self.iniciar_falla = iniciar_falla
        self.bajar_falla = bajar_falla
        self.llamadas = []

    def iniciar(self):
        self.llamadas.append("iniciar")
        if self.iniciar_falla:
            raise self.iniciar_falla

    def bajar_torrent(self, id_lanzamiento):
        self.llamadas.append(("bajar", id_lanzamiento))
        if self.bajar_falla:
            raise self.bajar_falla
        return TORRENT


def correr(raiz, qbit, sesion=None, lanzamiento=LANZAMIENTO, reloj=None, **kwargs):
    reloj = reloj or Reloj()
    return tr.descargar(lanzamiento, raiz=raiz, qbittorrent=qbit,
                        sesion=sesion if sesion is not None else SesionFalsa(),
                        dormir=reloj.dormir, reloj=reloj.ahora, **kwargs)


def test_sin_credenciales_no_toca_ni_metal_tracker_ni_qbittorrent(monkeypatch, raiz_temporal):
    # Defecto que atrapa: intentar el login o hablar con qBittorrent sin credenciales, en vez de contestar
    # `sin_credenciales_metal_tracker` para que el servicio avise al usuario.
    monkeypatch.delenv("METAL_TRACKER_USUARIO", raising=False)
    monkeypatch.delenv("METAL_TRACKER_CLAVE", raising=False)
    qbit = QbitEnMemoria()
    resultado = tr.descargar(LANZAMIENTO, raiz=raiz_temporal, qbittorrent=qbit)
    assert resultado == {"ok": False, "motivo": "sin_credenciales_metal_tracker"}
    assert qbit.llamadas == []


@pytest.mark.parametrize("contenido", [CONTENIDO_CARPETA, CONTENIDO_SUELTO, CONTENIDO_BANDA_Y_DISCO],
                         ids=["carpeta_unica", "archivos_sueltos", "banda_y_disco"])
def test_descarga_completa_mueve_a_banda_album_anio_y_quita_el_torrent(raiz_temporal, capsys, contenido):
    # Defecto que atrapa: dejar el contenido en la carpeta temporal o con el nombre del torrent (el resto del
    # pipeline busca «Banda - Album (Año)»), mover los archivos antes de quitar el torrent, dejar la carpeta
    # de trabajo, o imprimir la clave. Va por la guarda y el login reales con HTTP falso. Con «banda_y_disco»
    # (2026-12-05): los temas quedaban en una subcarpeta «Año - Álbum» y el render, que solo mira el primer
    # nivel, no encontraba audio.
    http, _ = sitio_falso()
    sesion = tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=lambda s: None)
    qbit = QbitEnMemoria(contenido=contenido)
    resultado = correr(raiz_temporal, qbit, sesion)
    destino = raiz_temporal / NOMBRE
    assert resultado == {"ok": True, "carpeta": str(destino), "id": 370492}
    # la carpeta única del torrent pasa a llamarse como el destino; los archivos sueltos entran en él
    assert sorted(p.name for p in destino.iterdir()) == ["01 - Intro.mp3", "02 - Tema.mp3"]
    assert (destino / "02 - Tema.mp3").read_bytes() == b"bb"
    assert not (raiz_temporal / ".descargando" / "370492").exists()
    torrent, ruta, etiqueta = qbit.agregados[0]
    assert (torrent, ruta, etiqueta) == (TORRENT, raiz_temporal / ".descargando" / "370492", "mt-370492")
    assert qbit.quitados == ["abc123"]
    assert qbit.contenido_al_quitar, "el torrent se quita con los archivos todavía en su sitio"
    salida = capsys.readouterr()
    assert CLAVE not in salida.out + salida.err


def _staging(raiz):
    return raiz / ".descargando" / "370492"


def test_sin_semillas_se_rinde_y_limpia(raiz_temporal):
    # Defecto que atrapa: esperar para siempre un torrent sin semillas, dejarlo en el cliente del usuario o dejar
    # en el disco los pedazos que alcanzó a bajar.
    qbit = QbitEnMemoria(guion=[(0.0, "stalledDL", 0)], parcial=True)
    reloj = Reloj()
    resultado = correr(raiz_temporal, qbit, reloj=reloj, sin_avance_s=1800, espera_max_s=6 * 3600)
    assert resultado["ok"] is False and resultado["motivo"] == "sin_semillas"
    assert 1800 <= reloj.t < 3600
    assert qbit.quitados == ["abc123"]
    assert not _staging(raiz_temporal).exists()
    assert not (raiz_temporal / NOMBRE).exists()


def test_tiempo_agotado_aunque_avance_despacio(raiz_temporal):
    # Defecto que atrapa: una descarga que avanza una pizca cada rato (nunca «sin avance») que ocupa el cliente
    # y el turno del servicio sin límite.
    qbit = QbitEnMemoria(guion=[(0.001 * n, "downloading", 1) for n in range(1, 400)], parcial=True)
    resultado = correr(raiz_temporal, qbit, sin_avance_s=1800, espera_max_s=3600)
    assert resultado["ok"] is False and resultado["motivo"] == "tiempo_agotado"
    assert qbit.quitados == ["abc123"] and not _staging(raiz_temporal).exists()


def test_torrent_en_cola_no_cuenta_como_sin_semillas(raiz_temporal):
    # Defecto que atrapa: dar por muerto un torrent que el cliente del usuario tiene en cola (límite de descargas
    # activas de otras apps) y quitarlo antes de que le toque.
    guion = [(0.0, "queuedDL", 0)] * 100 + [(0.5, "downloading", 3), (1.0, "stalledUP", 0)]
    resultado = correr(raiz_temporal, QbitEnMemoria(guion=guion), sin_avance_s=1800, espera_max_s=6 * 3600)
    assert resultado["ok"] is True


def test_qbittorrent_en_error_quita_el_torrent_pero_conserva_lo_bajado(raiz_temporal):
    # Defecto que atrapa: R4-missingfiles-destroys-staging. Un `missingFiles` o `error` (el contenedor reinició
    # antes de montar el disco, un fallo de E/S) no prueba que lo bajado esté mal: borrar la carpeta de trabajo
    # tira horas de descarga que qBittorrent podría recuperar con una re-verificación.
    qbit = QbitEnMemoria(guion=[(0.2, "error", 0)], parcial=True)
    resultado = correr(raiz_temporal, qbit)
    assert resultado["ok"] is False and resultado["motivo"] == "error_qbittorrent"
    assert resultado["preservado_en"] == str(_staging(raiz_temporal))
    assert qbit.quitados == ["abc123"]                 # el torrent sale del cliente (sin sus archivos)
    assert (_staging(raiz_temporal) / "Eleine - The Water Taste Of Blood [320]" / "01 - Intro.mp3.part").exists()


def test_torrent_que_desaparece_del_cliente_es_torrent_perdido(raiz_temporal):
    # Defecto que atrapa: confundir un torrent que el usuario quitó a mano con «sin semillas», o intentar
    # quitar un hash que no existe.
    qbit = QbitEnMemoria(guion=[(0.2, "downloading", 2), None])
    resultado = correr(raiz_temporal, qbit)
    assert resultado["motivo"] == "torrent_perdido" and qbit.quitados == []
    assert not _staging(raiz_temporal).exists()


def test_destino_existente_al_terminar_es_ya_existe_y_deja_lo_descargado_en_staging(raiz_temporal):
    # Defecto que atrapa: pisar o mezclar con una carpeta que ya estaba, o borrar la descarga entera de horas
    # sin decir dónde quedó.
    destino = raiz_temporal / NOMBRE
    qbit = QbitEnMemoria(al_completar=lambda: destino.mkdir())
    resultado = correr(raiz_temporal, qbit)
    assert resultado["ok"] is False and resultado["motivo"] == "ya_existe"
    assert resultado["preservado_en"] == str(_staging(raiz_temporal))
    assert (_staging(raiz_temporal) / "Eleine - The Water Taste Of Blood [320]" / "01 - Intro.mp3").exists()
    assert list(destino.iterdir()) == []                 # la carpeta ajena queda intacta
    assert qbit.quitados == ["abc123"]


def test_destino_existente_antes_de_bajar_no_baja_nada(raiz_temporal):
    # Defecto que atrapa: bajar horas de torrent para descubrir al final que el álbum ya estaba.
    (raiz_temporal / NOMBRE).mkdir()
    qbit, sesion = QbitEnMemoria(), SesionFalsa()
    resultado = correr(raiz_temporal, qbit, sesion)
    assert resultado["motivo"] == "ya_existe"
    assert qbit.llamadas == [] and sesion.llamadas == []


def test_qbittorrent_caido_no_intenta_el_login(raiz_temporal):
    # Defecto que atrapa: iniciar sesión en metal-tracker (un intento más contra la cuenta) cuando el cliente de
    # torrents está apagado y de todos modos no se podrá bajar nada.
    qbit, sesion = QbitEnMemoria(caido_en="info"), SesionFalsa()
    resultado = correr(raiz_temporal, qbit, sesion)
    assert resultado["ok"] is False and resultado["motivo"] == "qbittorrent_caido"
    assert sesion.llamadas == []


def test_qbittorrent_caido_al_agregar_no_deja_carpeta_de_trabajo(raiz_temporal):
    # Defecto que atrapa: dejar una carpeta `.descargando/<id>` vacía y la excepción sin atrapar cuando el
    # cliente se cae justo al agregar.
    qbit = QbitEnMemoria(caido_en="agregar")
    # el primer `info` (para ver si ya estaba) responde; el que cae es `agregar`
    resultado = correr(raiz_temporal, qbit)
    assert resultado["motivo"] == "qbittorrent_caido"
    assert not _staging(raiz_temporal).exists()


@pytest.mark.parametrize("falla", [
    tr.ErrorDescarga("login_fallido", "no aceptó la clave"),
    tr.ErrorDescarga("sin_conexion", "metal-tracker: ConnectionError"),
])
def test_fallo_del_login_se_devuelve_y_no_agrega_nada(raiz_temporal, falla):
    # Defecto que atrapa: dejar escapar la excepción al servicio, o agregar a qBittorrent algo que no se pudo bajar.
    qbit, sesion = QbitEnMemoria(), SesionFalsa(iniciar_falla=falla)
    resultado = correr(raiz_temporal, qbit, sesion)
    assert resultado["ok"] is False and resultado["motivo"] == falla.motivo
    assert qbit.agregados == [] and not _staging(raiz_temporal).exists()


@pytest.mark.parametrize("motivo", ["torrent_invalido", "login_fallido"])
def test_fallo_al_bajar_el_torrent_se_devuelve(raiz_temporal, motivo):
    # Defecto que atrapa: lo mismo que arriba, pero cuando el login pasó y falla la descarga del .torrent.
    qbit = QbitEnMemoria()
    resultado = correr(raiz_temporal, qbit, SesionFalsa(bajar_falla=tr.ErrorDescarga(motivo, "x")))
    assert resultado["motivo"] == motivo and qbit.agregados == []


def test_retoma_el_torrent_que_ya_estaba_en_el_cliente(raiz_temporal):
    # Defecto que atrapa: tras un reinicio del servicio, volver a iniciar sesión y agregar un torrent que ya está
    # en el cliente (qBittorrent contesta 409 y la descarga nunca se cierra).
    staging = _staging(raiz_temporal)
    staging.mkdir(parents=True)
    qbit, sesion = QbitEnMemoria(ruta_previa=staging), SesionFalsa()
    resultado = correr(raiz_temporal, qbit, sesion)
    assert resultado["ok"] is True
    assert sesion.llamadas == [] and qbit.agregados == []


def test_un_corte_breve_de_qbittorrent_no_tumba_la_descarga(raiz_temporal):
    # Defecto que atrapa: abandonar una descarga de horas por un reinicio de un minuto del contenedor.
    staging = _staging(raiz_temporal)
    staging.mkdir(parents=True)
    # la primera consulta (¿ya estaba?) responde, las dos siguientes fallan y después vuelve
    qbit = QbitEnMemoria(ruta_previa=staging, cortes=[False, True, True],
                         guion=[(0.5, "downloading", 2), (1.0, "stalledUP", 0)])
    assert correr(raiz_temporal, qbit)["ok"] is True


def test_tres_cortes_seguidos_de_qbittorrent_se_rinde_sin_tocar_la_carpeta(raiz_temporal):
    # Defecto que atrapa: seguir llamando a un cliente caído sin fin, o borrar la carpeta de trabajo de un
    # torrent que sigue vivo (y que escribirá ahí cuando el contenedor vuelva).
    staging = _staging(raiz_temporal)
    staging.mkdir(parents=True)
    (staging / "parcial.mp3").write_bytes(b"x")
    qbit = QbitEnMemoria(ruta_previa=staging, cortes=[False, True, True, True], guion=[(0.5, "downloading", 2)])
    resultado = correr(raiz_temporal, qbit)
    assert resultado["motivo"] == "qbittorrent_caido" and resultado["preservado_en"] == str(staging)
    assert (staging / "parcial.mp3").exists() and qbit.quitados == []


def test_completo_sin_archivos_en_staging_no_es_exito(raiz_temporal):
    # Defecto que atrapa: R3-001 / R4-quitar-before-verify. Crear una carpeta vacía y dar la descarga por buena
    # cuando el torrent dice 100 % pero los archivos no están donde se esperan (mapeo de rutas mal puesto); y
    # quitar el torrent del cliente ANTES de comprobarlo, que deja la descarga completa huérfana, sin registro
    # en el cliente y sin decir dónde (`content_path`) quedó.
    qbit = QbitEnMemoria(contenido=None, content_path="/data/otro-lugar/Eleine")
    resultado = correr(raiz_temporal, qbit)
    assert resultado["ok"] is False and resultado["motivo"] == "sin_archivos"
    assert not (raiz_temporal / NOMBRE).exists()
    assert resultado["preservado_en"] == str(_staging(raiz_temporal))
    assert "/data/otro-lugar/Eleine" in resultado["detalle"]    # el único rastro de dónde cayeron los archivos
    assert qbit.llamadas.count("quitar") == 0 and qbit.quitados == []   # el torrent sigue en qBittorrent
    assert _staging(raiz_temporal).is_dir()                             # y no se borró nada


def test_error_al_mover_deja_lo_descargado_donde_esta(raiz_temporal, monkeypatch):
    # Defecto que atrapa: perder la descarga (o lanzar la excepción cruda) si el disco rechaza el movimiento.
    def mover_falla(origen, destino):
        raise PermissionError("denegado")

    monkeypatch.setattr(tr.shutil, "move", mover_falla)
    resultado = correr(raiz_temporal, QbitEnMemoria())
    assert resultado["motivo"] == "no_se_pudo_mover"
    assert resultado["preservado_en"] == str(_staging(raiz_temporal))
    assert (_staging(raiz_temporal) / "Eleine - The Water Taste Of Blood [320]" / "01 - Intro.mp3").exists()


@pytest.mark.parametrize("lanzamiento", [
    {"banda": "X", "album": "Y", "anio": 2025},                  # sin id
    {"id": "12/../x", "banda": "X", "album": "Y", "anio": 2025},  # id raro
    {"id": 5, "banda": None, "album": "", "anio": 2025},          # sin nombre posible
])
def test_lanzamiento_incompleto(raiz_temporal, lanzamiento):
    # Defecto que atrapa: un id sin validar que arma la carpeta de trabajo o la URL, o una carpeta sin nombre.
    qbit, sesion = QbitEnMemoria(), SesionFalsa()
    resultado = correr(raiz_temporal, qbit, sesion, lanzamiento=lanzamiento)
    assert resultado["ok"] is False and resultado["motivo"] == "lanzamiento_incompleto"
    assert qbit.llamadas == [] and sesion.llamadas == []


# --- correcciones de la revisión: estados de la espera -----------------------------------------------------------


def test_error_con_el_torrent_al_100_no_cuenta_como_terminado(raiz_temporal):
    # Defecto que atrapa: R3-001. Mirar «¿terminó?» antes que «¿hay error?»: un torrent al 100 % en `missingFiles`
    # se movería como si estuviera bien (o se declararía `sin_archivos` y se borraría la carpeta).
    qbit = QbitEnMemoria(guion=[(1.0, "missingFiles", 0)])
    resultado = correr(raiz_temporal, qbit)
    assert resultado["ok"] is False and resultado["motivo"] == "error_qbittorrent"
    assert resultado["preservado_en"] == str(_staging(raiz_temporal))
    assert not (raiz_temporal / NOMBRE).exists()
    assert (_staging(raiz_temporal) / "Eleine - The Water Taste Of Blood [320]" / "01 - Intro.mp3").exists()


@pytest.mark.parametrize("estado", ["error", "missingFiles"])
def test_error_se_confirma_con_tres_consultas_seguidas(raiz_temporal, estado):
    # Defecto que atrapa: R4-missingfiles-destroys-staging. Rendirse a la primera consulta con error, sin darle
    # tiempo a qBittorrent de recuperarse (el contenedor reiniciando, el disco aún sin montar).
    qbit = QbitEnMemoria(guion=[(0.4, estado, 0)], parcial=True)
    reloj = Reloj()
    resultado = correr(raiz_temporal, qbit, reloj=reloj)
    assert resultado["motivo"] == "error_qbittorrent"
    assert qbit.llamadas.count("info") == 1 + tr.CONSULTAS_CON_ERROR_MAX   # la de «¿ya estaba?» y tres de espera
    assert reloj.t == tr.INTERVALO_CONSULTA_S * (tr.CONSULTAS_CON_ERROR_MAX - 1)


def test_error_pasajero_no_corta_la_descarga(raiz_temporal):
    # Defecto que atrapa: R4-missingfiles-destroys-staging. Contar errores sin exigir que sean seguidos (o no
    # reiniciar la cuenta): dos fallos sueltos dentro de horas de descarga la abandonarían.
    guion = [(0.4, "error", 0), (0.4, "error", 0), (0.5, "downloading", 3), (0.5, "missingFiles", 0),
             (0.6, "error", 0), (0.7, "downloading", 3), (1.0, "stalledUP", 0)]
    assert correr(raiz_temporal, QbitEnMemoria(guion=guion))["ok"] is True


def test_error_no_dispara_sin_semillas_antes_de_confirmarse(raiz_temporal):
    # Defecto que atrapa: R4-missingfiles-destroys-staging. Que el reloj de «sin avance» corra durante las
    # consultas de confirmación y diagnostique `sin_semillas` (que borra la carpeta) en vez de `error_qbittorrent`.
    guion = [(0.5, "downloading", 3)] * 60 + [(0.5, "error", 0)]  # el aviso de 30 min cae en la 1.ª consulta con error
    qbit = QbitEnMemoria(guion=guion, parcial=True)
    resultado = correr(raiz_temporal, qbit, sin_avance_s=1800)
    assert resultado["motivo"] == "error_qbittorrent" and resultado["preservado_en"] == str(_staging(raiz_temporal))


def test_error_qbittorrent_con_quitar_caido_conserva_la_carpeta(raiz_temporal):
    # Defecto que atrapa: R4-missingfiles-destroys-staging. Si además no se puede quitar el torrent, borrar la
    # carpeta donde el torrent (todavía vivo) puede seguir escribiendo.
    qbit = QbitEnMemoria(guion=[(0.4, "error", 0)], parcial=True,
                         quitar_falla=tr.ErrorDescarga("qbittorrent_caido", "no responde"))
    resultado = correr(raiz_temporal, qbit)
    assert resultado["motivo"] == "error_qbittorrent" and resultado["preservado_en"] == str(_staging(raiz_temporal))
    assert any(_staging(raiz_temporal).rglob("*.part"))


@pytest.mark.parametrize("estado", ["stoppedDL", "pausedDL"])
def test_torrent_pausado_por_el_usuario_no_es_sin_semillas(raiz_temporal, estado):
    # Defecto que atrapa: R4-user-pause-misdiagnosed-as-no-seeds. Un torrent pausado no tiene pares (0 semillas) y
    # se leería como «sin semillas», con lo que se quitaría y se borraría la descarga que el usuario pausó a propósito.
    qbit = QbitEnMemoria(guion=[(0.3, estado, 0)], parcial=True)
    reloj = Reloj()
    resultado = correr(raiz_temporal, qbit, reloj=reloj, sin_avance_s=1800, espera_max_s=3 * 3600)
    assert resultado["motivo"] == "tiempo_agotado"
    assert reloj.t >= 3 * 3600


@pytest.mark.parametrize("estado", ["stoppedDL", "pausedDL"])
def test_torrent_pausado_y_reanudado_termina_bien(raiz_temporal, estado):
    # Defecto que atrapa: R4-user-pause-misdiagnosed-as-no-seeds. Rendirse a la media hora de una pausa que el
    # usuario levanta después.
    guion = [(0.3, estado, 0)] * 100 + [(0.6, "downloading", 4), (1.0, "stalledUP", 0)]
    assert correr(raiz_temporal, QbitEnMemoria(guion=guion), sin_avance_s=1800)["ok"] is True


@pytest.mark.parametrize("estado", ["queuedUP", "checkingUP", "moving", "stoppedUP", "pausedUP", "uploading",
                                    "stalledUP", "forcedUP"])
def test_al_100_cualquier_estado_de_subida_cuenta_como_terminado(raiz_temporal, estado):
    # Defecto que atrapa: R3-004. Excluir `queuedUP`, `checkingUP` y `moving` de «terminó» (y tratarlos como una
    # espera normal) deja un torrent completo esperando hasta `tiempo_agotado`, que antes borraba la descarga entera.
    qbit = QbitEnMemoria(guion=[(1.0, estado, 0)])
    resultado = correr(raiz_temporal, qbit)
    assert resultado["ok"] is True and (raiz_temporal / NOMBRE / "02 - Tema.mp3").exists()
    assert qbit.quitados == ["abc123"]


@pytest.mark.parametrize("opciones, motivo", [
    ({"sin_avance_s": 10 ** 6, "espera_max_s": 3600}, "tiempo_agotado"),
    ({"sin_avance_s": 1800, "espera_max_s": 6 * 3600}, "sin_semillas"),
], ids=["tiempo_agotado", "sin_semillas"])
def test_abandono_con_el_torrent_al_100_no_borra_lo_descargado(raiz_temporal, opciones, motivo):
    # Defecto que atrapa: R3-004. Dar por fallido y borrar la carpeta de trabajo de un torrent que ya llegó al
    # 100 % (aquí en un estado raro que no cuenta como terminado): la descarga completa se perdería.
    qbit = QbitEnMemoria(guion=[(1.0, "forcedDL", 0)])
    resultado = correr(raiz_temporal, qbit, **opciones)
    assert resultado["motivo"] == motivo
    assert resultado["preservado_en"] == str(_staging(raiz_temporal))
    assert (_staging(raiz_temporal) / "Eleine - The Water Taste Of Blood [320]" / "02 - Tema.mp3").exists()


def test_abandono_sin_haber_visto_el_torrent_devuelve_el_fallo(raiz_temporal):
    # Defecto que atrapa: R3-005. Con `espera_max_s` menor que la espera de aparición, el torrent nunca llega a
    # verse (sin hash); indexar `info["hash"]` sobre None escapaba como TypeError en vez de un resultado.
    qbit = QbitEnMemoria(guion=[None])
    resultado = correr(raiz_temporal, qbit, espera_max_s=60)
    assert resultado["ok"] is False and resultado["motivo"] == "tiempo_agotado"
    assert qbit.quitados == []                          # no hay hash que quitar
    assert resultado["preservado_en"] == str(_staging(raiz_temporal))   # puede aparecer y escribir ahí


# --- correcciones de la revisión: lo que se conserva cuando `quitar` falla ---------------------------------------


def test_una_carpeta_con_algo_mas_al_lado_no_se_desarma(raiz_temporal):
    # Defecto que atrapa: bajar a la primera subcarpeta aunque tenga otras cosas al lado y dejar esas cosas
    # en la carpeta de trabajo, que después se borra.
    http, _ = sitio_falso()
    sesion = tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=lambda s: None)
    contenido = {"Eleine (Sweden)/2025 - Disco/01 - Intro.mp3": b"a", "Eleine (Sweden)/info.nfo": b"n"}
    resultado = correr(raiz_temporal, QbitEnMemoria(contenido=contenido), sesion)
    destino = raiz_temporal / NOMBRE
    assert resultado["ok"], resultado
    assert sorted(p.name for p in destino.iterdir()) == ["2025 - Disco", "info.nfo"]


def test_abandono_conserva_la_carpeta_si_no_se_pudo_quitar_el_torrent(raiz_temporal):
    # Defecto que atrapa: R3-003. Si qBittorrent no deja quitar el torrent, sigue vivo y puede estar escribiendo en
    # la carpeta de trabajo; borrarla destruiría la descarga en curso.
    qbit = QbitEnMemoria(guion=[(0.0, "stalledDL", 0)], parcial=True,
                         quitar_falla=tr.ErrorDescarga("qbittorrent_caido", "no responde"))
    resultado = correr(raiz_temporal, qbit, sin_avance_s=1800, espera_max_s=6 * 3600)
    assert resultado["motivo"] == "sin_semillas"
    assert resultado["preservado_en"] == str(_staging(raiz_temporal))
    assert any(_staging(raiz_temporal).rglob("*.part"))
    assert qbit.llamadas.count("quitar") == 1


def test_exito_con_quitar_caido_devuelve_preservado_en_y_no_mueve(raiz_temporal):
    # Defecto que atrapa: R3-003. Mover o borrar lo descargado cuando el torrent no se pudo quitar (sigue
    # sembrando/escribiendo ahí), o no decir dónde quedó.
    qbit = QbitEnMemoria(quitar_falla=tr.ErrorDescarga("qbittorrent_caido", "no responde"))
    resultado = correr(raiz_temporal, qbit)
    assert resultado["ok"] is False and resultado["motivo"] == "qbittorrent_caido"
    assert resultado["preservado_en"] == str(_staging(raiz_temporal))
    assert (_staging(raiz_temporal) / "Eleine - The Water Taste Of Blood [320]" / "02 - Tema.mp3").exists()
    assert not (raiz_temporal / NOMBRE).exists()


def test_carpeta_de_trabajo_previa_sobrevive_a_un_fallo_del_login(raiz_temporal):
    # Defecto que atrapa: R3-003. Borrar una carpeta de trabajo que ya existía (una descarga anterior) porque
    # esta vez el login falló: solo se borra la que este intento creó.
    staging = _staging(raiz_temporal)
    staging.mkdir(parents=True)
    (staging / "previo.mp3").write_bytes(b"x")
    sesion = SesionFalsa(iniciar_falla=tr.ErrorDescarga("login_fallido", "no aceptó la clave"))
    resultado = correr(raiz_temporal, QbitEnMemoria(), sesion)
    assert resultado["motivo"] == "login_fallido"
    assert (staging / "previo.mp3").read_bytes() == b"x"


# --- correcciones de la revisión: fallos de preparación dentro del contrato -------------------------------------


def test_raiz_fuera_del_disco_compartido_es_configuracion_invalida_sin_login(raiz_temporal, tmp_path):
    # Defecto que atrapa: R4-uncaught-exceptions / R3-002. El ValueError de `ruta_contenedor` escapaba crudo de
    # `descargar` (rompe el contrato de siempre devolver un dict) y solo después de gastar un login en la cuenta.
    qbit, sesion = QbitEnMemoria(), SesionFalsa()
    resultado = correr(tmp_path / "fuera-del-disco", qbit, sesion)
    assert resultado["ok"] is False and resultado["motivo"] == "configuracion_invalida"
    assert resultado["id"] == 370492 and resultado["detalle"]
    assert sesion.llamadas == [] and qbit.agregados == []
    assert not (tmp_path / "fuera-del-disco").exists()


def test_value_error_al_agregar_es_configuracion_invalida_y_limpia(raiz_temporal):
    # Defecto que atrapa: R3-002. Un ValueError del cliente al agregar que escapa de `descargar` y deja la carpeta
    # de trabajo recién creada.
    class QbitQueRechazaLaRuta(QbitEnMemoria):
        def agregar(self, torrent_bytes, ruta_host, etiqueta):
            raise ValueError("la ruta no es absoluta")

    resultado = correr(raiz_temporal, QbitQueRechazaLaRuta())
    assert resultado["motivo"] == "configuracion_invalida"
    assert not _staging(raiz_temporal).exists()


def test_no_poder_crear_la_carpeta_de_trabajo_es_no_se_pudo_preparar(raiz_temporal):
    # Defecto que atrapa: R3-002. Un OSError de `mkdir` (permisos, disco lleno) que escapa crudo de `descargar`.
    (raiz_temporal / ".descargando").write_text("soy un archivo, no una carpeta")
    qbit = QbitEnMemoria()
    resultado = correr(raiz_temporal, qbit)
    assert resultado["ok"] is False and resultado["motivo"] == "no_se_pudo_preparar"
    assert qbit.agregados == []


@pytest.mark.parametrize("excepcion", [requests.exceptions.TooManyRedirects("bucle"),
                                       requests.exceptions.ContentDecodingError("cuerpo roto"),
                                       requests.exceptions.InvalidURL("mala")])
@pytest.mark.parametrize("donde", ["iniciar_falla", "bajar_falla"])
def test_error_de_requests_no_previsto_es_sin_conexion(raiz_temporal, excepcion, donde):
    # Defecto que atrapa: R4-uncaught-exceptions / R3-002. Solo ConnectionError, Timeout y ChunkedEncodingError
    # estaban mapeados; cualquier otro error de `requests` (p. ej. TooManyRedirects del login) escapaba crudo.
    sesion = SesionFalsa(**{donde: excepcion})
    qbit = QbitEnMemoria()
    resultado = correr(raiz_temporal, qbit, sesion)
    assert resultado["ok"] is False and resultado["motivo"] == "sin_conexion"
    assert qbit.agregados == [] and not _staging(raiz_temporal).exists()


def test_error_de_requests_no_previsto_en_metal_tracker_sale_como_sin_conexion():
    # Defecto que atrapa: R4-uncaught-exceptions. La sesión real dejaba salir `TooManyRedirects` del login.
    http, _ = http_falso(lambda request: requests.exceptions.TooManyRedirects("bucle"))
    sesion = tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=lambda s: None)
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.iniciar()
    assert exc.value.motivo == "sin_conexion"


def test_error_de_requests_no_previsto_en_qbittorrent_es_qbittorrent_caido():
    # Defecto que atrapa: R4-uncaught-exceptions. Un error de `requests` fuera de la lista de red (cuerpo mal
    # codificado) escapaba de `descargar` en medio de la espera, sin resultado y con el torrent vivo.
    qbit, _ = qbit_falso(lambda request: requests.exceptions.ContentDecodingError("cuerpo roto"))
    with pytest.raises(tr.ErrorDescarga) as exc:
        qbit.info("mt-1")
    assert exc.value.motivo == "qbittorrent_caido"


# --- correcciones de la revisión: nombre de la carpeta -----------------------------------------------------------


@pytest.mark.parametrize("anio, esperado", [
    (2025, "Banda - Album (2025)"),
    ("2025", "Banda - Album (2025)"),
    ("../../etc", "Banda - Album"),          # barras y saltos de directorio
    ("2025/../..", "Banda - Album"),
    ("20x5", "Banda - Album"),
    ("202", "Banda - Album"),
    ("20256", "Banda - Album"),
    ("2025\n", "Banda - Album (2025)"),      # el espacio sobrante no es parte del año
    ("٢٠٢٥", "Banda - Album"),                # dígitos que no son ASCII
    (2025.0, "Banda - Album"),
    (True, "Banda - Album"),
    (0, "Banda - Album"),
    (-5, "Banda - Album"),
    (12345, "Banda - Album"),                # no es un año de cuatro cifras
    (10 ** 300, "Banda - Album"),            # no debe estirar el nombre ni romper el tope de bytes
    (None, "Banda - Album"),
    ("", "Banda - Album"),
])
def test_nombre_carpeta_solo_usa_un_anio_valido(anio, esperado):
    # Defecto que atrapa: R1-unsanitized-year-in-folder-name / R3-006. El año se interpolaba sin revisar: una
    # cadena con `/` y `..` sacaba el destino de la raíz configurada, y la mudanza final crearía esa ruta.
    assert tr.nombre_carpeta({"banda": "Banda", "album": "Album", "anio": anio}) == esperado


def test_nombre_carpeta_con_anio_malicioso_no_sale_de_la_raiz(raiz_temporal):
    # Defecto que atrapa: R1-unsanitized-year-in-folder-name. Que el destino calculado por `descargar` quede fuera
    # de `raiz` aunque el año traiga `../`.
    lanzamiento = {"id": 5, "banda": "X", "album": "Y", "anio": "../../fuera"}
    resultado = correr(raiz_temporal, QbitEnMemoria(), lanzamiento=lanzamiento)
    assert resultado["ok"] is True
    assert Path(resultado["carpeta"]).parent == raiz_temporal and Path(resultado["carpeta"]).name == "X - Y"


@pytest.mark.parametrize("banda, album", [("A" * 150, "B" * 150), ("é" * 150, "ñ" * 150), ("日本語" * 40, "音楽" * 40)],
                         ids=["ascii", "dos_bytes", "tres_bytes"])
def test_nombre_carpeta_largo_se_corta_a_200_bytes_sin_partir_un_caracter(banda, album):
    # Defecto que atrapa: R3-006. Un nombre de más de 255 bytes no se puede crear en el disco y el fallo aparecía
    # recién tras bajarlo todo (`no_se_pudo_mover`); cortar por bytes a mitad de un carácter UTF-8 dejaría un
    # nombre inválido.
    nombre = tr.nombre_carpeta({"banda": banda, "album": album, "anio": 2025})
    crudo = nombre.encode("utf-8")
    assert len(crudo) <= 200 and crudo.decode("utf-8") == nombre
    assert "�" not in nombre and nombre.startswith(banda[0]) and nombre.endswith(" (2025)")


def test_nombre_carpeta_corto_no_se_toca():
    # Defecto que atrapa: R3-006. Que el tope de largo recorte también los nombres normales.
    nombre = tr.nombre_carpeta({"banda": "A" * 90, "album": "B" * 90, "anio": 2025})
    assert nombre == f"{'A' * 90} - {'B' * 90} (2025)"


# --- correcciones de la revisión: qBittorrent responde 200 pero rechaza el alta ----------------------------------


@pytest.mark.parametrize("estado, cuerpo", [
    (200, "Fails."),
    (200, "fails."),
    (200, '{"success_count":0,"failure_count":1,"pending_count":0}'),
    (202, "Fails."),
])
def test_agregar_con_200_pero_cuerpo_de_fallo_es_rechazo(raiz_temporal, estado, cuerpo):
    # Defecto que atrapa: R3-007. Mirar solo el código HTTP: qBittorrent contesta 200 con «Fails.» (o
    # `failure_count` mayor que 0) cuando no agregó el torrent, y el fallo recién salía dos minutos después
    # como `torrent_perdido`.
    qbit, _ = qbit_falso(lambda request: (estado, cuerpo))
    with pytest.raises(tr.ErrorDescarga) as exc:
        qbit.agregar(TORRENT, raiz_temporal / "x", "mt-1")
    assert exc.value.motivo == "qbittorrent_rechazo"


@pytest.mark.parametrize("cuerpo", ["Ok.", "", '{"success_count":1,"failure_count":0,"pending_count":0}',
                                    '{"success_count":0,"failure_count":0,"pending_count":1}'])
def test_agregar_con_cuerpo_de_exito_no_es_rechazo(raiz_temporal, cuerpo):
    # Defecto que atrapa: R3-007. Una lectura del cuerpo tan estricta que rechaza el «Ok.» de las versiones 4.x o
    # el JSON de éxito de las 5.x.
    qbit, _ = qbit_falso(lambda request: (200, cuerpo))
    qbit.agregar(TORRENT, raiz_temporal / "x", "mt-1")


def test_descargar_devuelve_qbittorrent_rechazo_si_el_alta_falla_con_200(raiz_temporal):
    # Defecto que atrapa: R3-007, de punta a punta: el fallo del alta debe salir ya, sin pasar por la espera.
    qbit, adaptador = qbit_falso(lambda request: (200, "Fails.") if request.url.endswith("/torrents/add")
                                 else (200, "[]"))
    resultado = correr(raiz_temporal, qbit)
    assert resultado["ok"] is False and resultado["motivo"] == "qbittorrent_rechazo"
    assert not _staging(raiz_temporal).exists()


# --- correcciones de la revisión: el login no sigue redirecciones a ciegas --------------------------------------


def _sesion_con_login(respuesta_post, extra=None):
    """Sitio con la página de login real; el POST del login contesta `respuesta_post`."""

    def responder(request):
        if request.url == f"{HOST}/user/login.html" and request.method == "GET":
            return 200, PAGINA_LOGIN
        if request.url == f"{HOST}/user/login.html" and request.method == "POST":
            return respuesta_post
        if request.url == f"{HOST}/":
            return 200, PAGINA_INICIO
        return extra(request) if extra else (404, "no existe")

    http, adaptador = http_falso(responder)
    return tr.SesionMetalTracker(USUARIO, CLAVE, sesion=http, dormir=lambda s: None), adaptador


@pytest.mark.parametrize("estado", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("destino", ["https://evil.example/robar", "http://en.metal-tracker.com/",
                                     "https://en.metal-tracker.com.evil.example/", "//evil.example/robar"])
def test_login_no_sigue_una_redireccion_fuera_de_metal_tracker(estado, destino):
    # Defecto que atrapa: R1-login-post-follows-redirects. `requests` sigue las redirecciones por defecto y, con un
    # 307 o 308, reenvía el cuerpo del POST (la clave del usuario) al host que diga `Location`.
    sesion, adaptador = _sesion_con_login((estado, "", {"Location": destino}))
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.iniciar()
    assert exc.value.motivo == "login_fallido"
    assert [(p.method, p.url) for p in adaptador.peticiones] == [
        ("GET", f"{HOST}/user/login.html"), ("POST", f"{HOST}/user/login.html")]


@pytest.mark.parametrize("estado", [301, 302, 303, 307, 308])
def test_login_sigue_la_redireccion_del_sitio_solo_con_get_sin_cuerpo(estado):
    # Defecto que atrapa: R1-login-post-follows-redirects. Seguir la redirección del propio sitio re-enviando el
    # POST (307/308 conservan método y cuerpo) en vez de un GET sin la clave.
    sesion, adaptador = _sesion_con_login((estado, "", {"Location": "/"}))
    sesion.iniciar()
    ultima = adaptador.peticiones[-1]
    assert (ultima.method, ultima.url) == ("GET", f"{HOST}/")
    assert not ultima.body
    assert [p.method for p in adaptador.peticiones].count("POST") == 1
    assert CLAVE not in str(ultima.url) + str(ultima.headers)


def test_login_con_redirecciones_sin_fin_se_corta():
    # Defecto que atrapa: R1-login-post-follows-redirects. Un bucle de redirecciones del propio sitio que consume
    # peticiones (y cortesía) sin límite, ahora que el seguimiento lo hace el código y no `requests`.
    sesion, adaptador = _sesion_con_login((302, "", {"Location": "/vuelta"}),
                                          extra=lambda request: (302, "", {"Location": "/vuelta"}))
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.iniciar()
    assert exc.value.motivo == "login_fallido"
    assert len(adaptador.peticiones) <= 2 + tr.REDIRECCIONES_MAX + 1


def test_login_mal_tras_la_redireccion_sigue_siendo_login_fallido():
    # Defecto que atrapa: R1-login-post-follows-redirects. Dar por buena una redirección que termina otra vez en el
    # formulario de login (clave mala) por no mirar la página a la que se llegó.
    sesion, _ = _sesion_con_login((302, "", {"Location": "/user/login.html"}))
    with pytest.raises(tr.ErrorDescarga) as exc:
        sesion.iniciar()
    assert exc.value.motivo == "login_fallido"
