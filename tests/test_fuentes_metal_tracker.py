"""Tests de la fuente metal-tracker: qué lanzamiento se le ofrece al usuario y cómo se baja su portada.

El sitio se simula (listados y fichas en memoria, hechos con las páginas reales de `tests/fixtures/metal_tracker/`):
ninguna prueba toca la red. Cada prueba dice en un comentario el defecto de producción que atrapa.
"""
import json
import re
from datetime import date
from pathlib import Path

import pytest

import config
import pipeline_agente
import registro_publicados
from fuentes import metal_tracker as fm
from senales import metal_tracker as mt

FIXTURES = Path(__file__).parent / "fixtures" / "metal_tracker"
HOY = date(2026, 12, 4)
AGREGADO_PLANTILLA = "03/12/2026 17:33:57"
GENEROS = ("Death Metal", "Thrash Metal", "Black Metal", "Porngrind", "Grindcore")
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64


def _leer(nombre):
    return (FIXTURES / nombre).read_text(encoding="utf-8")


PLANTILLA_FICHA = _leer("lanzamiento_370492.html")


def lanz(id_, banda="Banda Uno", album="Album Uno", anio=2026, formato="320 mp3", estilo="Death Metal",
         extras=(), pais="USA", descargas=77):
    return {"id": id_, "banda": banda, "album": album, "anio": anio, "formato": formato, "estilo": estilo,
            "extras": list(extras), "pais": pais, "descargas": descargas}


def _fila_listado(datos, completa):
    """Una fila con la estructura del listado real. Sin `completa` no trae año, formato ni estilo (como las
    discografías del sitio), así que solo la ficha puede descartarla."""
    titulo = f"{datos['banda']} - {datos['album']}"
    campos = ""
    if completa:
        estilo = datos["estilo"] + (f" ({', '.join(datos['extras'])})" if datos["extras"] else "")
        campos = (f"Year: {datos['anio']}<br/>Size: 100 MB<br/>Format: {datos['formato']}<br/>"
                  f"Country: {datos['pais']}<br/>Style: {estilo}")
    id_ = datos["id"]
    return (f'<div class="smallalbum" id="torrent{id_}"><div class="thumb"><a title="{titulo}" '
            f'href="/torrents/{id_}.html"><img class="updates" src="/cache_images/index/{id_}0.jpg" alt="x" /></a>'
            f'</div><a title="{titulo}" href="/torrents/{id_}.html"><h3 title=\'{titulo}\'>{titulo}</h3></a>'
            f"Seeded: x<br/>Type: Music<br/>{campos}</div>")


def pagina_listado(lanzamientos, completa=True):
    filas = "".join(_fila_listado(d, completa) for d in lanzamientos)
    return f"<html><body><table class='tablebrowse' id='torrenttable'><tr><td>{filas}</td></tr></table></body></html>"


def pagina_ficha(datos):
    """La ficha real 370492 con los datos de `datos` en su lugar."""
    html = PLANTILLA_FICHA.replace("370492", str(datos["id"]))
    html = html.replace("Eleine - The Water Taste Of Blood", f"{datos['banda']} - {datos['album']}")
    anio = f'<td class="header">Year:</td><td>{datos["anio"]}</td>' if datos["anio"] else ""
    estilos = f'<a href="/metal/style/{datos["estilo"]}.html">{datos["estilo"]}</a></td></tr>'
    if datos["extras"]:
        enlaces = "".join(f'<a href="/metal/style/{e}.html">{e}</a>' for e in datos["extras"])
        estilos += f'<tr><td class="header">Additional:</td><td>{enlaces}</td></tr>'
    cambios = [
        ('<td class="header">Year:</td><td>2026</td>', anio),
        ('<a href="/metal/style/Sympho Metal.html">Sympho Metal</a></td></tr>', estilos),
        ("<td>320 mp3</td>", f"<td>{datos['formato']}</td>"),
        ("Sweden <img", f"{datos['pais']} <img"),
        (">159</a> (Taken", f">{datos['descargas']}</a> (Taken"),
    ]
    for viejo, nuevo in cambios:
        assert viejo in html, f"el fixture cambió: ya no trae {viejo!r}"
        html = html.replace(viejo, nuevo)
    return html


class Sitio:
    """metal-tracker en memoria: páginas de listado (cada una una lista de `lanz`) y una ficha por id."""

    def __init__(self, paginas, completa=True, fichas_extra=None):
        self.paginas = paginas
        self.completa = completa
        self.fichas = {d["id"]: pagina_ficha(d) for pagina in paginas for d in pagina}
        self.fichas.update(fichas_extra or {})
        self.pedidos = []  # (url, datos)

    def pedir(self, url, datos=None):
        self.pedidos.append((url, datos))
        if url.endswith("/torrents/search.html"):
            numero = int((datos or {}).get("SearchTorrentsForm[page]", "0"))
            pagina = self.paginas[numero] if numero < len(self.paginas) else []
            return 200, pagina_listado(pagina, self.completa)
        encontrado = re.search(r"/torrents/(\d+)\.html$", url)
        if encontrado and int(encontrado.group(1)) in self.fichas:
            return 200, self.fichas[int(encontrado.group(1))]
        return 404, ""

    def cliente(self, max_peticiones=100):
        return mt.Cliente(self.pedir, lambda segundos: None, max_peticiones)

    @property
    def fichas_pedidas(self):
        return [int(re.search(r"/(\d+)\.html$", u).group(1)) for u, _ in self.pedidos if "search" not in u]

    @property
    def listados_pedidos(self):
        return [d for u, d in self.pedidos if u.endswith("/torrents/search.html")]


class Entorno:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.registro = tmp_path / "ya_publicados.tsv"
        self.lista_negra = tmp_path / "lista_negra_bandas.txt"
        self.ofrecidos = tmp_path / "ofrecidos.json"
        self.colas = (tmp_path / "Audio", tmp_path / "Album", tmp_path / "EP")
        self.metal_tracker = tmp_path / "metal-tracker"

    def buscar(self, sitio, **kw):
        return fm.siguiente_candidato(cliente=sitio.cliente(), hoy=HOY, **kw)


@pytest.fixture
def entorno(tmp_path, monkeypatch):
    """Todas las rutas que lee el módulo, en un directorio temporal: ni el registro, ni la lista negra, ni las
    colas, ni los ids ofrecidos de verdad se tocan."""
    env = Entorno(tmp_path)
    generos = tmp_path / "generos_activos.txt"
    generos.write_text("ID\tArticulos\tNombre\n" + "".join(f"{i}\t13\t{g}\n" for i, g in enumerate(GENEROS)),
                       encoding="utf-8")
    monkeypatch.setattr(fm, "RUTA_GENEROS", generos)
    monkeypatch.setattr(config, "METAL_TRACKER_OFRECIDOS", env.ofrecidos)
    monkeypatch.setattr(config, "DIRS_ORIGEN_RENDER", env.colas)
    monkeypatch.setattr(config, "DIR_METAL_TRACKER", env.metal_tracker)
    monkeypatch.setattr(pipeline_agente, "REGISTRO_PUBLICADOS", env.registro)
    monkeypatch.setattr(pipeline_agente, "LISTA_NEGRA_BANDAS", env.lista_negra)
    return env


# --- lectura de las páginas reales --------------------------------------------------------------------

def test_parsear_filas_del_listado_real():
    # Defecto: leer mal una fila del listado real (año o formato corridos, el apóstrofe del título que rompe
    # el <h3>, una discografía sin año tomada como de este año) y descartar o aceptar lo que no era.
    filas = {f["id"]: f for f in fm.parsear_filas_listado(_leer("listado_nuevos_1.html"))}
    assert list(filas) == [370501, 370492, 370491, 370490, 370484, 370483, 370482]
    assert filas[370501] == {"id": 370501, "titulo": "The Nightspirit - When Feathers Turn to Ashes", "anio": 2026,
                             "formato": "320 mp3", "estilo": "Sympho Death Metal (Black Metal)"}
    assert filas[370491]["titulo"] == "Sacred Oath - Don't Be Afraid"
    assert filas[370491]["formato"] == "320 (VBR spectre)"
    assert filas[370490]["anio"] is None and filas[370490]["formato"] == "320 mp3"
    assert filas[370484]["formato"] == "FLAC"


def test_parsear_filas_de_una_pagina_que_no_es_listado_falla():
    # Defecto: una página de "inicia sesión" tomada por un listado vacío: el servicio creería que no hay
    # nada nuevo en vez de avisar que el sitio cambió.
    with pytest.raises(mt.ErrorPagina):
        fm.parsear_filas_listado("<html><body>Please log in</body></html>")


def test_parsear_portada_de_la_ficha_real():
    # Defecto: la portada sin URL absoluta, o la imagen equivocada de la página (una del bloque de "similares").
    assert fm.parsear_portada(_leer("lanzamiento_370492.html")) == \
        "https://en.metal-tracker.com/torrents/images/3704920.jpg"
    assert fm.parsear_portada("<html><body><h1>sin portada</h1></body></html>") is None


def test_generos_activos_sin_el_encabezado(tmp_path):
    # Defecto: el encabezado "Nombre" del archivo tomado como un género (todo estilo con "nombre" pasaría) o
    # una columna corrida (el ID o los artículos en vez del nombre). El formato es el de generos_activos.txt.
    ruta = tmp_path / "generos_activos.txt"
    ruta.write_text("ID\tArticulos\tNombre\r\n2\t13\tAtmospheric Death Metal\r\n7\t13\tBeatdown Hardcore\n\n",
                    encoding="utf-8")
    assert fm.leer_generos(ruta) == ["Atmospheric Death Metal", "Beatdown Hardcore"]


# --- filtros de la selección -------------------------------------------------------------------------

@pytest.mark.parametrize("completa", [True, False], ids=["filtro en el listado", "filtro en la ficha"])
def test_un_lanzamiento_viejo_se_salta_y_el_de_hace_un_ano_pasa(entorno, completa):
    # Defecto: ofrecer un álbum viejo (se pierde tiempo), o contar mal el límite: con hoy en 2026 el 2025 es
    # reciente y el 2024 no. Un lanzamiento sin año tampoco es reciente.
    viejo, sin_anio, anterior = lanz(1, anio=2024), lanz(2, anio=None), lanz(3, album="Album Tres", anio=2025)
    sitio = Sitio([[viejo, sin_anio, anterior]], completa=completa)
    assert entorno.buscar(sitio)["id"] == 3


@pytest.mark.parametrize("completa", [True, False], ids=["filtro en el listado", "filtro en la ficha"])
@pytest.mark.parametrize("malo", [
    lanz(1, estilo="Porngrind"),
    lanz(1, estilo="Goregrind", extras=["Porngrind"]),
    lanz(1, estilo="Death Metal", extras=["Pornogrind"]),
    lanz(1, estilo="Rock"),
    lanz(1, estilo="Alternative Metal", extras=["Hard Rock"]),
], ids=["porngrind", "porngrind adicional", "pornogrind adicional", "estilo fuera de la lista", "estilos fuera"])
def test_estilo_porn_o_fuera_de_los_generos_activos_se_salta(entorno, completa, malo):
    # Defecto: ofrecer un álbum de porngrind (el 2026-12-02 el canal recibió un strike por uno) aunque
    # "Porngrind" figure entre los géneros activos, u ofrecer un estilo que la cola no maneja.
    bueno = lanz(2, album="Album Dos", estilo="Black Metal")
    assert entorno.buscar(Sitio([[malo, bueno]], completa=completa))["id"] == 2


def test_el_estilo_adicional_cuenta_y_el_nombre_del_genero_puede_ir_dentro(entorno):
    # Defecto: mirar solo el estilo principal, o exigir igualdad exacta: "Sympho Death Metal (Black Metal)"
    # del listado real es un lanzamiento válido para "Death Metal" y "Black Metal".
    solo_extra = lanz(1, estilo="Heavy Metal", extras=["Thrash Metal"])
    assert entorno.buscar(Sitio([[solo_extra]]))["id"] == 1
    contenido = lanz(2, estilo="Sympho Death Metal")
    assert entorno.buscar(Sitio([[contenido]]))["id"] == 2


@pytest.mark.parametrize("completa", [True, False], ids=["filtro en el listado", "filtro en la ficha"])
@pytest.mark.parametrize("formato", [
    "320 (YouTube rip)", "320 (VBR spectre)", "mkv", "mp4", "Разный (указан в описании) / Other", "V0", "",
    "320 mp3 (YouTube rip)", "FLAC (upconvert)",
])
def test_formato_que_no_es_320_ni_flac_se_salta(entorno, completa, formato):
    # Defecto: bajar un "YouTube rip", un espectro VBR falso o un video (mkv, mp4): audio que no sirve para
    # el canal.
    malo, bueno = lanz(1, formato=formato), lanz(2, album="Album Dos", formato="FLAC")
    assert entorno.buscar(Sitio([[malo, bueno]], completa=completa))["id"] == 2


def test_320_mp3_y_flac_pasan_sin_importar_mayusculas(entorno):
    # Defecto: comparar el formato con mayúsculas exactas y descartar los FLAC o los "320 MP3" válidos.
    assert entorno.buscar(Sitio([[lanz(1, formato="320 MP3")]]))["id"] == 1
    assert entorno.buscar(Sitio([[lanz(2, formato="flac")]]))["id"] == 2


def test_un_album_ya_publicado_se_salta(entorno):
    # Defecto: ofrecer y volver a renderizar un álbum que ya está en el canal. El registro lo conoce por
    # el nombre del título del canal ("BANDA - ÁLBUM (año) • [género]"), no por el de metal-tracker.
    registro_publicados.anotar(
        entorno.registro, [("BANDA PUBLICADA - ÁLBUM PUBLICADO (2026) • [Death Metal]", "canal", "abc")])
    publicado = lanz(1, banda="Banda Publicada", album="Album Publicado")
    assert entorno.buscar(Sitio([[publicado, lanz(2, album="Album Dos")]]))["id"] == 2


def test_una_banda_de_la_lista_negra_se_salta_aunque_traiga_etiqueta_de_pais(entorno):
    # Defecto: ofrecer a una banda que pidió bajar sus videos o dio strike. metal-tracker a veces escribe
    # la banda con su país ("Suppuration(UKR)"): con la etiqueta la clave no coincidiría.
    entorno.lista_negra.write_text("# bandas\nSuppuration\n", encoding="utf-8")
    negra = lanz(1, banda="Suppuration(UKR)", album="Otro Album")
    assert entorno.buscar(Sitio([[negra, lanz(2, album="Album Dos")]]))["id"] == 2


@pytest.mark.parametrize("donde", ["Audio", "Album", "EP", "metal-tracker"])
def test_un_album_ya_en_una_carpeta_de_la_cola_se_salta(entorno, donde):
    # Defecto: ofrecer un álbum que ya está esperando para renderizar (o ya bajado de metal-tracker) y
    # gastar un turno. La carpeta lleva el año y la forma "Banda - Álbum (año)".
    carpeta = {"Audio": entorno.colas[0], "Album": entorno.colas[1], "EP": entorno.colas[2],
               "metal-tracker": entorno.metal_tracker}[donde]
    (carpeta / "Banda Cola - Album Cola (2026)").mkdir(parents=True)
    en_cola = lanz(1, banda="Banda Cola", album="Album Cola")
    assert entorno.buscar(Sitio([[en_cola, lanz(2, album="Album Dos")]]))["id"] == 2


def test_con_las_carpetas_de_la_cola_sin_crear_no_falla(entorno):
    # Defecto: reventar en el primer arranque, cuando alguna carpeta de la cola todavía no existe.
    assert not entorno.metal_tracker.exists()
    assert entorno.buscar(Sitio([[lanz(1)]]))["id"] == 1


@pytest.mark.parametrize("estado", ["ofrecido", "saltado", "descargado"])
def test_un_id_ya_ofrecido_saltado_o_descargado_no_se_vuelve_a_ofrecer(entorno, estado):
    # Defecto: preguntarle al usuario dos veces por el mismo álbum (o por uno que ya se bajó).
    entorno.ofrecidos.write_text(json.dumps({"1": {"estado": estado, "fecha": "2026-12-04T10:00:00-06:00"}}),
                                 encoding="utf-8")
    sitio = Sitio([[lanz(1), lanz(2, album="Album Dos")]])
    assert entorno.buscar(sitio)["id"] == 2
    assert 1 not in sitio.fichas_pedidas  # ni se gasta una petición en la ficha de un id ya anotado


def test_un_registro_de_ofrecidos_corrupto_no_tumba_la_busqueda(entorno, capsys):
    # Defecto: un JSON roto en data/agente/ frena para siempre el tercer turno del servicio. Se trata como
    # vacío y se avisa en español, para que alguien lo note.
    entorno.ofrecidos.write_text("{esto no es json", encoding="utf-8")
    assert entorno.buscar(Sitio([[lanz(1)]]))["id"] == 1
    salida = capsys.readouterr().out
    assert "ofrecidos.json" in salida and "vacío" in salida


@pytest.mark.parametrize("contenido", ["[1, 2]", '"texto"', ""], ids=["lista", "texto", "vacío"])
def test_un_registro_de_ofrecidos_con_otra_forma_tambien_se_trata_como_vacio(entorno, contenido):
    # Defecto: el registro con una forma que no es un objeto (editado a mano) rompe con AttributeError.
    entorno.ofrecidos.write_text(contenido, encoding="utf-8")
    assert entorno.buscar(Sitio([[lanz(1)]]))["id"] == 1


def test_sin_archivo_de_generos_no_ofrece_nada_y_avisa(entorno, capsys):
    # Defecto: sin lista de géneros todo "coincide" (o la búsqueda revienta): se ofrecería cualquier estilo.
    entorno.tmp.joinpath("generos_activos.txt").unlink()
    assert entorno.buscar(Sitio([[lanz(1)]])) is None
    assert "generos" in capsys.readouterr().out


# --- el recorrido ------------------------------------------------------------------------------------

def test_devuelve_el_primero_que_pasa_con_todos_los_campos(entorno):
    # Defecto: devolver un dict al que le falta un campo que el servicio necesita (portada_url, url,
    # descargas...), tomar el último en vez del primero, o seguir pidiendo fichas después de encontrarlo.
    sitio = Sitio([[lanz(1, anio=2020), lanz(2, album="Album Dos", extras=["Black Metal"], pais="Mexico",
                                              descargas=161), lanz(3, album="Album Tres")]])
    assert entorno.buscar(sitio) == {
        "id": 2, "banda": "Banda Uno", "album": "Album Dos", "anio": 2026, "estilo": "Death Metal",
        "estilos_extra": ["Black Metal"], "pais": "Mexico", "formato": "320 mp3", "tamano": "136.31 MB",
        "descargas": 161,
        # La hora del sitio es Moscú (UTC+3): la ficha la trae con su desplazamiento.
        "agregado": "2026-12-03T17:33:57+03:00",
        "url": "https://en.metal-tracker.com/torrents/2.html",
        "portada_url": "https://en.metal-tracker.com/torrents/images/20.jpg",
    }
    assert sitio.fichas_pedidas == [2]


def test_la_segunda_pagina_se_pide_con_post_y_el_numero_de_pagina(entorno):
    # Defecto: pedir la página 2 con un GET (el sitio contesta la 1 sin avisar) y dar vueltas sobre los
    # mismos 12 lanzamientos, o no ordenar por fecha y perder "el más nuevo primero".
    sitio = Sitio([[lanz(1, anio=2020)], [lanz(2, album="Album Dos")]])
    assert entorno.buscar(sitio)["id"] == 2
    assert [d["SearchTorrentsForm[page]"] for d in sitio.listados_pedidos] == ["0", "1"]
    assert all(d["SearchTorrentsForm[sort]"] == "date" and d["SearchTorrentsForm[sortType]"] == "DESC"
               for d in sitio.listados_pedidos)


def test_no_pasa_de_max_paginas(entorno):
    # Defecto: recorrer todo el sitio (7800 páginas) cuando no hay nada nuevo que ofrecer.
    sitio = Sitio([[lanz(i, anio=2020)] for i in range(1, 9)])
    assert entorno.buscar(sitio, max_paginas=3) is None
    assert len(sitio.listados_pedidos) == 3


def test_sin_pasar_el_filtro_en_ninguna_pagina_devuelve_none(entorno):
    # Defecto: devolver un lanzamiento descartado cuando se acaban las páginas.
    sitio = Sitio([[lanz(1, anio=2020)], []])
    assert entorno.buscar(sitio) is None


def test_los_descartes_del_listado_no_gastan_peticiones_de_ficha(entorno):
    # Defecto: pedir la ficha de cada una de las 12 filas de cada página (3,5 s por petición) aunque el
    # listado ya diga que el lanzamiento es viejo, de otro estilo o de un formato malo.
    sitio = Sitio([[lanz(1, anio=2020), lanz(2, estilo="Rock"), lanz(3, formato="mp4"), lanz(4, album="Cuatro")]])
    assert entorno.buscar(sitio)["id"] == 4
    assert sitio.fichas_pedidas == [4]


def test_el_listado_real_se_recorre_hasta_el_primero_que_pasa(entorno):
    # Defecto: el recorrido no funciona con el HTML real del sitio (el apóstrofe, la discografía sin año,
    # el formato "VBR spectre"). Con el 370501 ya ofrecido, el primero válido del listado real es el 370483
    # y solo la discografía (sin año en el listado) obliga a pedir otra ficha antes.
    entorno.ofrecidos.write_text(json.dumps({"370501": {"estado": "ofrecido", "fecha": "x"}}), encoding="utf-8")
    sitio = Sitio([], fichas_extra={
        370490: _leer("lanzamiento_370490.html"),
        370483: pagina_ficha(lanz(370483, banda="At First Light", album="Subaltern Obsequy", estilo="Melodic Death Metal")),
    })
    sitio.pedir = lambda url, datos=None, base=sitio.pedir: (
        (200, _leer("listado_nuevos_1.html")) if url.endswith("/search.html") and datos["SearchTorrentsForm[page]"] == "0"
        else base(url, datos))
    candidato = entorno.buscar(sitio)
    assert candidato["id"] == 370483 and candidato["banda"] == "At First Light"
    assert sitio.fichas_pedidas == [370490, 370483]


def test_una_ficha_ilegible_se_salta_y_la_busqueda_sigue(entorno, capsys):
    # Defecto: que una ficha rota o borrada (404) detenga el tercer turno entero.
    sitio = Sitio([[lanz(1), lanz(2, album="Album Dos"), lanz(3, album="Album Tres")]])
    sitio.fichas[1] = "<html><body>Please log in</body></html>"
    del sitio.fichas[2]
    assert entorno.buscar(sitio)["id"] == 3


def test_varias_fichas_ilegibles_seguidas_son_un_error_del_sitio(entorno):
    # Defecto: seguir pidiendo fichas cuando el sitio cambió de diseño o pide iniciar sesión: 60 peticiones
    # inútiles y ningún aviso.
    sitio = Sitio([[lanz(i, album=f"Album {i}") for i in range(1, 6)]])
    for i in range(1, 6):
        sitio.fichas[i] = "<html><body>Please log in</body></html>"
    with pytest.raises(mt.ErrorSitio):
        entorno.buscar(sitio)
    assert len(sitio.fichas_pedidas) == mt.FALLOS_SEGUIDOS_MAX


def test_un_listado_sin_filas_en_la_primera_pagina_es_un_error_del_sitio(entorno):
    # Defecto: tomar "el sitio no trae nada" por "no hay nada nuevo" cuando el diseño cambió.
    with pytest.raises(mt.ErrorSitio):
        entorno.buscar(Sitio([[]]))


def test_el_tope_de_peticiones_termina_sin_candidato_y_avisa(entorno, capsys):
    # Defecto: dejar escapar TopeDePeticiones (un aviso de cortesía, no un fallo) hasta el servicio.
    sitio = Sitio([[lanz(1, anio=2020)], [lanz(2)]])
    assert fm.siguiente_candidato(cliente=sitio.cliente(max_peticiones=1), hoy=HOY) is None
    assert "tope" in capsys.readouterr().out


def test_el_codigo_429_se_propaga_como_error_del_sitio(entorno):
    # Defecto: tragarse el 429 y seguir pidiendo (o devolver None como si no hubiera nada): el sitio pidió
    # parar y quien llama necesita saberlo.
    sitio = Sitio([[lanz(1)]])
    sitio.pedir = lambda url, datos=None: (429, "")
    with pytest.raises(mt.ErrorSitio):
        entorno.buscar(sitio)


# --- el registro de ids ofrecidos ---------------------------------------------------------------------

def test_anotar_escribe_el_estado_por_id_y_conserva_lo_anterior(entorno):
    # Defecto: pisar los ids ya anotados con el nuevo (se vuelven a ofrecer), no aceptar el id como texto
    # (así lo entrega el listado) o dejar archivos temporales sueltos junto al registro.
    fm.anotar(370501, "ofrecido")
    fm.anotar("370492", "saltado")
    fm.anotar(370501, "descargado")
    datos = json.loads(entorno.ofrecidos.read_text(encoding="utf-8"))
    assert set(datos) == {"370501", "370492"}
    assert datos["370501"]["estado"] == "descargado" and datos["370492"]["estado"] == "saltado"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}", datos["370501"]["fecha"])
    assert [p.name for p in entorno.tmp.iterdir() if p.name.endswith(".tmp")] == []


def test_anotar_un_id_hace_que_la_busqueda_lo_salte(entorno):
    # Defecto: que lo que escribe `anotar` y lo que lee `siguiente_candidato` no coincidan en forma
    # (clave, nombre del campo o ruta) y el id anotado se ofrezca igual.
    fm.anotar(1, "ofrecido")
    assert entorno.buscar(Sitio([[lanz(1), lanz(2, album="Album Dos")]]))["id"] == 2


def test_anotar_un_estado_desconocido_falla(entorno):
    # Defecto: anotar "ofrecdo" (error de tipeo) y que el id nunca quede como visto.
    with pytest.raises(ValueError):
        fm.anotar(1, "ofrecdo")
    assert not entorno.ofrecidos.exists()


def test_anotar_sobre_un_registro_corrupto_lo_rehace_y_avisa(entorno, capsys):
    # Defecto: que un registro roto impida anotar (el servicio ofrecería el mismo álbum en cada vuelta).
    entorno.ofrecidos.write_text("{roto", encoding="utf-8")
    fm.anotar(5, "saltado")
    assert json.loads(entorno.ofrecidos.read_text(encoding="utf-8"))["5"]["estado"] == "saltado"
    assert "vacío" in capsys.readouterr().out


# --- la portada --------------------------------------------------------------------------------------

URL_PORTADA = "https://en.metal-tracker.com/torrents/images/3704920.jpg"


def _no_pedir(url):
    raise AssertionError(f"no debía pedirse: {url}")


@pytest.mark.parametrize("url", [
    "http://en.metal-tracker.com/torrents/images/3704920.jpg",
    "https://otro.example/torrents/images/3704920.jpg",
    "https://en.metal-tracker.com.otro.example/torrents/images/3704920.jpg",
    "https://en.metal-tracker.com/torrents/download/id/370492.html",
    "https://en.metal-tracker.com/torrents/download/id/370492.jpg",
    "https://en.metal-tracker.com/torrents/370492.html",
    "https://en.metal-tracker.com/torrents/images/3704920.jpg?x=1",
    "file:///etc/passwd",
    "",
], ids=["http", "otro host", "prefijo del host", "descarga del torrent", "descarga con extensión de imagen",
        "no es imagen", "con parámetros", "archivo local", "vacía"])
def test_bajar_portada_rechaza_lo_que_no_es_una_imagen_https_del_sitio(tmp_path, url):
    # Defecto: bajar con la sesión del servicio una URL que no es la portada del sitio: un host ajeno
    # (SSRF), texto plano por http, un archivo local o, peor, el .torrent de /torrents/download/.
    destino = tmp_path / "portada.jpg"
    assert fm.bajar_portada(url, destino, pedir=_no_pedir) is None
    assert not destino.exists()


def test_bajar_portada_guarda_la_imagen_y_devuelve_la_ruta(tmp_path):
    # Defecto: guardar los bytes en otra ruta o no crear la carpeta del álbum que todavía no existe.
    destino = tmp_path / "nueva" / "carpeta" / "portada.jpg"
    pedidas = []
    assert fm.bajar_portada(URL_PORTADA, destino, pedir=lambda url: (pedidas.append(url), (200, JPEG))[1]) == destino
    assert destino.read_bytes() == JPEG and pedidas == [URL_PORTADA]


@pytest.mark.parametrize("respuesta", [
    (404, b""), (503, b""), (200, b"<html><body>Please log in</body></html>"), (200, b""),
    (200, JPEG + b"\x00" * 5000),
], ids=["404", "503", "html con extensión jpg", "vacía", "demasiado grande"])
def test_bajar_portada_con_una_respuesta_mala_devuelve_none_sin_dejar_archivo(tmp_path, monkeypatch, respuesta):
    # Defecto: guardar como portada una página de error (el envío a Telegram falla después con un archivo
    # que no es imagen) o dejar a medias un archivo que otro paso tomaría por bueno.
    monkeypatch.setattr(fm, "MAX_BYTES_PORTADA", 2000)
    destino = tmp_path / "portada.jpg"
    assert fm.bajar_portada(URL_PORTADA, destino, pedir=lambda url: respuesta) is None
    assert list(tmp_path.iterdir()) == []


def test_bajar_portada_con_error_de_red_devuelve_none(tmp_path):
    # Defecto: que una caída de red al bajar la portada tumbe el turno en vez de ofrecer sin portada.
    def pedir(url):
        raise mt.ErrorSitio("sin conexión")

    assert fm.bajar_portada(URL_PORTADA, tmp_path / "portada.jpg", pedir=pedir) is None
