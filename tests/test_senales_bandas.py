"""Tests de `python -m senales metal-tracker bandas`: la popularidad de cada banda de la cola en metal-tracker.

El parser de la búsqueda se prueba sobre páginas reales recortadas (`tests/fixtures/metal_tracker/`). La corrida
se prueba contra un sitio falso en memoria: ninguna prueba toca la red.
"""
import json
import re
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

import pytest

import registro_publicados as rp
from senales import bandas
from senales import metal_tracker as mt
from senales.__main__ import main

FIXTURES = Path(__file__).parent / "fixtures" / "metal_tracker"
AHORA = datetime(2026, 12, 3, 18, 0, 0, tzinfo=timezone.utc)
AGREGADO_PLANTILLA = "03/12/2026 17:33:57"
PLANTILLA_LANZAMIENTO = (FIXTURES / "lanzamiento_370492.html").read_text(encoding="utf-8")
BUSQUEDA_SUPPURATION = (FIXTURES / "busqueda_suppuration.html").read_text(encoding="utf-8")
BUSQUEDA_VACIA = (FIXTURES / "busqueda_vacia.html").read_text(encoding="utf-8")


# --- sitio falso -------------------------------------------------------------------------------------

def _pagina_lanzamiento(id_, descargas, titulo, estilo):
    """Una ficha real (fixture 370492) con el id, las descargas, el título y el estilo cambiados."""
    html = PLANTILLA_LANZAMIENTO.replace("370492", str(id_))
    html = html.replace("Eleine - The Water Taste Of Blood", titulo).replace("Sympho Metal", estilo)
    html, cambios = re.subn(r">159</a> \(Taken", f">{descargas}</a> (Taken", html)
    assert cambios == 1, "el fixture cambió: la plantilla ya no calza"
    return html


def _fila(id_, titulo, estilo, seeders=11, leechers=0):
    """Una fila de búsqueda con la estructura real: cuenta seeders y leechers, NO descargas."""
    estilo_html = f"<br/>Style: {estilo}" if estilo else ""
    titulo_html = escape(titulo)
    return (
        f'<div class="smallalbum" id="torrent{id_}"><div class="thumb"><a title="{titulo_html}" '
        f'href="/torrents/{id_}.html"><img class="updates" src="/x.jpg" alt="{titulo_html}" /></a></div>'
        f'<a title="{titulo_html}" href="/torrents/{id_}.html"><h3 title=\'{titulo}\'>{titulo}</h3></a>'
        f"<div class='center peersinfo'><img title=\"Seeded\" src=\"/images/up.png\" alt=\"Seeding\" />"
        f'<font color="green">{seeders}</font>&nbsp;<img title="Downloading" src="/images/down.png" '
        f'alt="Downloading" /><font color="red">{leechers}</font>&nbsp;</div>Seeded: <i>Anonymous</i><br/>'
        f"Type: Music<br/>Year: 2020<br/>Size: 100 MB<br/>Format: 320 mp3<br/>Country: Chile{estilo_html}</div>"
    )


def _pagina_busqueda(filas):
    if filas:
        cuerpo = "".join(filas)
    else:
        cuerpo = '<div style=\'width: 90%\'><div class="alert alert-error">Torrents not found</div></div>'
    return (f"<html><body><table class='tablebrowse' id='torrenttable'><tr><td><b>Sort by: </b></td></tr>"
            f"<tr><td>{cuerpo}</td></tr><tr><td>Total: {len(filas)}</td></tr></table></body></html>")


class Reloj:
    def __init__(self):
        self.dormidos = []

    def dormir(self, segundos):
        self.dormidos.append(segundos)


class SitioFalso:
    """metal-tracker en memoria: la búsqueda es por subcadena del título (12 por página) y cada lanzamiento tiene ficha."""

    def __init__(self):
        self.lanzamientos = []   # dicts id, titulo, estilo, descargas; el más nuevo primero
        self.peticiones = []     # (url, datos)
        self.forzar = {}         # nº de petición (desde 1) -> código HTTP
        self.html_busqueda = None  # si se pone, la búsqueda devuelve siempre esto
        self.fichas_rotas = set()  # ids cuya ficha no tiene la estructura esperada

    def agregar(self, id_, titulo, estilo="Death Metal", descargas=10):
        self.lanzamientos.insert(0, {"id": id_, "titulo": titulo, "estilo": estilo, "descargas": descargas})

    def pedir(self, url, datos=None):
        self.peticiones.append((url, datos))
        codigo = self.forzar.get(len(self.peticiones))
        if codigo:
            return codigo, ""
        if url.endswith("/torrents/search.html"):
            if self.html_busqueda is not None:
                return 200, self.html_busqueda
            consulta = datos["SearchTorrentsForm[nameTorrent]"].lower()
            pagina = int(datos["SearchTorrentsForm[page]"])
            coinciden = [r for r in self.lanzamientos if consulta in r["titulo"].lower()]
            visibles = coinciden[pagina * 12:(pagina + 1) * 12]
            return 200, _pagina_busqueda([_fila(r["id"], r["titulo"], r["estilo"]) for r in visibles])
        encontrado = re.search(r"/torrents/(\d+)\.html$", url)
        for r in self.lanzamientos:
            if encontrado and r["id"] == int(encontrado.group(1)):
                if r["id"] in self.fichas_rotas:
                    return 200, "<html><body>Please log in to see this page</body></html>"
                return 200, _pagina_lanzamiento(r["id"], r["descargas"], r["titulo"], r["estilo"])
        return 404, ""

    @property
    def urls(self):
        return [url for url, _ in self.peticiones]

    @property
    def busquedas(self):
        """Los datos del formulario de cada búsqueda, en orden."""
        return [datos for url, datos in self.peticiones if url.endswith("/torrents/search.html")]

    @property
    def consultas(self):
        return [datos["SearchTorrentsForm[nameTorrent]"] for datos in self.busquedas]

    @property
    def fichas(self):
        return [int(re.search(r"/(\d+)\.html$", url).group(1)) for url in self.urls if not url.endswith("search.html")]


def _correr(tmp_path, sitio, cola, ahora=AHORA, max_peticiones=150, **extra):
    return bandas.consultar_bandas(
        pedir=sitio.pedir, dormir=Reloj().dormir, ahora=lambda: ahora, listar_cola=lambda: list(cola),
        ruta_popularidad=tmp_path / "popularidad.json", ruta_almacen=tmp_path / "metal_tracker.json",
        max_peticiones=max_peticiones, **extra)


def _popularidad(tmp_path):
    return json.loads((tmp_path / "popularidad.json").read_text(encoding="utf-8"))


def _guardar_popularidad(tmp_path, bandas_guardadas):
    (tmp_path / "popularidad.json").write_text(
        json.dumps({"actualizado": AHORA.isoformat(), "bandas": bandas_guardadas}), encoding="utf-8")


def _entrada_banda(nombre, hace_dias, descargas=5):
    return {"banda": nombre, "descargas": descargas, "lanzamientos": 1, "estilo": "Death Metal",
            "consultada": (AHORA - timedelta(days=hace_dias)).isoformat()}


def _lanzamiento_guardado(id_, banda, descargas, foto_hace_dias, estilo="Death Metal"):
    """Un lanzamiento en el almacén como lo deja el colector: con una foto de descargas en el historial."""
    foto = (AHORA - timedelta(days=foto_hace_dias)).isoformat()
    return {"id": id_, "banda": banda, "album": "Album", "anio": 2020, "estilo": estilo, "estilos_extra": [],
            "pais": "Chile", "formato": "320 mp3", "tamano": "1 MB", "agregado": "2020-01-01T00:00:00+03:00",
            "descargas": descargas, "duracion_s": None, "pistas": [], "historial": [[foto, descargas]]}


def _almacen_con(tmp_path, *entradas):
    almacen = mt.Almacen(tmp_path / "metal_tracker.json")
    for entrada in entradas:
        almacen.lanzamientos[str(entrada["id"])] = entrada
    almacen.guardar()


# --- el parser de las filas de búsqueda ---------------------------------------------------------------

def test_parsear_busqueda_real_devuelve_ids_titulos_bandas_y_estilos():
    filas = mt.parsear_busqueda(BUSQUEDA_SUPPURATION)
    assert [f["id"] for f in filas] == [366225, 342398, 339272, 274869, 253729, 250989, 249348]
    assert filas[3] == {
        "id": 274869, "titulo": "Suppuration(UKR) - Discography (1992 - 1993)",
        "banda": "Suppuration",  # sin la etiqueta de país
        "estilo": "Death Metal (Doom Death Metal)"}
    assert [f["banda"] for f in filas] == [
        "Protrusion", "Suppuration", "Suppuration", "Suppuration", "Disgorgement of Intestinal Lymphatic Suppuration",
        "Suppuration", "Suppuration"]
    assert [f["estilo"] for f in filas][4:] == ["Goregrind", "Death Metal", "Brutal Death Metal"]
    # Nada del resto de la fila se cuela: ni seeders, ni quien lo subió.
    assert all("Seeded" not in f["titulo"] and "Seeded" not in f["estilo"] for f in filas)


def test_parsear_busqueda_vacia_es_una_lista_y_una_pagina_ajena_es_un_error():
    assert mt.parsear_busqueda(BUSQUEDA_VACIA) == []
    with pytest.raises(mt.ErrorPagina):
        mt.parsear_busqueda("<html><body>Please log in to see this page</body></html>")


def test_parsear_busqueda_salta_los_mayor_que_sueltos_y_los_apostrofes_del_titulo():
    # El apóstrofe sin escapar rompe el atributo entre comillas simples del <h3>: el título sale del enlace.
    fila = _fila(77, "Sacred Oath - Don't Be Afraid", "Heavy Metal")
    # Restos sueltos de etiquetas rotas: un ">" entre campos y otro detrás del estilo.
    fila = fila.replace("Type: Music", "&gt;<br/>> Type: Music").replace("Style: Heavy Metal</div>", "Style: Heavy Metal<br/>></div>")
    sin_estilo = _fila(78, "Otra Banda - Sin Estilo", None)[:-len("</div>")] + "<br/>></div>"
    estilo_solo_resto = _fila(79, "Banda - Raro", ">")
    estilo_con_resto = _fila(80, "Banda - Tambien", "Death Metal >")
    filas = mt.parsear_busqueda(_pagina_busqueda([fila, sin_estilo, estilo_solo_resto, estilo_con_resto]))
    assert filas == [
        {"id": 77, "titulo": "Sacred Oath - Don't Be Afraid", "banda": "Sacred Oath", "estilo": "Heavy Metal"},
        {"id": 78, "titulo": "Otra Banda - Sin Estilo", "banda": "Otra Banda", "estilo": None},
        {"id": 79, "titulo": "Banda - Raro", "banda": "Banda", "estilo": None},          # no ">"
        {"id": 80, "titulo": "Banda - Tambien", "banda": "Banda", "estilo": "Death Metal"},
    ]


def test_parsear_busqueda_sin_separador_en_el_titulo_no_tiene_banda():
    filas = mt.parsear_busqueda(_pagina_busqueda([_fila(5, "Varios Artistas Recopilatorio", "Death Metal")]))
    assert filas[0]["banda"] is None


# --- el filtro de estilo -------------------------------------------------------------------------------

@pytest.mark.parametrize("estilo, valido", [
    ("Death Metal", True),
    ("BRUTAL DEATH METAL", True),                    # sin distinguir mayúsculas
    ("Goregrind", True),
    ("Rock (Другой (Other))", False),                # el homónimo "Chimo" de otro género
    ("Pop (Indie)", False),
    ("", False),
    (None, False),
])
def test_estilo_valido_acepta_metal_y_descarta_el_resto(estilo, valido):
    assert bandas.estilo_valido(estilo) is valido


# --- consultar_bandas: coincidencia ------------------------------------------------------------------

def test_la_busqueda_manda_el_nombre_de_la_banda_solo(tmp_path):
    sitio = SitioFalso()
    _correr(tmp_path, sitio, ["Suppuration - Ecclesiastical Blasphemy (2022) [EP]"])
    # Ni álbum, ni año, ni " - " al final: con el separador el sitio no devuelve nada.
    assert sitio.busquedas == [{
        "SearchTorrentsForm[nameTorrent]": "Suppuration", "SearchTorrentsForm[page]": "0",
        "SearchTorrentsForm[sort]": "date", "SearchTorrentsForm[sortType]": "DESC"}]


def test_coincide_por_clave_de_banda_sin_la_etiqueta_de_pais_y_descarta_lo_que_solo_contiene_el_nombre(tmp_path):
    sitio = SitioFalso()
    sitio.html_busqueda = BUSQUEDA_SUPPURATION   # la página real: 5 de Suppuration y 2 que solo la contienen
    for id_, descargas in ((342398, 242), (339272, 10), (274869, 5), (250989, 3), (249348, 1)):
        sitio.agregar(id_, "Suppuration(UKR) - Discography" if id_ == 274869 else "Suppuration - X", descargas=descargas)
    resumen = _correr(tmp_path, sitio, ["Suppuration - Ecclesiastical Blasphemy (2022) [EP]"])
    assert sorted(sitio.fichas) == [249348, 250989, 274869, 339272, 342398]
    # "Protrusion - The Last Suppuration" (366225) y el "Disgorgement of ... Suppuration" (253729) no son la banda.
    assert 366225 not in sitio.fichas and 253729 not in sitio.fichas
    entrada = _popularidad(tmp_path)["bandas"]["suppuration"]
    assert (entrada["lanzamientos"], entrada["descargas"]) == (5, 242 + 10 + 5 + 3 + 1)
    assert resumen["encontradas"] == 1


def test_un_homonimo_con_estilo_que_no_es_metal_se_descarta(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(1, "Chimo - Flores", estilo="Rock (Другой (Other))", descargas=900)
    sitio.agregar(2, "Chimo - Rituales", estilo="Doom Metal", descargas=7)
    _correr(tmp_path, sitio, ["Chimo - Rituales (2020)"])
    assert sitio.fichas == [2]                        # ni siquiera se pide la ficha del homónimo
    entrada = _popularidad(tmp_path)["bandas"]["chimo"]
    assert (entrada["lanzamientos"], entrada["descargas"]) == (1, 7)


def test_el_estilo_de_la_banda_es_el_mas_comun_de_sus_lanzamientos(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(1, "Banda - Uno", estilo="Grindcore")
    sitio.agregar(2, "Banda - Dos", estilo="Death Metal")
    sitio.agregar(3, "Banda - Tres", estilo="Death Metal")
    _correr(tmp_path, sitio, ["Banda - Cuatro"])
    assert _popularidad(tmp_path)["bandas"]["banda"]["estilo"] == "Death Metal"


# --- consultar_bandas: descargas y almacén ------------------------------------------------------------

def test_las_descargas_salen_de_la_ficha_no_de_los_numeros_de_la_fila(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(5, "Banda - Uno", descargas=242)   # su fila dice 11 y 0 (seeders y leechers)
    _correr(tmp_path, sitio, ["Banda - Dos"])
    assert _popularidad(tmp_path)["bandas"]["banda"]["descargas"] == 242


def test_un_lanzamiento_guardado_hace_menos_de_30_dias_no_se_pide_otra_vez(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(1, "Banda - Uno", descargas=999)   # el sitio diría 999; lo guardado dice 100
    sitio.agregar(2, "Banda - Dos", descargas=20)
    _almacen_con(tmp_path, _lanzamiento_guardado(1, "Banda", 100, foto_hace_dias=29))
    _correr(tmp_path, sitio, ["Banda - Tres"])
    assert sitio.fichas == [2]
    assert _popularidad(tmp_path)["bandas"]["banda"]["descargas"] == 100 + 20


def test_un_lanzamiento_guardado_hace_mas_de_30_dias_se_pide_y_se_guarda_con_su_foto(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(1, "Banda - Uno", descargas=140)
    _almacen_con(tmp_path, _lanzamiento_guardado(1, "Banda", 100, foto_hace_dias=31))
    _correr(tmp_path, sitio, ["Banda - Tres"])
    assert sitio.fichas == [1]
    assert _popularidad(tmp_path)["bandas"]["banda"]["descargas"] == 140
    # Queda en el mismo almacén que lee `tendencias`, con una foto nueva sin perder la vieja.
    guardado = mt.Almacen(tmp_path / "metal_tracker.json").lanzamientos["1"]
    assert guardado["descargas"] == 140
    assert [d for _, d in guardado["historial"]] == [100, 140]
    assert guardado["historial"][-1][0] == AHORA.isoformat(timespec="seconds")


def test_un_lanzamiento_nuevo_queda_guardado_en_el_almacen_del_colector(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(9, "Banda - Uno", descargas=33)
    _correr(tmp_path, sitio, ["Banda - Tres"])
    guardado = mt.Almacen(tmp_path / "metal_tracker.json").lanzamientos["9"]
    assert (guardado["banda"], guardado["album"], guardado["descargas"]) == ("Banda", "Uno", 33)
    assert mt.tendencias(mt.Almacen(tmp_path / "metal_tracker.json"), 7, ahora=AHORA)[0]["id"] == 9


# --- consultar_bandas: paginación --------------------------------------------------------------------

@pytest.mark.parametrize("coincidencias, paginas_pedidas", [
    (5, [0]),             # una página corta: no se pide otra
    (12, [0, 1]),         # una página llena: la siguiente decide, y viene vacía
    (14, [0, 1]),         # la segunda trae 2: corta
    (40, [0, 1, 2]),      # nunca pasa de 3 páginas
])
def test_la_paginacion_se_detiene_en_una_pagina_corta_y_en_tres_paginas(tmp_path, coincidencias, paginas_pedidas):
    sitio = SitioFalso()
    for i in range(coincidencias):
        sitio.agregar(100 + i, f"Banda - Disco {i}")
    resumen = _correr(tmp_path, sitio, ["Banda - Otro"])
    assert [int(d["SearchTorrentsForm[page]"]) for d in sitio.busquedas] == paginas_pedidas
    esperados = min(coincidencias, 36)   # 3 páginas de 12
    assert _popularidad(tmp_path)["bandas"]["banda"]["lanzamientos"] == esperados
    assert resumen["peticiones"] == len(paginas_pedidas) + esperados


# --- consultar_bandas: qué bandas y en qué orden ------------------------------------------------------

def test_las_nunca_consultadas_van_antes_que_las_vencidas_y_las_frescas_se_saltan(tmp_path):
    cola = ["Alfa - Uno", "Bravo - Uno", "Charlie - Uno", "Delta - Uno", "Eco - Uno"]
    _guardar_popularidad(tmp_path, {
        "alfa": _entrada_banda("Alfa", hace_dias=29),     # fresca: se salta
        "bravo": _entrada_banda("Bravo", hace_dias=31),   # vencida
        "eco": _entrada_banda("Eco", hace_dias=45),       # vencida
    })
    sitio = SitioFalso()
    resumen = _correr(tmp_path, sitio, cola)
    assert sitio.consultas == ["Charlie", "Delta", "Bravo", "Eco"]
    assert resumen["consultadas"] == 4 and resumen["pendientes"] == 0
    # Alfa quedó tal cual, y Bravo se renovó (ya no es vieja).
    bandas_guardadas = _popularidad(tmp_path)["bandas"]
    assert bandas_guardadas["alfa"]["consultada"] == (AHORA - timedelta(days=29)).isoformat()
    assert bandas_guardadas["bravo"]["consultada"] == AHORA.isoformat()


def test_la_cola_se_deduplica_por_clave_de_banda_y_se_consulta_una_vez(tmp_path):
    sitio = SitioFalso()
    _correr(tmp_path, sitio, ["Banda Uno - Disco A (2020)", "BANDA UNO - Disco B (2021) [EP]", "Banda Uno - Disco A__2"])
    assert sitio.consultas == ["Banda Uno"]


def test_una_banda_sin_coincidencias_se_guarda_con_cero_y_no_se_busca_otra_vez_antes_de_30_dias(tmp_path):
    sitio = SitioFalso()
    sitio.html_busqueda = BUSQUEDA_VACIA
    _correr(tmp_path, sitio, ["Nadie - Nada (2020)"])
    entrada = _popularidad(tmp_path)["bandas"]["nadie"]
    assert (entrada["descargas"], entrada["lanzamientos"], entrada["estilo"]) == (0, 0, "")
    pedidas = len(sitio.peticiones)
    resumen = _correr(tmp_path, sitio, ["Nadie - Nada (2020)"], ahora=AHORA + timedelta(days=29))
    assert len(sitio.peticiones) == pedidas and resumen["consultadas"] == 0
    _correr(tmp_path, sitio, ["Nadie - Nada (2020)"], ahora=AHORA + timedelta(days=31))
    assert len(sitio.peticiones) == pedidas + 1


# --- consultar_bandas: el archivo --------------------------------------------------------------------

def test_el_archivo_usa_la_clave_de_banda_de_la_carpeta_y_la_forma_del_contrato(tmp_path):
    carpeta = "ÁNGEL de Cráneo - Álbum (2021) [EP]"
    sitio = SitioFalso()
    sitio.agregar(3, "Ángel de Cráneo - Otro", descargas=8)
    _correr(tmp_path, sitio, [carpeta])
    datos = _popularidad(tmp_path)
    assert set(datos) == {"actualizado", "bandas"} and datos["actualizado"] == AHORA.isoformat()
    assert list(datos["bandas"]) == [rp.clave_banda(carpeta)] and rp.clave_banda(carpeta) == "angeldecraneo"
    assert datos["bandas"]["angeldecraneo"] == {
        "banda": "ÁNGEL de Cráneo", "descargas": 8, "lanzamientos": 1, "estilo": "Death Metal",
        "consultada": AHORA.isoformat()}


def test_la_corrida_conserva_las_bandas_ya_consultadas_que_no_estan_en_la_cola(tmp_path):
    _guardar_popularidad(tmp_path, {"fuera": _entrada_banda("Fuera", hace_dias=2)})
    _correr(tmp_path, SitioFalso(), ["Dentro - Uno"])
    assert set(_popularidad(tmp_path)["bandas"]) == {"fuera", "dentro"}


def test_un_archivo_de_popularidad_ilegible_se_reemplaza_sin_fallar(tmp_path):
    (tmp_path / "popularidad.json").write_text("{esto no es json", encoding="utf-8")
    _correr(tmp_path, SitioFalso(), ["Dentro - Uno"])
    assert list(_popularidad(tmp_path)["bandas"]) == ["dentro"]


def test_la_escritura_es_atomica_un_fallo_deja_el_archivo_anterior_y_ningun_temporal(tmp_path, monkeypatch):
    ruta = tmp_path / "datos.json"
    mt.escribir_json_atomico(ruta, {"v": 1})

    def falla(self, destino):
        raise OSError("disco lleno")

    monkeypatch.setattr(Path, "replace", falla)
    with pytest.raises(OSError):
        mt.escribir_json_atomico(ruta, {"v": 2})
    assert json.loads(ruta.read_text(encoding="utf-8")) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["datos.json"]


# --- consultar_bandas: tope, cortes y cortesía -------------------------------------------------------

def test_el_tope_de_peticiones_corta_la_corrida_y_conserva_lo_ya_escrito(tmp_path):
    sitio = SitioFalso()
    cola = ["Alfa - Uno", "Bravo - Uno", "Charlie - Uno", "Delta - Uno", "Eco - Uno"]
    for i, banda in enumerate(("Alfa", "Bravo", "Charlie", "Delta", "Eco")):
        sitio.agregar(10 + i, f"{banda} - Disco", descargas=100 + i)   # 2 peticiones por banda: búsqueda y ficha
    resumen = _correr(tmp_path, sitio, cola, max_peticiones=5)
    assert len(sitio.peticiones) == 5
    assert resumen["limite_alcanzado"] is True and resumen["peticiones"] == 5
    assert resumen["consultadas"] == 2 and resumen["pendientes"] == 3
    # Charlie se quedó a medias (su búsqueda se hizo, su ficha no): no se escribe con descargas parciales.
    assert set(_popularidad(tmp_path)["bandas"]) == {"alfa", "bravo"}
    # La siguiente corrida sigue donde se quedó, sin repetir a Alfa ni a Bravo.
    sitio.peticiones.clear()
    resumen = _correr(tmp_path, sitio, cola, max_peticiones=150)
    assert sitio.consultas == ["Charlie", "Delta", "Eco"]
    assert resumen["pendientes"] == 0 and resumen["limite_alcanzado"] is False
    assert set(_popularidad(tmp_path)["bandas"]) == {"alfa", "bravo", "charlie", "delta", "eco"}


def test_lo_que_se_pidio_antes_del_tope_queda_en_el_almacen(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(1, "Alfa - Uno", descargas=50)
    sitio.agregar(2, "Alfa - Dos", descargas=60)
    _correr(tmp_path, sitio, ["Alfa - X"], max_peticiones=2)   # búsqueda + una ficha; la otra no cabe
    assert len(mt.Almacen(tmp_path / "metal_tracker.json").lanzamientos) == 1
    assert not (tmp_path / "popularidad.json").exists()   # Alfa quedó a medias: nada se escribe con cifras parciales


def test_un_http_429_corta_la_corrida_con_error_y_conserva_lo_ya_escrito(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(1, "Alfa - Uno", descargas=50)
    sitio.agregar(2, "Bravo - Uno", descargas=60)
    sitio.forzar[3] = 429    # la búsqueda de Bravo
    with pytest.raises(mt.ErrorSitio, match="429"):
        _correr(tmp_path, sitio, ["Alfa - X", "Bravo - X"])
    assert list(_popularidad(tmp_path)["bandas"]) == ["alfa"]
    assert len(sitio.peticiones) == 3     # sin reintentar


def test_una_ficha_ilegible_se_omite_y_tres_seguidas_cortan_la_corrida(tmp_path):
    sitio = SitioFalso()
    for id_ in (1, 2, 3):
        sitio.agregar(id_, f"Banda - Disco {id_}", descargas=10)
    sitio.fichas_rotas = {1}
    _correr(tmp_path, sitio, ["Banda - X"])
    entrada = _popularidad(tmp_path)["bandas"]["banda"]
    assert (entrada["lanzamientos"], entrada["descargas"]) == (2, 20)      # la ilegible no cuenta
    # Tres seguidas: el sitio cambió o pide iniciar sesión; se corta en vez de guardar ceros.
    sitio.fichas_rotas = {1, 2, 3}
    (tmp_path / "popularidad.json").unlink()
    (tmp_path / "metal_tracker.json").unlink()
    with pytest.raises(mt.ErrorSitio, match="fichas seguidas"):
        _correr(tmp_path, sitio, ["Banda - X"])
    assert not (tmp_path / "popularidad.json").exists()


def test_una_pagina_de_busqueda_sin_estructura_corta_en_vez_de_guardar_ceros(tmp_path):
    sitio = SitioFalso()
    sitio.html_busqueda = "<html><body>Please log in to see this page</body></html>"
    with pytest.raises(mt.ErrorSitio, match="búsqueda"):
        _correr(tmp_path, sitio, ["Alfa - X", "Bravo - X"])
    assert not (tmp_path / "popularidad.json").exists()
    assert len(sitio.peticiones) == 1


def test_nunca_se_pide_una_url_de_descarga_y_siempre_se_espera_entre_peticiones(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(1, "Alfa - Uno")
    sitio.agregar(2, "Bravo - Uno")
    reloj = Reloj()
    bandas.consultar_bandas(
        pedir=sitio.pedir, dormir=reloj.dormir, ahora=lambda: AHORA, listar_cola=lambda: ["Alfa - X", "Bravo - X"],
        ruta_popularidad=tmp_path / "popularidad.json", ruta_almacen=tmp_path / "metal_tracker.json")
    assert sitio.urls and all("/download/" not in url for url in sitio.urls)
    assert all(re.fullmatch(r"https://en\.metal-tracker\.com/torrents/(?:search|\d+)\.html", url) for url in sitio.urls)
    # La ficha real trae un enlace de descarga, y no se sigue.
    assert "/torrents/download/" in PLANTILLA_LANZAMIENTO
    assert reloj.dormidos == [mt.ESPERA_S] * (len(sitio.peticiones) - 1) and mt.ESPERA_S >= 3


# --- la cola de hoy ----------------------------------------------------------------------------------

def test_la_cola_sigue_el_orden_de_hoy_origenes_en_orden_y_el_mas_nuevo_primero(tmp_path, monkeypatch):
    import config
    primero, segundo = tmp_path / "primero", tmp_path / "segundo"
    for directorio, nombres in ((primero, ["Vieja - Disco (2019)", "Nueva - Disco (2023)", "SinAnio - Disco"]),
                                (segundo, ["Media - Disco (2021)"])):
        for nombre in nombres:
            (directorio / nombre).mkdir(parents=True)
    (primero / "suelto.txt").write_text("no es carpeta", encoding="utf-8")
    monkeypatch.setattr(config, "DIRS_ORIGEN_RENDER", (primero, tmp_path / "no_existe", segundo))
    assert bandas.cola_deathgrind() == [
        "Nueva - Disco (2023)", "Vieja - Disco (2019)", "SinAnio - Disco", "Media - Disco (2021)"]


# --- la línea de comandos ----------------------------------------------------------------------------

def _cli(tmp_path, sitio, cola, *argumentos):
    return main(
        ["metal-tracker", "bandas", "--almacen", str(tmp_path / "metal_tracker.json"),
         "--popularidad", str(tmp_path / "popularidad.json"), *argumentos],
        pedir=sitio.pedir, dormir=Reloj().dormir, ahora=lambda: AHORA, listar_cola=lambda: list(cola))


def test_cli_sale_con_cero_y_resume_consultadas_pendientes_y_las_diez_con_mas_descargas(tmp_path, capsys):
    nombres = ["Alfa", "Bravo", "Charlie", "Delta", "Eco", "Foxtrot", "Golf", "Hotel", "India", "Juliet", "Kilo", "Lima"]
    sitio = SitioFalso()
    for i, nombre in enumerate(nombres):
        sitio.agregar(100 + i, f"{nombre} - Disco", descargas=(i + 1) * 10)   # Lima es la que más, Alfa la que menos
    sitio.agregar(999, "Zulu - Disco", estilo="Pop", descargas=5000)          # no es metal: no cuenta
    cola = [f"{nombre} - Disco (2020)" for nombre in nombres] + ["Zulu - Disco (2020)", "Pendiente - Disco (2020)"]
    # Cabe todo menos la última banda: 14 bandas, 13 búsquedas y 12 fichas = 25; el tope corta antes de Pendiente.
    codigo = _cli(tmp_path, sitio, cola, "--max-peticiones", "25")
    salida = capsys.readouterr().out
    assert codigo == 0
    assert "13 bandas consultadas" in salida and "12 con lanzamientos" in salida
    assert "Pendientes en la cola: 1 de 14 bandas" in salida
    top = salida[salida.index("Lima"):]
    assert [n for n in nombres[::-1] if n in top] == nombres[::-1][:10]            # las 10 de más descargas, en orden
    assert "Zulu" not in salida     # sin descargas: no entra al ranking


def test_cli_con_la_cola_vacia_lo_dice_y_sale_con_cero(tmp_path, capsys):
    assert _cli(tmp_path, SitioFalso(), []) == 0
    assert "cola" in capsys.readouterr().out.lower()


def test_cli_sale_con_uno_si_el_sitio_responde_429_y_dice_lo_que_quedo_guardado(tmp_path, capsys):
    sitio = SitioFalso()
    sitio.agregar(1, "Alfa - Uno")
    sitio.agregar(2, "Bravo - Uno")
    sitio.forzar[3] = 429    # la búsqueda de Bravo, tras la búsqueda y la ficha de Alfa
    assert _cli(tmp_path, sitio, ["Alfa - X", "Bravo - X"]) == 1
    error = capsys.readouterr().err
    assert "Error:" in error and "429" in error and "guardado" in error
    assert list(_popularidad(tmp_path)["bandas"]) == ["alfa"]


def test_cli_sale_con_uno_si_el_almacen_es_ilegible(tmp_path, capsys):
    (tmp_path / "metal_tracker.json").write_text("{roto", encoding="utf-8")
    assert _cli(tmp_path, SitioFalso(), ["Alfa - X"]) == 1
    assert "Error:" in capsys.readouterr().err


@pytest.mark.parametrize("argumentos", [["--max-peticiones", "0"], ["--max-peticiones", "mucho"], ["--no-existe"]])
def test_cli_sale_con_dos_si_los_argumentos_estan_mal(tmp_path, argumentos):
    with pytest.raises(SystemExit) as salida:
        _cli(tmp_path, SitioFalso(), ["Alfa - X"], *argumentos)
    assert salida.value.code == 2
