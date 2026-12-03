"""Tests del colector de señales de metal-tracker: solo metadatos y con límites de cortesía.

Los parsers se prueban sobre páginas reales recortadas (`tests/fixtures/metal_tracker/`). El colector se
prueba contra un sitio falso: ninguna prueba toca la red. Una sola prueba levanta un servidor HTTP en
127.0.0.1 para comprobar el cliente real (sin cookies, sin seguir redirecciones).
"""
import json
import re
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from senales import metal_tracker as mt
from senales.__main__ import main

FIXTURES = Path(__file__).parent / "fixtures" / "metal_tracker"
AHORA = datetime(2026, 12, 3, 18, 0, 0, tzinfo=timezone.utc)
AGREGADO_PLANTILLA = "03/12/2026 17:33:57"  # hora del sitio (UTC+3): 14:33:57 UTC


def _leer(nombre):
    return (FIXTURES / nombre).read_text(encoding="utf-8")


PLANTILLA_LANZAMIENTO = _leer("lanzamiento_370492.html")


def _pagina_lanzamiento(id_, descargas, agregado=AGREGADO_PLANTILLA, titulo="Eleine - The Water Taste Of Blood",
                        pais="Sweden", estilo="Sympho Metal"):
    """Una página de lanzamiento real (fixture 370492) con el id, las descargas, el título y el resto cambiados."""
    html = PLANTILLA_LANZAMIENTO.replace("370492", str(id_))
    html = html.replace("Eleine - The Water Taste Of Blood", titulo)
    html = html.replace("Sympho Metal", estilo)
    html = html.replace("Sweden <img", f"{pais} <img")
    html, cambios_desc = re.subn(r">159</a> \(Taken", f">{descargas}</a> (Taken", html)
    html, cambios_fecha = re.subn(re.escape(AGREGADO_PLANTILLA), agregado, html)
    assert cambios_desc == 1 and cambios_fecha == 1, "el fixture cambió: la plantilla ya no calza"
    return html


def _pagina_listado(ids):
    """Un listado con la misma estructura que el real (cada lanzamiento en un div.smallalbum)."""
    celdas = "".join(
        f'<div class="smallalbum" id="torrent{i}"><div class="thumb"><a title="B - A{i}" href="/torrents/{i}.html">'
        f'<img src="/x.jpg" alt="x" /></a></div><a title="B - A{i}" href="/torrents/{i}.html"><h3>B - A{i}</h3></a>'
        f'Type: Music<br/>Country: Sweden</div>'
        for i in ids
    )
    return f"<html><body><table class='tablebrowse' id='torrenttable'><tr><td>{celdas}</td></tr></table></body></html>"


class Reloj:
    """Reloj falso: `dormir` lo adelanta, nada espera de verdad."""

    def __init__(self):
        self.t = 0.0
        self.dormidos = []

    def dormir(self, segundos):
        self.dormidos.append(segundos)
        self.t += segundos


class SitioFalso:
    """Sitio de metal-tracker en memoria: un listado por páginas y una página por lanzamiento."""

    def __init__(self, reloj=None, por_pagina=3):
        self.reloj = reloj or Reloj()
        self.por_pagina = por_pagina
        self.listado = []          # ids, el más nuevo primero
        self.lanzamientos = {}     # id -> dict(descargas, agregado, titulo, pais, estilo)
        self.forzar = {}           # nº de petición (desde 1) -> código HTTP
        self.html_roto = set()     # ids cuya página no tiene la estructura esperada
        self.peticiones = []       # (t, url, datos)

    def agregar(self, id_, descargas, agregado=AGREGADO_PLANTILLA, **resto):
        self.lanzamientos[id_] = {"descargas": descargas, "agregado": agregado, **resto}
        if id_ not in self.listado:
            self.listado.insert(0, id_)

    def pedir(self, url, datos=None):
        self.peticiones.append((self.reloj.t, url, datos))
        codigo = self.forzar.get(len(self.peticiones))
        if codigo:
            return codigo, ""
        if url.endswith("/torrents/search.html"):
            pagina = int((datos or {}).get("SearchTorrentsForm[page]", "0"))
            ids = self.listado[pagina * self.por_pagina:(pagina + 1) * self.por_pagina]
            return 200, _pagina_listado(ids)
        encontrado = re.search(r"/torrents/(\d+)\.html$", url)
        if encontrado and int(encontrado.group(1)) in self.lanzamientos:
            id_ = int(encontrado.group(1))
            if id_ in self.html_roto:
                return 200, "<html><body>Please log in to see this page</body></html>"
            return 200, _pagina_lanzamiento(id_, **self.lanzamientos[id_])
        return 404, ""

    @property
    def urls(self):
        return [url for _, url, _ in self.peticiones]


def _recolectar(tmp_path, sitio, paginas=1, ahora=AHORA, **extra):
    almacen = mt.Almacen(tmp_path / "metal_tracker.json")
    resumen = mt.recolectar(almacen, paginas, pedir=sitio.pedir, dormir=sitio.reloj.dormir, ahora=lambda: ahora, **extra)
    return almacen, resumen


def _entrada(id_, banda="Banda", pais="Sweden", estilo="Death Metal", agregado=AHORA - timedelta(days=2),
             historial=(), descargas=0, estilos_extra=()):
    return {
        "id": id_, "banda": banda, "album": f"Album {id_}", "anio": 2026, "estilo": estilo,
        "estilos_extra": list(estilos_extra), "pais": pais, "formato": "320 mp3", "tamano": "100 MB",
        "agregado": agregado.isoformat(), "descargas": descargas, "duracion_s": None, "pistas": [],
        "historial": [[fecha.isoformat(), n] for fecha, n in historial],
    }


def _almacen_con(tmp_path, *entradas):
    almacen = mt.Almacen(tmp_path / "metal_tracker.json")
    for entrada in entradas:
        almacen.lanzamientos[str(entrada["id"])] = entrada
    almacen.guardar()
    return almacen


# --- parsers sobre las páginas reales ---------------------------------------------------------------

def test_parsear_lanzamiento_real_con_pistas():
    datos = mt.parsear_lanzamiento(_leer("lanzamiento_370492.html"))
    pistas = datos.pop("pistas")
    assert datos == {
        "id": 370492, "banda": "Eleine", "album": "The Water Taste Of Blood", "anio": 2026,
        "estilo": "Sympho Metal", "estilos_extra": [], "pais": "Sweden", "formato": "320 mp3",
        "tamano": "136.31 MB",
        # El sitio muestra la hora de Moscú (UTC+3): se guarda con su desplazamiento, no como hora local ajena.
        "agregado": "2026-12-03T17:33:57+03:00",
        "descargas": 159,  # no los 83 seeders, ni los 239 de "Taken"
        "duracion_s": 59 * 60 + 5,
    }
    assert len(pistas) == 12
    assert pistas[0] == "Watch As We Rise" and pistas[-1] == "We Stand United"


def test_parsear_lanzamiento_discografia_sin_anio_ni_pistas():
    datos = mt.parsear_lanzamiento(_leer("lanzamiento_370490.html"))
    assert (datos["banda"], datos["album"]) == ("Arctora", "Discography (2022 - 2026)")
    assert datos["anio"] is None and datos["duracion_s"] is None and datos["pistas"] == []
    assert datos["estilo"] == "Melodic Death Metal" and datos["estilos_extra"] == ["Black Metal"]
    assert datos["pais"] == "Finland" and datos["descargas"] == 77


def test_parsear_lanzamiento_real_con_pistas_sin_punto_y_con_la_palabra_tracks_antes_del_encabezado():
    # Página real: "Rip type / Тип рипа: Tracks" aparece antes del encabezado y las pistas son "01 Legions (03:40)".
    datos = mt.parsear_lanzamiento(_leer("lanzamiento_370481.html"))
    assert (datos["banda"], datos["album"], datos["pais"], datos["formato"]) == (
        "Borussia Satan", "Pyrozän (Lossless)", "Germany", "FLAC")
    assert datos["duracion_s"] == 40 * 60 + 17 and datos["descargas"] == 77
    assert datos["pistas"][:3] == ["Legions", "Restless Eyes", "Dominance"] and len(datos["pistas"]) == 10


def test_parsear_lanzamiento_variantes_de_pistas_y_duracion():
    html = _leer("lanzamiento_370492.html")
    html = html.replace("00:59:05", "45:03").replace(
        "03. We March<br />", "03. Don't Be Afraid (07:43)<br />").replace(
        "08. They Walk Without A Name<br />", "<br />Bonus: no es una pista<br />")
    datos = mt.parsear_lanzamiento(html)
    assert datos["duracion_s"] == 45 * 60 + 3
    assert "Don't Be Afraid" in datos["pistas"]            # sin el "(07:43)" pegado
    assert len(datos["pistas"]) == 7                       # se corta en la primera línea que no es pista
    assert all(not p[0].isdigit() for p in datos["pistas"])


def test_parsear_lanzamiento_sin_estructura_falla_con_error_claro():
    with pytest.raises(mt.ErrorPagina):
        mt.parsear_lanzamiento("<html><body>Please log in to see this page</body></html>")


def test_parsear_listado_real_devuelve_los_ids_en_orden_sin_repetir():
    assert mt.parsear_listado(_leer("listado_nuevos.html")) == list(range(370492, 370480, -1))
    charts = mt.parsear_listado(_leer("listado_charts.html"))
    assert len(charts) == 20 and len(set(charts)) == 20 and charts[0] == 370433
    assert mt.parsear_listado("<html><body>nada</body></html>") == []


def test_parsear_listado_ignora_enlaces_de_descarga():
    html = _pagina_listado([7]).replace(
        "</td></tr>", '<a href="/torrents/download/id/999.html">bajar</a></td></tr>')
    assert mt.parsear_listado(html) == [7]


# --- recolectar -------------------------------------------------------------------------------------

def test_recolectar_guarda_nuevos_y_agrega_historial_a_los_recientes(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(101, 100)
    sitio.agregar(102, 50, agregado="02/12/2026 10:00:00")
    sitio.agregar(103, 10)
    # Uno viejo ya guardado: más de 14 días desde que se agregó, no se vuelve a pedir.
    viejo = _entrada(50, agregado=AHORA - timedelta(days=30), historial=[(AHORA - timedelta(days=29), 500)], descargas=500)
    _almacen_con(tmp_path, viejo)

    almacen, resumen = _recolectar(tmp_path, sitio)
    assert sorted(almacen.lanzamientos) == ["101", "102", "103", "50"]
    assert almacen.lanzamientos["101"]["historial"] == [[AHORA.isoformat(timespec="seconds"), 100]]
    assert resumen["nuevos"] == 3 and resumen["actualizados"] == 0
    assert len(sitio.peticiones) == 4  # un listado + tres páginas; el viejo no se pidió
    assert not any(url.endswith("/50.html") for url in sitio.urls)

    # Un día después: 104 es nuevo; 103 y 102 salen en el listado; 101 ya no, pero sigue reciente.
    sitio.agregar(104, 7)
    sitio.lanzamientos[101]["descargas"] = 160
    sitio.lanzamientos[102]["descargas"] = 90
    sitio.lanzamientos[103]["descargas"] = 25
    manana = AHORA + timedelta(days=1)
    sitio.peticiones.clear()
    almacen, resumen = _recolectar(tmp_path, sitio, ahora=manana)
    assert resumen["nuevos"] == 1 and resumen["actualizados"] == 3
    assert [n for _, n in almacen.lanzamientos["101"]["historial"]] == [100, 160]
    assert [n for _, n in almacen.lanzamientos["102"]["historial"]] == [50, 90]
    assert almacen.lanzamientos["102"]["historial"][1][0] == manana.isoformat(timespec="seconds")
    assert almacen.lanzamientos["104"]["historial"] == [[manana.isoformat(timespec="seconds"), 7]]
    assert almacen.lanzamientos["50"]["historial"] == viejo["historial"]  # intacto
    assert almacen.lanzamientos["101"]["descargas"] == 160  # el campo plano sigue al último valor

    # Y lo que quedó en el disco es lo mismo: se relee con otro objeto.
    assert mt.Almacen(tmp_path / "metal_tracker.json").lanzamientos == almacen.lanzamientos


def test_recolectar_no_vuelve_a_pedir_lo_tomado_hace_pocas_horas(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(101, 100)
    _recolectar(tmp_path, sitio)
    sitio.peticiones.clear()
    # Una hora después: ya hay foto reciente, solo se pide el listado (no se castiga al sitio).
    almacen, resumen = _recolectar(tmp_path, sitio, ahora=AHORA + timedelta(hours=1))
    assert sitio.urls == ["https://en.metal-tracker.com/torrents/search.html"]
    assert len(almacen.lanzamientos["101"]["historial"]) == 1 and resumen["actualizados"] == 0


def test_nunca_pide_urls_de_descarga(tmp_path):
    sitio = SitioFalso()
    for id_ in (101, 102, 103, 104):
        sitio.agregar(id_, 10 * id_)
    # La página real envuelve el título en un enlace de descarga: esa URL existe en el HTML.
    assert "/torrents/download/id/101.html" in _pagina_lanzamiento(101, 5)
    # Y un listado hostil con un enlace de descarga dentro de una celda tampoco la provoca.
    pedir_original = sitio.pedir

    def pedir_hostil(url, datos=None):
        estado, html = pedir_original(url, datos)
        if url.endswith("/search.html"):
            html = html.replace("</td></tr></table>", '<a href="/torrents/download/id/999.html">x</a></td></tr></table>')
        return estado, html

    almacen = mt.Almacen(tmp_path / "metal_tracker.json")
    mt.recolectar(almacen, 2, pedir=pedir_hostil, dormir=sitio.reloj.dormir, ahora=lambda: AHORA)
    mt.recolectar(almacen, 2, pedir=pedir_hostil, dormir=sitio.reloj.dormir, ahora=lambda: AHORA + timedelta(days=1))
    assert len(sitio.urls) > 8
    assert not [url for url in sitio.urls if "/download/" in url]
    assert all(url.startswith("https://en.metal-tracker.com/") for url in sitio.urls)


@pytest.mark.parametrize("url", [
    "https://en.metal-tracker.com/torrents/download/id/1.html",
    "https://en.metal-tracker.com/torrents/downloaded/id/1.html",
    "https://en.metal-tracker.com/user/login.html",
    "https://en.metal-tracker.com/torrents/1.html?x=1",
    "http://en.metal-tracker.com/torrents/1.html",
    "https://otro-sitio.example/torrents/1.html",
])
def test_la_guarda_rechaza_urls_de_descarga_y_ajenas(url):
    with pytest.raises(ValueError):
        mt.validar_url(url)


@pytest.mark.parametrize("url", [
    "https://en.metal-tracker.com/torrents/search.html",
    "https://en.metal-tracker.com/torrents/top.html",
    "https://en.metal-tracker.com/torrents/370492.html",
])
def test_la_guarda_deja_pasar_solo_las_paginas_de_metadatos(url):
    mt.validar_url(url)


def test_espera_al_menos_3_segundos_entre_peticiones(tmp_path):
    sitio = SitioFalso()
    for id_ in range(101, 107):
        sitio.agregar(id_, id_)
    assert mt.ESPERA_MIN_S >= 3.0
    for ahora, esperadas in ((AHORA, 8), (AHORA + timedelta(days=1), 8)):  # la 2.ª corrida es de refrescos
        sitio.peticiones.clear()
        _recolectar(tmp_path, sitio, paginas=2, ahora=ahora)
        tiempos = [t for t, _, _ in sitio.peticiones]
        assert len(tiempos) == esperadas
        # Entre dos peticiones cualesquiera (listado -> lanzamiento, lanzamiento -> lanzamiento, listado ->
        # listado) pasan al menos 3 s; el reloj solo avanza con `dormir`.
        assert min(b - a for a, b in zip(tiempos, tiempos[1:])) >= mt.ESPERA_MIN_S


@pytest.mark.parametrize("codigo", [429, 503])
def test_se_detiene_en_429_y_503_y_conserva_lo_ya_recolectado(tmp_path, codigo):
    sitio = SitioFalso()
    for id_ in (101, 102, 103):
        sitio.agregar(id_, 10)
    sitio.forzar = {3: codigo}  # listado ok, 103 ok, el siguiente se rechaza
    almacen = mt.Almacen(tmp_path / "metal_tracker.json")
    with pytest.raises(mt.ErrorSitio) as error:
        mt.recolectar(almacen, 1, pedir=sitio.pedir, dormir=sitio.reloj.dormir, ahora=lambda: AHORA)
    assert str(codigo) in str(error.value)
    assert "más tarde" in str(error.value)  # dice qué hacer, no solo el código
    assert len(sitio.peticiones) == 3  # no reintenta ni pide más
    # Lo del primer lanzamiento ya estaba bajado: queda guardado en disco.
    assert list(mt.Almacen(tmp_path / "metal_tracker.json").lanzamientos) == ["103"]


def test_se_detiene_en_429_desde_la_primera_peticion(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(101, 10)
    sitio.forzar = {1: 429}
    with pytest.raises(mt.ErrorSitio):
        _recolectar(tmp_path, sitio)
    assert len(sitio.peticiones) == 1


def test_otros_errores_http_tambien_cortan_pero_un_404_solo_omite(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(101, 10)
    sitio.agregar(102, 10)
    sitio.agregar(103, 10)
    sitio.lanzamientos.pop(102)  # el listado lo menciona, pero la página ya no existe -> 404
    almacen, resumen = _recolectar(tmp_path, sitio)
    assert sorted(almacen.lanzamientos) == ["101", "103"] and resumen["omitidos"] == 1

    sitio2 = SitioFalso()
    sitio2.agregar(201, 10)
    sitio2.forzar = {2: 500}
    with pytest.raises(mt.ErrorSitio):
        _recolectar(tmp_path / "otro", sitio2)


def test_un_id_repetido_entre_paginas_se_pide_una_sola_vez(tmp_path):
    # Mientras se recorre, llegan lanzamientos nuevos y el listado se corre: el mismo id sale en dos páginas.
    sitio = SitioFalso(por_pagina=2)
    sitio.agregar(101, 10)
    sitio.agregar(103, 10)  # el 102 sale en el listado pero su página da 404, así que no se guarda
    pedir_original = sitio.pedir

    def pedir(url, datos=None):
        if url.endswith("/search.html"):
            sitio.peticiones.append((sitio.reloj.t, url, datos))
            pagina = int(datos["SearchTorrentsForm[page]"])
            return 200, _pagina_listado([[103, 102], [102, 101]][pagina])
        return pedir_original(url, datos)

    almacen = mt.Almacen(tmp_path / "metal_tracker.json")
    mt.recolectar(almacen, 2, pedir=pedir, dormir=sitio.reloj.dormir, ahora=lambda: AHORA)
    assert sitio.urls.count("https://en.metal-tracker.com/torrents/102.html") == 1
    assert sorted(almacen.lanzamientos) == ["101", "103"]


def test_si_el_sitio_cambia_de_estructura_corta_en_vez_de_guardar_basura(tmp_path):
    sitio = SitioFalso(por_pagina=5)
    for id_ in range(101, 106):
        sitio.agregar(id_, 10)
    sitio.html_roto = {101, 102, 103, 104, 105}
    with pytest.raises(mt.ErrorSitio) as error:
        _recolectar(tmp_path, sitio)
    assert "estructura" in str(error.value)
    assert len(sitio.peticiones) == 1 + mt.FALLOS_SEGUIDOS_MAX  # corta al tercer fallo seguido
    assert mt.Almacen(tmp_path / "metal_tracker.json").lanzamientos == {}

    # Un fallo suelto no corta la corrida.
    sitio.html_roto = {102}
    almacen, resumen = _recolectar(tmp_path / "ok", sitio)
    assert sorted(almacen.lanzamientos) == ["101", "103", "104", "105"] and resumen["omitidos"] == 1


def test_un_listado_vacio_en_la_primera_pagina_es_error_del_sitio(tmp_path):
    sitio = SitioFalso()  # sin lanzamientos
    with pytest.raises(mt.ErrorSitio):
        _recolectar(tmp_path, sitio)


def test_tope_de_paginas_y_de_peticiones(tmp_path):
    sitio = SitioFalso(por_pagina=2)
    for id_ in range(101, 131):
        sitio.agregar(id_, 10)
    _, resumen = _recolectar(tmp_path, sitio, paginas=2)
    listados = [d for _, u, d in sitio.peticiones if u.endswith("search.html")]
    assert [d["SearchTorrentsForm[page]"] for d in listados] == ["0", "1"]  # 2 páginas pedidas, ni una más
    assert resumen["paginas"] == 2 and resumen["nuevos"] == 4

    with pytest.raises(ValueError):
        _recolectar(tmp_path / "x", sitio, paginas=mt.MAX_PAGINAS + 1)
    with pytest.raises(ValueError):
        _recolectar(tmp_path / "y", sitio, paginas=0)

    # Tope de peticiones: listado 0, dos lanzamientos, listado 1 -> 4 y se detiene sin error, con lo ya bajado guardado.
    sitio.peticiones.clear()
    almacen, resumen = _recolectar(tmp_path / "z", sitio, paginas=5, max_peticiones=4)
    assert len(sitio.peticiones) == 4 and resumen["limite_alcanzado"] is True
    assert len(almacen.lanzamientos) == 2
    assert len(mt.Almacen(tmp_path / "z" / "metal_tracker.json").lanzamientos) == 2


def test_fuente_charts_pide_una_sola_pagina_por_get(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(101, 10)
    pedir_original = sitio.pedir

    def pedir(url, datos=None):
        if url.endswith("/torrents/top.html"):
            sitio.peticiones.append((sitio.reloj.t, url, datos))
            return 200, _pagina_listado([101])
        return pedir_original(url, datos)

    almacen = mt.Almacen(tmp_path / "metal_tracker.json")
    mt.recolectar(almacen, 5, pedir=pedir, dormir=sitio.reloj.dormir, ahora=lambda: AHORA, fuente="charts")
    assert sitio.urls[0] == "https://en.metal-tracker.com/torrents/top.html" and sitio.peticiones[0][2] is None
    assert sitio.urls.count("https://en.metal-tracker.com/torrents/top.html") == 1  # los charts no se paginan
    assert list(almacen.lanzamientos) == ["101"]


# --- tendencias y países ----------------------------------------------------------------------------

def _historial(*pares):
    """pares de (días atrás, descargas) relativos a AHORA."""
    return [(AHORA - timedelta(days=dias), n) for dias, n in pares]


def test_tendencias_ordena_por_ganancia_diaria_y_no_por_total(tmp_path):
    almacen = _almacen_con(
        tmp_path,
        # A: 100 -> 400 en 3 días = 100 por día.
        _entrada(1, "Alfa", historial=_historial((3, 100), (0, 400)), descargas=400),
        # B: una sola foto, 300 descargas en 1,5 días desde que se agregó = 200 por día.
        _entrada(2, "Beta", agregado=AHORA - timedelta(days=1.5), historial=_historial((0, 300)), descargas=300),
        # C: 50 -> 80 en 1 día = 30 por día.
        _entrada(3, "Gamma", historial=_historial((1, 50), (0, 80)), descargas=80),
        # D: enorme en total (5000) pero casi no crece: 10 por día. No debe ganar por tamaño.
        _entrada(4, "Delta", historial=_historial((3, 5000), (0, 5030)), descargas=5030),
        # E: mil descargas, pero se agregó hace 100 días y la última foto es vieja: fuera de la ventana.
        _entrada(5, "Epsilon", agregado=AHORA - timedelta(days=100), historial=_historial((90, 1000)), descargas=1000),
        # F: tuvo fotos, pero ninguna dentro de los últimos 7 días: no hay cómo saber si hoy crece.
        _entrada(6, "Zeta", historial=_historial((20, 10), (15, 900)), descargas=900),
    )
    ranking = mt.tendencias(almacen, 7, ahora=AHORA)
    assert [r["banda"] for r in ranking] == ["Beta", "Alfa", "Gamma", "Delta"]
    assert [round(r["por_dia"]) for r in ranking] == [200, 100, 30, 10]
    assert [r["metodo"] for r in ranking] == ["desde_agregado", "crecimiento", "crecimiento", "crecimiento"]
    assert [r["banda"] for r in mt.tendencias(almacen, 7, limite=2, ahora=AHORA)] == ["Beta", "Alfa"]


def test_tendencias_mide_el_crecimiento_dentro_de_la_ventana_pedida(tmp_path):
    almacen = _almacen_con(
        tmp_path,
        _entrada(1, "Alfa", historial=_historial((10, 0), (4, 400), (1, 430), (0, 490)), descargas=490),
    )
    por_dia = lambda dias: mt.tendencias(almacen, dias, ahora=AHORA)[0]["por_dia"]  # noqa: E731
    assert por_dia(7) == pytest.approx(90 / 4)    # base: la primera foto dentro de 7 días (hace 4)
    assert por_dia(2) == pytest.approx(60 / 1)    # base: la foto de hace 1 día
    assert por_dia(20) == pytest.approx(490 / 10)  # ventana larga: desde la primera foto
    # Con una sola foto dentro de la ventana se apoya en la anterior, aunque quede fuera.
    assert por_dia(0.5) == pytest.approx(60 / 1)


def test_tendencias_filtra_por_pais_y_por_estilo(tmp_path):
    almacen = _almacen_con(
        tmp_path,
        _entrada(1, "Alfa", pais="Sweden", estilo="Death Metal", historial=_historial((2, 0), (0, 200)), descargas=200),
        _entrada(2, "Beta", pais="Germany", estilo="Black Metal", historial=_historial((2, 0), (0, 400)), descargas=400),
        _entrada(3, "Gamma", pais="Sweden", estilo="Doom Metal", estilos_extra=["Death Metal"],
                 historial=_historial((2, 0), (0, 100)), descargas=100),
        _entrada(4, "Delta", pais="Sweden", estilo="Melodic Death Metal", historial=_historial((2, 0), (0, 50)), descargas=50),
    )
    nombres = lambda **filtros: [r["banda"] for r in mt.tendencias(almacen, 7, ahora=AHORA, **filtros)]  # noqa: E731
    assert nombres() == ["Beta", "Alfa", "Gamma", "Delta"]
    assert nombres(pais="sweden") == ["Alfa", "Gamma", "Delta"]
    assert nombres(pais="Alemania") == ["Beta"]  # el nombre en español resuelve al mismo país
    assert nombres(pais="Francia") == []
    assert nombres(estilo="death metal") == ["Alfa", "Gamma", "Delta"]  # estilo principal o adicional, sin mayúsculas
    assert nombres(pais="Sweden", estilo="black") == []


def test_por_pais_cuenta_lanzamientos_nuevos_y_suma_descargas(tmp_path):
    almacen = _almacen_con(
        tmp_path,
        _entrada(1, pais="Sweden", agregado=AHORA - timedelta(days=2), descargas=100),
        _entrada(2, pais="Sweden", agregado=AHORA - timedelta(days=10), descargas=50),
        _entrada(3, pais="Germany", agregado=AHORA - timedelta(days=5), descargas=300),
        _entrada(4, pais="Germany", agregado=AHORA - timedelta(days=60), descargas=9999),  # fuera de 30 días
        _entrada(5, pais="Finland", agregado=AHORA - timedelta(days=1), descargas=10),
    )
    filas = mt.por_pais(almacen, 30, ahora=AHORA)
    assert filas == [
        {"pais": "Germany", "lanzamientos": 1, "descargas": 300},
        {"pais": "Sweden", "lanzamientos": 2, "descargas": 150},
        {"pais": "Finland", "lanzamientos": 1, "descargas": 10},
    ]
    assert [f["pais"] for f in mt.por_pais(almacen, 3, ahora=AHORA)] == ["Sweden", "Finland"]


# --- cliente HTTP real, contra un servidor local ----------------------------------------------------

class _Servidor:
    def __init__(self):
        self.registro = []  # (método, ruta, cabeceras, cuerpo)
        registro = self.registro

        class Manejador(BaseHTTPRequestHandler):
            def _responder(self, metodo, cuerpo=b""):
                registro.append((metodo, self.path, {k.lower(): v for k, v in self.headers.items()}, cuerpo))
                if self.path == "/redirige":
                    self.send_response(302)
                    self.send_header("Location", "/torrents/download/id/1.html")
                    self.end_headers()
                    return
                contenido = "<html>héroe</html>".encode("utf-8")
                self.send_response(200)
                self.send_header("Set-Cookie", "PHPSESSID=abc; path=/")  # como hace el sitio real
                self.send_header("Content-Length", str(len(contenido)))
                self.end_headers()
                self.wfile.write(contenido)

            def do_GET(self):
                self._responder("GET")

            def do_POST(self):
                largo = int(self.headers.get("Content-Length", 0))
                self._responder("POST", self.rfile.read(largo))

            def log_message(self, *args):
                pass

        self.servidor = ThreadingHTTPServer(("127.0.0.1", 0), Manejador)
        self.base = f"http://127.0.0.1:{self.servidor.server_address[1]}"
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()

    def cerrar(self):
        self.servidor.shutdown()
        self.servidor.server_close()


@pytest.fixture
def servidor():
    s = _Servidor()
    yield s
    s.cerrar()


def test_cliente_http_no_envia_cookies_ni_identifica_a_nadie(servidor):
    for _ in range(2):
        estado, html = mt.pedir_http(f"{servidor.base}/ok")
        assert estado == 200 and "héroe" in html  # UTF-8 bien decodificado
    segunda = servidor.registro[1][2]
    assert "cookie" not in segunda  # el sitio puso PHPSESSID y no se devuelve
    agente = segunda["user-agent"]
    assert agente.startswith("Mozilla/5.0") and "@" not in agente and "python" not in agente.lower()
    assert "authorization" not in segunda and "referer" not in segunda


def test_cliente_http_no_sigue_redirecciones(servidor):
    estado, _ = mt.pedir_http(f"{servidor.base}/redirige")
    assert estado == 302
    assert [ruta for _, ruta, _, _ in servidor.registro] == ["/redirige"]  # nunca llegó a la URL de descarga


def test_cliente_http_envia_formulario_por_post(servidor):
    estado, _ = mt.pedir_http(f"{servidor.base}/torrents/search.html", {"SearchTorrentsForm[page]": "3"})
    metodo, _, cabeceras, cuerpo = servidor.registro[0]
    assert (estado, metodo) == (200, "POST")
    assert cuerpo == b"SearchTorrentsForm%5Bpage%5D=3"
    assert cabeceras["content-type"] == "application/x-www-form-urlencoded"


# --- línea de comandos ------------------------------------------------------------------------------

def _cli(*argumentos, sitio=None, ahora=AHORA):
    reloj = sitio.reloj if sitio else Reloj()
    return main(
        ["metal-tracker", *argumentos],
        pedir=sitio.pedir if sitio else None, dormir=reloj.dormir, ahora=lambda: ahora,
    )


def test_cli_recolectar_sale_con_0_y_cuenta_lo_recolectado(tmp_path, capsys):
    sitio = SitioFalso()
    sitio.agregar(101, 10, titulo="Eleine - Uno")
    sitio.agregar(102, 20, titulo="Eleine - Dos")
    ruta = tmp_path / "datos" / "mt.json"
    assert _cli("recolectar", "--paginas", "1", "--almacen", str(ruta), sitio=sitio) == 0
    salida = capsys.readouterr().out
    assert "2 nuevos" in salida
    assert sorted(json.loads(ruta.read_text(encoding="utf-8"))["lanzamientos"]) == ["101", "102"]


@pytest.mark.parametrize("codigo", [429, 503])
def test_cli_sale_con_1_y_mensaje_en_espanol_si_el_sitio_rechaza(tmp_path, capsys, codigo):
    sitio = SitioFalso()
    sitio.agregar(101, 10)
    sitio.forzar = {1: codigo}
    assert _cli("recolectar", "--almacen", str(tmp_path / "mt.json"), sitio=sitio) == 1
    capturado = capsys.readouterr()
    assert str(codigo) in capturado.err and "metal-tracker" in capturado.err
    assert "Traceback" not in capturado.err


def test_cli_sale_con_1_si_no_hay_red(tmp_path, capsys):
    def sin_red(url, datos=None):
        raise mt.ErrorSitio("No se pudo conectar con metal-tracker: sin red")

    reloj = Reloj()
    codigo = main(["metal-tracker", "recolectar", "--almacen", str(tmp_path / "mt.json")],
                  pedir=sin_red, dormir=reloj.dormir, ahora=lambda: AHORA)
    assert codigo == 1 and "sin red" in capsys.readouterr().err


def test_cli_tendencias_y_paises_imprimen_tablas(tmp_path, capsys):
    almacen = _almacen_con(
        tmp_path,
        _entrada(1, "Alfa", pais="Sweden", historial=_historial((3, 100), (0, 400)), descargas=400),
        _entrada(2, "Beta", pais="Germany", historial=_historial((3, 0), (0, 900)), descargas=900),
    )
    base = ["--almacen", str(almacen.ruta)]
    assert _cli("tendencias", "--dias", "7", "--limite", "5", *base) == 0
    salida = capsys.readouterr().out
    assert salida.index("Beta") < salida.index("Alfa")  # 300/día antes que 100/día

    assert _cli("tendencias", "--pais", "Sweden", *base) == 0
    salida = capsys.readouterr().out
    assert "Alfa" in salida and "Beta" not in salida

    assert _cli("paises", "--dias", "30", *base) == 0
    salida = capsys.readouterr().out
    assert salida.index("Germany") < salida.index("Sweden")  # más descargas primero


def test_cli_tendencias_sin_datos_avisa_y_no_falla(tmp_path, capsys):
    assert _cli("tendencias", "--almacen", str(tmp_path / "no_existe.json")) == 0
    assert "recolectar" in capsys.readouterr().out


def test_cli_rechaza_paginas_fuera_de_rango_sin_pedir_nada(tmp_path):
    sitio = SitioFalso()
    sitio.agregar(101, 10)
    with pytest.raises(SystemExit) as salida:
        _cli("recolectar", "--paginas", str(mt.MAX_PAGINAS + 1), "--almacen", str(tmp_path / "mt.json"), sitio=sitio)
    assert salida.value.code == 2 and sitio.peticiones == []


def test_almacen_corrupto_da_error_claro_en_la_cli(tmp_path, capsys):
    ruta = tmp_path / "mt.json"
    ruta.write_text("{esto no es json", encoding="utf-8")
    assert _cli("tendencias", "--almacen", str(ruta)) == 1
    assert "mt.json" in capsys.readouterr().err


def test_guardado_atomico_no_deja_temporales_ni_pisa_el_archivo_si_falla(tmp_path):
    almacen = _almacen_con(tmp_path, _entrada(1, descargas=5))
    antes = almacen.ruta.read_text(encoding="utf-8")
    almacen.lanzamientos["2"] = {"imposible": object()}  # no serializable: el guardado revienta a la mitad
    with pytest.raises(TypeError):
        almacen.guardar()
    assert almacen.ruta.read_text(encoding="utf-8") == antes  # el archivo anterior quedó entero
    assert [p.name for p in tmp_path.iterdir()] == ["metal_tracker.json"]  # y sin restos .tmp
