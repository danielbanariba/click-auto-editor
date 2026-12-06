import contextlib
import errno
import fcntl
import http.client
import io
import json
import multiprocessing
import os
import select
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import parse_qs, quote, urlparse

import httplib2
import playwright.sync_api as playwright_api
import requests
from google.auth.exceptions import RefreshError, TransportError
from google.oauth2.credentials import Credentials
from google_auth_httplib2 import AuthorizedHttp
from googleapiclient.discovery import build_from_document
from googleapiclient.errors import HttpError
from PIL import Image

import censura_portadas as cp
import config
import pipeline_agente as pa
import registro_publicados as rp
import subir_video.authenticate as auth
from fuentes import metal_tracker as fuente_mt
from fuentes import torrent as fuente_torrent
from senales import metal_tracker as senal_mt
from tests.test_censura_portadas import OllamaFalso, RespuestaFalsa, respuesta_con

TZ = timezone(timedelta(hours=-6))
# Antes de que los tests la reemplacen por un falso: la prueba de verdad la busca en /proc.
ANALISIS_EN_CURSO_REAL = pa.analisis_en_curso
NARRACION_EN_CURSO_REAL = pa.narracion_en_curso
HAY_FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


def momento(texto):
    return datetime.fromisoformat(texto).replace(tzinfo=TZ)


class TestHorarios(unittest.TestCase):
    def test_salta_horas_ocupadas_y_nunca_devuelve_una_hora_pasada(self):
        ocupadas = pa.horas_ocupadas([momento("2026-11-01 10:15"), momento("2026-11-01 11:00")])
        hora = pa.siguiente_hora_libre(momento("2026-11-01 09:30"), ocupadas)
        self.assertEqual(hora, momento("2026-11-01 12:00"))

    def test_dia_con_24_videos_pasa_al_dia_siguiente(self):
        dia = momento("2026-11-01 00:00")
        ocupadas = pa.horas_ocupadas([dia + timedelta(hours=h) for h in range(24)])
        hora = pa.siguiente_hora_libre(dia, ocupadas)
        self.assertEqual(hora, momento("2026-11-02 00:00"))

    def test_con_reclamo_se_programa_dos_anios_despues(self):
        ahora = momento("2026-11-01 13:20")
        self.assertEqual(pa.elegir_fecha(ahora, True, []), momento("2028-11-01 14:00"))

    def test_con_reclamo_sigue_saltando_las_horas_ya_programadas(self):
        ahora = momento("2026-11-01 13:20")
        tomadas = [momento("2028-11-01 14:00"), momento("2028-11-01 15:30")]
        self.assertEqual(pa.elegir_fecha(ahora, True, tomadas), momento("2028-11-01 16:00"))

    def test_sin_reclamo_y_sin_videos_cerca_se_publica_en_el_acto(self):
        ahora = momento("2026-11-01 13:20")
        self.assertEqual(pa.elegir_fecha(ahora, False, []), ahora)
        # A una hora justa de otro video ya alcanza.
        lejanos = [ahora - timedelta(hours=1), ahora + timedelta(hours=1)]
        self.assertEqual(pa.elegir_fecha(ahora, False, lejanos), ahora)

    def test_sin_reclamo_con_un_video_a_menos_de_una_hora_espera_hasta_cumplir_la_hora(self):
        ahora = momento("2026-11-01 13:20")
        publicado_hace_20_min = ahora - timedelta(minutes=20)
        self.assertEqual(
            pa.elegir_fecha(ahora, False, [publicado_hace_20_min]), momento("2026-11-01 14:00")
        )
        programado_en_30_min = ahora + timedelta(minutes=30)
        self.assertEqual(
            pa.elegir_fecha(ahora, False, [programado_en_30_min]), momento("2026-11-01 14:50")
        )

    def test_sin_reclamo_encadena_videos_que_se_solapan_hasta_dejar_una_hora_libre(self):
        # Esperar a que pase el publicado deja el momento a menos de una hora del programado.
        ahora = momento("2026-11-01 13:20")
        tomados = [ahora - timedelta(minutes=10), ahora + timedelta(minutes=50)]
        self.assertEqual(pa.elegir_fecha(ahora, False, tomados), momento("2026-11-01 15:10"))

    def test_sin_reclamo_nunca_programa_con_menos_de_dos_minutos_de_anticipacion(self):
        ahora = momento("2026-11-01 13:20")
        casi_listo = ahora - timedelta(minutes=59, seconds=30)
        self.assertEqual(pa.elegir_fecha(ahora, False, [casi_listo]), momento("2026-11-01 13:22"))

    def test_sin_reclamo_no_sale_antes_del_dia_desde_el_que_se_publica(self):
        ahora = momento("2026-11-16 18:00")
        desde = momento("2027-01-06 00:00")
        self.assertEqual(pa.elegir_fecha(ahora, False, [], publicar_desde=desde), desde)

    def test_desde_ese_dia_los_videos_siguen_a_una_hora_uno_de_otro(self):
        ahora = momento("2026-11-16 18:00")
        desde = momento("2027-01-06 00:00")
        tomados = [desde, desde + timedelta(minutes=40)]
        self.assertEqual(
            pa.elegir_fecha(ahora, False, tomados, publicar_desde=desde), momento("2027-01-06 01:40")
        )

    def test_pasado_ese_dia_se_vuelve_a_publicar_en_el_acto(self):
        ahora = momento("2027-01-10 18:00")
        desde = momento("2027-01-06 00:00")
        self.assertEqual(pa.elegir_fecha(ahora, False, [], publicar_desde=desde), ahora)

    def test_dos_anios_desde_29_de_febrero(self):
        self.assertEqual(
            pa.sumar_dos_anios(momento("2028-02-29 10:00")), momento("2030-02-28 10:00")
        )


class TestStatusProgramado(unittest.TestCase):
    def test_conserva_campos_editables_y_descarta_los_de_solo_lectura(self):
        actual = {
            "uploadStatus": "processed",
            "privacyStatus": "private",
            "license": "youtube",
            "embeddable": True,
            "publicStatsViewable": False,
            "madeForKids": False,
        }
        publica = momento("2026-11-02 08:00")
        self.assertEqual(
            pa.armar_status_programado(actual, publica),
            {
                "license": "youtube",
                "embeddable": True,
                "publicStatsViewable": False,
                "privacyStatus": "private",
                "publishAt": "2026-11-02T08:00:00-06:00",
            },
        )


class TestClasificarReclamo(unittest.TestCase):
    def test_pagina_sin_senal_clara_nunca_cuenta_como_sin_reclamo(self):
        self.assertEqual(pa.clasificar_reclamo(0, "Cargando...", True), "desconocido")
        self.assertEqual(
            pa.clasificar_reclamo(0, "No se encontraron problemas", False), "desconocido"
        )
        self.assertEqual(pa.clasificar_reclamo(2, "", True), "con_reclamo")
        self.assertEqual(
            pa.clasificar_reclamo(0, "No se encontraron problemas", True), "sin_reclamo"
        )


# Texto real de Studio (cuenta en español de España) con la sesión ya iniciada.
PAGINA_SIN_RECLAMOS = (
    "Resumen de reclamaciones\n¿Qué ha ocurrido?\n"
    "No se han encontrado reclamaciones en este vídeo\nNo afecta a la cobertura del vídeo\n"
    "No afecta a los ingresos\nEste vídeo genera ingresos según tu configuración\n"
    "Reclamación\nTipo\n"
    "No se ha encontrado contenido protegido por derechos de autor en tu vídeo."
)


class TestReclamoEnStudioActual(unittest.TestCase):
    def test_studio_actual_sin_reclamaciones_cuenta_como_sin_reclamo(self):
        self.assertEqual(pa.clasificar_reclamo(0, PAGINA_SIN_RECLAMOS, True), "sin_reclamo")

    def test_studio_redirige_copyright_a_claims_y_no_es_una_pagina_de_otro_video(self):
        for url in ("https://studio.youtube.com/video/V1/copyright", "https://studio.youtube.com/video/V1/claims"):
            self.assertTrue(pa.es_pagina_de_reclamos(url, "V1"), url)
        self.assertFalse(pa.es_pagina_de_reclamos("https://studio.youtube.com/video/V2/claims", "V1"))
        self.assertFalse(pa.es_pagina_de_reclamos("https://accounts.google.com/v3/signin", "V1"))


class TestReclamoQueSeContradice(unittest.TestCase):
    def test_texto_de_sin_reclamos_junto_a_texto_de_reclamo_no_cuenta_como_sin_reclamo(self):
        # Un video con reclamo que se publica pierde ingresos y no se puede deshacer:
        # ante textos que se contradicen se pregunta al usuario.
        contradictoria = PAGINA_SIN_RECLAMOS + "\nSe ha encontrado contenido protegido por derechos de autor"
        self.assertEqual(pa.clasificar_reclamo(0, contradictoria, True), "desconocido")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def crear_album(carpeta, pista_s, video_s, audio="tono", tamanio="320x180"):
    carpeta.mkdir(parents=True)
    ffmpeg("-f", "lavfi", "-i", f"sine=frequency=440:duration={pista_s}", str(carpeta / "01. pista.flac"))
    entradas = ["-f", "lavfi", "-i", f"color=c=blue:s={tamanio}:d={video_s}"]
    if audio == "tono":
        entradas += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={video_s}"]
    elif audio == "mudo":
        entradas += ["-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={video_s}"]
    ffmpeg(*entradas, "-shortest", "-c:v", "libx264", "-c:a", "aac", str(carpeta / f"{carpeta.name}.mp4"))
    return carpeta


PNG_1X1 = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class TestEsperarMiniaturas(unittest.TestCase):
    """Con Chromium real: YouTube pone la URL de cada miniatura después de mostrar los resultados."""

    def capturar_con(self, html, timeout_ms):
        try:
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("sin Playwright")
        with sync_playwright() as playwright:
            try:
                navegador = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                self.skipTest(f"sin Chromium: {exc}")
            try:
                pagina = navegador.new_page()
                pagina.set_content(html)
                listo = pa.esperar_miniaturas(pagina, timeout_ms=timeout_ms)
                cargada = pagina.evaluate(
                    "() => { const i = document.getElementById('m');"
                    " return i.complete && i.naturalWidth > 0; }"
                )
            finally:
                navegador.close()
        return listo, cargada

    def test_espera_a_que_cargue_una_miniatura_que_llega_tarde(self):
        html = (
            '<img id="m" style="width:240px;height:135px">'
            f"<script>setTimeout(() => {{ document.getElementById('m').src = '{PNG_1X1}'; }}, 800);</script>"
        )
        listo, cargada = self.capturar_con(html, timeout_ms=5000)
        self.assertTrue(listo)
        self.assertTrue(cargada)

    def test_si_una_miniatura_nunca_carga_sigue_sin_fallar(self):
        listo, cargada = self.capturar_con('<img id="m" style="width:240px;height:135px">', timeout_ms=500)
        self.assertFalse(listo)
        self.assertFalse(cargada)


@unittest.skipUnless(HAY_FFMPEG, "requiere ffmpeg y ffprobe")
class TestVerificar(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.busqueda = mock.Mock(return_value=(None, "Banda - Album (Full Album)", []))
        self.parches = [
            mock.patch.object(pa, "DIR_CAPTURAS", self.tmp / "capturas"),
            # La búsqueda real abre un navegador y sale a internet.
            mock.patch.object(pa, "capturar_busqueda", self.busqueda),
        ]
        for parche in self.parches:
            parche.start()

    def tearDown(self):
        for parche in self.parches:
            parche.stop()
        shutil.rmtree(self.tmp)

    def fallidos(self, resultado):
        return {c["nombre"] for c in resultado["checks"] if not c["ok"]}

    def test_video_correcto_pasa_y_genera_captura(self):
        carpeta = crear_album(self.tmp / "Banda - Album", pista_s=4, video_s=5)
        resultado = pa.verificar(carpeta, ancho=320, alto=180, intro=1.0)
        self.assertTrue(resultado["ok"], resultado["resumen"])
        self.assertEqual(self.fallidos(resultado), set())
        self.assertTrue(Path(resultado["captura"]).exists())
        self.assertIn("Banda - Album", resultado["resumen"])

    def test_devuelve_la_captura_de_la_busqueda_del_album(self):
        carpeta = crear_album(self.tmp / "Banda - Album", pista_s=4, video_s=5)
        captura = self.tmp / "capturas" / "busqueda.png"
        self.busqueda.return_value = (captura, "Banda - Album (Full Album)", [])

        resultado = pa.verificar(carpeta, ancho=320, alto=180, intro=1.0)

        self.assertEqual(Path(self.busqueda.call_args.args[0]), Path(carpeta))
        self.assertEqual(resultado["captura_busqueda"], str(captura))
        self.assertEqual(resultado["busqueda"], "Banda - Album (Full Album)")

    def test_verificar_pide_la_busqueda_sin_leer_ni_bajar_los_resultados(self):
        # Defecto: `verificar` tira los resultados, pero `capturar_busqueda` los leía, bajaba la página y los
        # leía otra vez: segundos extra (hasta ~15 s) en cada verificación posterior al render para nada.
        carpeta = crear_album(self.tmp / "Banda - Album", pista_s=4, video_s=5)

        pa.verificar(carpeta, ancho=320, alto=180, intro=1.0)

        self.assertIs(self.busqueda.call_args.kwargs.get("con_resultados"), False)

    def test_video_mudo_falla(self):
        carpeta = crear_album(self.tmp / "Mudo", pista_s=4, video_s=5, audio="mudo")
        resultado = pa.verificar(carpeta, ancho=320, alto=180, intro=1.0)
        self.assertFalse(resultado["ok"])
        self.assertEqual(self.fallidos(resultado), {"no_silencio"})

    def test_video_sin_pista_de_audio_falla(self):
        carpeta = crear_album(self.tmp / "SinAudio", pista_s=4, video_s=5, audio=None)
        resultado = pa.verificar(carpeta, ancho=320, alto=180, intro=1.0)
        self.assertFalse(resultado["ok"])
        self.assertIn("tiene_audio", self.fallidos(resultado))

    def test_duracion_y_resolucion_distintas_fallan(self):
        carpeta = crear_album(self.tmp / "Corto", pista_s=4, video_s=10)
        resultado = pa.verificar(carpeta, ancho=3840, alto=2160, intro=1.0)
        self.assertFalse(resultado["ok"])
        self.assertEqual(self.fallidos(resultado), {"duracion", "resolucion"})

    def test_captura_sale_de_la_mitad_del_video(self):
        from PIL import Image

        carpeta = self.tmp / "Largo"
        carpeta.mkdir()
        tramos = "".join(
            f"color=c={color}:s=320x180:r=5:d={segundos}[{nombre}];"
            for nombre, color, segundos in (("a", "red", 90), ("b", "lime", 20), ("c", "blue", 90))
        )
        ffmpeg(
            "-filter_complex", f"{tramos}[a][b][c]concat=n=3:v=1:a=0[v]",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=200",
            "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "aac", str(carpeta / "Largo.mp4"),
        )
        resultado = pa.verificar(carpeta, ancho=320, alto=180, intro=1.0)
        rojo, verde, azul = Image.open(resultado["captura"]).convert("RGB").getpixel((640, 360))
        self.assertGreater(verde, 150, (rojo, verde, azul))
        self.assertLess(rojo, 100, (rojo, verde, azul))


class TestOrigenes(unittest.TestCase):
    """El render toma álbumes de 01_limpieza, Album/ y EP/, en ese orden."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.cola, self.album, self.ep = (self.tmp / n for n in ("cola", "Album", "EP"))
        for carpeta in (self.cola, self.album, self.ep):
            carpeta.mkdir()
        parches = [
            mock.patch.object(pa, "DIRS_ORIGEN_RENDER", (self.cola, self.album, self.ep)),
            mock.patch.object(pa, "DIR_RENDERIZANDO", self.tmp / "Renderizando"),
            mock.patch.object(pa, "DIR_ERROR404", self.tmp / "Error404"),
            mock.patch.object(pa, "RENDER_SSD_DIR", Path("/")),
            # renderizar borra lo que hay ahí: nunca el temporal de un render real.
            mock.patch.object(pa, "SSD_TEMP_DIR", self.tmp / "temp_render"),
            mock.patch.object(pa, "MIN_FREE_SPACE_GB", 0),
            mock.patch.object(pa, "render_en_curso", return_value=False),
            mock.patch.object(pa, "analisis_en_curso", return_value=False),
            mock.patch.object(pa, "narracion_en_curso", return_value=False),
            # Nunca la GPU real: el modelo falso entra entero.
            mock.patch.object(pa, "vram_libre_mib", return_value=24_000),
            mock.patch.object(pa, "uso_gpu_pct", return_value=(0, 0)),
            mock.patch.object(pa, "programas_pesados_en_gpu", return_value=[]),
            mock.patch.object(pa, "REGISTRO_PUBLICADOS", self.tmp / "ya_publicados.tsv"),
            mock.patch.object(pa, "DIR_YA_PUBLICADOS", self.tmp / "Ya publicados"),
            mock.patch.object(pa, "DIR_YA_EN_YOUTUBE", self.tmp / "Ya en YouTube"),
            # Nunca la lista ni la carpeta reales: la lista del repo podría apartar un álbum de prueba.
            mock.patch.object(pa, "LISTA_NEGRA_BANDAS", self.tmp / "lista_negra_bandas.txt"),
            mock.patch.object(pa, "DIR_LISTA_NEGRA_BANDAS", self.tmp / "Lista negra"),
            # Nunca el turno, el registro de turnos ni las descargas reales: `buscar` los lee y
            # escribe en cada llamada.
            mock.patch.object(pa, "DIR_AGENTE", self.tmp / "agente"),
            mock.patch.object(pa, "RUTA_POPULARIDAD_BANDAS", self.tmp / "senales" / "popularidad_bandas.json"),
            # `buscar` pide estrenos a metal-tracker en su tercer turno: ninguna prueba sale a la red.
            # Las que ofrecen un estreno lo reemplazan por un falso (TestTercerTurnoMetalTracker).
            mock.patch.object(fuente_mt, "siguiente_candidato", side_effect=AssertionError("pidió metal-tracker")),
        ]
        for parche in parches:
            parche.start()
            self.addCleanup(parche.stop)

    def lista_negra(self, *bandas):
        """Escribe la lista negra de bandas de la prueba, con su encabezado."""
        pa.LISTA_NEGRA_BANDAS.write_text("# bandas\n" + "\n".join(bandas) + "\n", encoding="utf-8")

    def renderizar(self, carpeta=None):
        """Corre renderizar con un render falso; devuelve el resultado y los álbumes renderizados."""
        renderizados = []

        def render_falso(comando, **kwargs):
            origen = Path(comando[-1])
            renderizados.append(origen)
            destino = self.tmp / "Renderizando" / origen.name
            destino.mkdir(parents=True)
            (destino / f"{origen.name}.mp4").write_bytes(b"video")
            shutil.rmtree(origen)

        uploader = SimpleNamespace(encontrar_video=lambda c: next(c.glob("*.mp4"), None))
        with mock.patch.object(pa.subprocess, "run", side_effect=render_falso), mock.patch.object(
            pa, "uploader_real", return_value=uploader
        ):
            return pa.renderizar(carpeta), renderizados

    def test_siguiente_album_sigue_el_orden_de_las_carpetas_y_los_mas_nuevos_primero(self):
        for nombre in ("Banda B - Viejo (2019)", "Banda A - Nuevo (2021)", "Banda C - Sin anio"):
            (self.album / nombre).mkdir()
        (self.ep / "Banda Z - Corto (2025) [EP]").mkdir()
        (self.album / "notas.txt").write_text("no es un álbum", encoding="utf-8")

        self.assertEqual(pa.siguiente_album(), self.album / "Banda A - Nuevo (2021)")
        (self.cola / "Banda Q - A mano (2001)").mkdir()
        self.assertEqual(pa.siguiente_album(), self.cola / "Banda Q - A mano (2001)")

    def test_sin_albumes_en_ninguna_carpeta_no_hay_siguiente(self):
        self.assertIsNone(pa.siguiente_album())
        self.assertEqual(pa.renderizar()["motivo"], "sin_albumes")

    def test_renderizar_borra_lo_que_dejan_los_renders_y_conserva_los_videos_rescatados(self):
        temporal = self.tmp / "temp_render"
        cortado = temporal / "Banda V - Cortado (2010)"
        cortado.mkdir(parents=True)
        (cortado / "01 - Tema.mp3").write_bytes(b"audio")
        (temporal / "suelto.tmp").write_bytes(b"x")
        rescatado = temporal / pa.CARPETA_RESCATE_RENDER / "Banda R - Rescatado (2011).mp4"
        rescatado.parent.mkdir()
        rescatado.write_bytes(b"video")
        album = self.album / "Banda A - Largo (2024)"
        album.mkdir()
        al_lanzar = []

        def render_sin_espacio(comando, **kwargs):
            al_lanzar.append(sorted(p.name for p in temporal.iterdir()))
            # Un render que se queda sin espacio deja su copia y el video a medias.
            copia = temporal / album.name
            copia.mkdir()
            (copia / f"{album.name}__video.mp4").write_bytes(b"medio video")

        with mock.patch.object(pa.subprocess, "run", side_effect=render_sin_espacio):
            resultado = pa.renderizar()

        self.assertEqual(resultado["motivo"], "render_fallido")
        self.assertEqual(al_lanzar, [[pa.CARPETA_RESCATE_RENDER]])
        self.assertEqual([p.name for p in temporal.iterdir()], [pa.CARPETA_RESCATE_RENDER])
        self.assertEqual(rescatado.read_bytes(), b"video")
        self.assertTrue(album.is_dir())

    def test_un_render_lanzado_a_mano_durante_el_del_servicio_conserva_su_temporal(self):
        temporal = self.tmp / "temp_render"
        album = self.album / "Banda A - Largo (2024)"
        album.mkdir()
        a_mano = temporal / "Banda M - A mano (2024)"

        def render_con_otro_a_mano(comando, **kwargs):
            (temporal / album.name).mkdir(parents=True)
            a_mano.mkdir()
            (a_mano / "Banda M - A mano (2024)__video.mp4").write_bytes(b"medio video")

        # Antes del render no corre ninguno; al terminar, sigue corriendo el lanzado a mano.
        with mock.patch.object(pa, "render_en_curso", side_effect=[False, True]), mock.patch.object(
            pa.subprocess, "run", side_effect=render_con_otro_a_mano
        ):
            self.assertEqual(pa.renderizar()["motivo"], "render_fallido")
        self.assertEqual((a_mano / "Banda M - A mano (2024)__video.mp4").read_bytes(), b"medio video")

    def test_con_un_render_corriendo_no_borra_su_temporal(self):
        del_render = self.tmp / "temp_render" / "Banda A - Largo (2024)"
        del_render.mkdir(parents=True)
        (self.album / "Banda B - Siguiente (2024)").mkdir()
        with mock.patch.object(pa, "render_en_curso", return_value=True), mock.patch.object(
            pa.subprocess, "run", side_effect=AssertionError("lanzó un render")
        ):
            self.assertEqual(pa.renderizar()["motivo"], "render_en_curso")
        self.assertTrue(del_render.is_dir())

    def test_renderizar_con_un_nombre_que_no_es_un_album_listado_no_renderiza(self):
        (self.album / "Banda - Disco (2020)").mkdir()
        with mock.patch.object(pa.subprocess, "run", side_effect=AssertionError("lanzó un render")):
            for nombre in ("..", ".", "notas.txt", "Banda - Otro (2020)", "Album/Banda - Disco (2020)",
                           str(self.album / "Banda - Disco (2020)")):
                self.assertEqual(pa.renderizar(nombre)["motivo"], "album_no_encontrado", nombre)

    def test_renderizar_le_pasa_al_render_la_ruta_del_album_de_ep(self):
        nombre = "Banda Z - Corto (2025) [EP]"
        (self.ep / nombre).mkdir()
        comandos = []

        def render_falso(comando, **kwargs):
            comandos.append(comando)
            destino = self.tmp / "Renderizando" / nombre
            destino.mkdir(parents=True)
            (destino / f"{nombre}.mp4").write_bytes(b"video")
            shutil.rmtree(self.ep / nombre)

        uploader = SimpleNamespace(encontrar_video=lambda c: next(c.glob("*.mp4"), None))
        with mock.patch.object(pa.subprocess, "run", side_effect=render_falso), mock.patch.object(
            pa, "uploader_real", return_value=uploader
        ):
            resultado = pa.renderizar()

        self.assertEqual(comandos[0][-2:], ["--test", str(self.ep / nombre)])
        self.assertTrue(resultado["ok"])
        self.assertEqual(resultado["album"], nombre)
        self.assertEqual(resultado["restantes"], 0)

    def test_renderizar_aparta_lo_ya_publicado_y_renderiza_el_siguiente(self):
        # Defecto: se renderiza 12 minutos un álbum que ya está en el canal, o al apartarlo
        # se mete adentro de la carpeta con el mismo nombre que ya estaba en Ya publicados/.
        titulo = "🇺🇸 BANDA A - NUEVO (2021) • [Death Metal] ⟨FULL ALBUM⟩"
        rp.anotar(pa.REGISTRO_PUBLICADOS, [(titulo, "canal", "vid00000001")])
        for nombre in ("Banda A - Nuevo (2021)", "Banda B - Viejo (2019)"):
            (self.album / nombre).mkdir()
        anterior = pa.DIR_YA_PUBLICADOS / "Banda A - Nuevo (2021)"
        anterior.mkdir(parents=True)

        resultado, renderizados = self.renderizar()

        self.assertEqual(renderizados, [self.album / "Banda B - Viejo (2019)"])
        self.assertTrue(resultado["ok"], resultado)
        apartado = pa.DIR_YA_PUBLICADOS / "Banda A - Nuevo (2021)__2"
        self.assertTrue(apartado.is_dir())
        self.assertEqual(list(anterior.iterdir()), [])
        self.assertFalse((self.album / "Banda A - Nuevo (2021)").exists())
        self.assertEqual(resultado["ya_publicados"], [
            {"album": "Banda A - Nuevo (2021)", "origen": "canal", "como": titulo, "destino": str(apartado)},
        ])

    def test_renderizar_con_carpeta_renderiza_aunque_este_en_el_registro(self):
        # Defecto: un álbum pedido a mano con --carpeta se aparta en lugar de renderizarse.
        nombre = "Banda A - Nuevo (2021)"
        rp.anotar(pa.REGISTRO_PUBLICADOS, [(nombre, "eliminar", "")])
        (self.album / nombre).mkdir()

        resultado, renderizados = self.renderizar(nombre)

        self.assertEqual(renderizados, [self.album / nombre])
        self.assertTrue(resultado["ok"], resultado)
        self.assertFalse(pa.DIR_YA_PUBLICADOS.exists())

    def test_si_todo_esta_publicado_lo_aparta_y_no_renderiza(self):
        # Defecto: con todo lo que queda ya publicado, se renderiza igual uno o no se aparta nada
        # y el servicio vuelve a lanzar el render en cada vuelta.
        nombres = ("Banda A - Nuevo (2021)", "Banda B - Viejo (2019)")
        rp.anotar(pa.REGISTRO_PUBLICADOS, [(n, "subir", "") for n in nombres])
        (self.cola / nombres[0]).mkdir()
        (self.ep / nombres[1]).mkdir()

        with mock.patch.object(pa.subprocess, "run", side_effect=AssertionError("lanzó un render")):
            resultado = pa.renderizar()

        self.assertEqual(resultado["motivo"], "sin_albumes")
        self.assertEqual([a["album"] for a in resultado["ya_publicados"]], list(nombres))
        self.assertEqual(pa.listar_carpetas(pa.DIR_YA_PUBLICADOS), sorted(nombres))
        self.assertIsNone(pa.siguiente_album())

    def test_un_album_publicado_que_no_se_puede_apartar_no_se_renderiza_ni_se_copia(self):
        # Defecto: si moverlo falla, se renderiza igual el álbum ya publicado; o el movimiento
        # cae en copiarlo y, cuando el original no se puede borrar, cada vuelta deja otra copia
        # entera en Ya publicados/.
        rp.anotar(pa.REGISTRO_PUBLICADOS, [("Banda A - Nuevo (2021)", "canal", "")])
        for nombre in ("Banda A - Nuevo (2021)", "Banda B - Viejo (2019)"):
            (self.album / nombre).mkdir()
        (self.album / "Banda A - Nuevo (2021)" / "01. pista.flac").write_bytes(b"audio")

        with mock.patch.object(pa.os, "rename", side_effect=PermissionError("sin permiso")):
            resultado, renderizados = self.renderizar()

        self.assertEqual(renderizados, [self.album / "Banda B - Viejo (2019)"])
        self.assertTrue((self.album / "Banda A - Nuevo (2021)" / "01. pista.flac").is_file())
        self.assertEqual(pa.listar_carpetas(pa.DIR_YA_PUBLICADOS), [])
        self.assertEqual(resultado["ya_publicados"], [
            {"album": "Banda A - Nuevo (2021)", "origen": "canal", "como": "Banda A - Nuevo (2021)",
             "error": "sin permiso"},
        ])

    def test_renderizar_aparta_las_bandas_de_la_lista_negra_y_renderiza_el_siguiente(self):
        # Defecto: un álbum de una banda que pidió bajar sus videos se renderiza y se sube, o se
        # aparta bajo la clave de los ya publicados y el servicio no distingue por qué.
        self.lista_negra("Prophecy", "Absurdeity")
        for nombre in ("PROPHECY - Devastated by Mankind (2026) [EP]", "Banda B - Viejo (2019)"):
            (self.album / nombre).mkdir()
        (self.album / "PROPHECY - Devastated by Mankind (2026) [EP]" / "01. pista.flac").write_bytes(b"audio")

        resultado, renderizados = self.renderizar()

        self.assertEqual(renderizados, [self.album / "Banda B - Viejo (2019)"])
        self.assertTrue(resultado["ok"], resultado)
        destino = pa.DIR_LISTA_NEGRA_BANDAS / "PROPHECY - Devastated by Mankind (2026) [EP]"
        self.assertEqual((destino / "01. pista.flac").read_bytes(), b"audio")
        self.assertFalse((self.album / "PROPHECY - Devastated by Mankind (2026) [EP]").exists())
        self.assertEqual(resultado["lista_negra_bandas"], [
            {"album": "PROPHECY - Devastated by Mankind (2026) [EP]", "destino": str(destino)},
        ])
        self.assertEqual(resultado["ya_publicados"], [])

    def test_la_lista_negra_ignora_mayusculas_acentos_anio_y_etiqueta(self):
        # Defecto: comparar el nombre de la carpeta tal cual deja pasar la misma banda escrita
        # con otras mayúsculas, con acento, con año o con la etiqueta [EP].
        self.lista_negra("prophecy", "ABSURDEITY", "Eternal Tragedy")
        nombres = (
            "Prophecy - Disco (2020)", "PROPHÉCY - Otro (2021) [EP]", "absurdeity - Uno (2019) (Full Album)",
            "Eternal Tragedy - Tres (2018)__2",
        )
        for nombre in nombres:
            (self.ep / nombre).mkdir()

        with mock.patch.object(pa.subprocess, "run", side_effect=AssertionError("lanzó un render")):
            resultado = pa.renderizar()

        self.assertEqual(resultado["motivo"], "sin_albumes")
        self.assertEqual(sorted(a["album"] for a in resultado["lista_negra_bandas"]), sorted(nombres))
        self.assertEqual(pa.listar_carpetas(pa.DIR_LISTA_NEGRA_BANDAS), sorted(nombres))
        self.assertEqual(pa.listar_carpetas(self.ep), [])

    def test_una_banda_que_no_esta_en_la_lista_negra_no_se_toca(self):
        # Defecto: comparar por "empieza con" o "contiene" aparta a "Prophecy of Doom" por la lista
        # de "Prophecy", y apartar de más pierde álbumes sin que nadie lo vea.
        self.lista_negra("Prophecy")
        nombre = "Prophecy of Doom - Disco (2020)"
        (self.album / nombre).mkdir()

        resultado, renderizados = self.renderizar()

        self.assertEqual(renderizados, [self.album / nombre])
        self.assertEqual(resultado["lista_negra_bandas"], [])
        self.assertFalse(pa.DIR_LISTA_NEGRA_BANDAS.exists())

    def test_renderizar_con_carpeta_renderiza_aunque_su_banda_este_en_la_lista_negra(self):
        # Defecto: un álbum pedido a mano con --carpeta se aparta en lugar de renderizarse (la
        # lista, como el registro, se revisa solo al elegir el próximo).
        self.lista_negra("Prophecy")
        nombre = "Prophecy - Disco (2020)"
        (self.album / nombre).mkdir()

        resultado, renderizados = self.renderizar(nombre)

        self.assertEqual(renderizados, [self.album / nombre])
        self.assertTrue(resultado["ok"], resultado)
        self.assertFalse(pa.DIR_LISTA_NEGRA_BANDAS.exists())

    def test_un_album_de_la_lista_negra_que_no_se_puede_apartar_no_se_renderiza_ni_se_copia(self):
        # Defecto: si moverlo falla, se renderiza igual el álbum de la banda; o el movimiento cae
        # en copiarlo y, cuando el original no se puede borrar, cada vuelta deja otra copia entera.
        self.lista_negra("Prophecy")
        for nombre in ("Prophecy - Disco (2020)", "Banda B - Viejo (2019)"):
            (self.album / nombre).mkdir()
        (self.album / "Prophecy - Disco (2020)" / "01. pista.flac").write_bytes(b"audio")

        with mock.patch.object(pa.os, "rename", side_effect=PermissionError("sin permiso")):
            resultado, renderizados = self.renderizar()

        self.assertEqual(renderizados, [self.album / "Banda B - Viejo (2019)"])
        self.assertTrue((self.album / "Prophecy - Disco (2020)" / "01. pista.flac").is_file())
        self.assertEqual(pa.listar_carpetas(pa.DIR_LISTA_NEGRA_BANDAS), [])
        self.assertEqual(resultado["lista_negra_bandas"], [{"album": "Prophecy - Disco (2020)", "error": "sin permiso"}])

    def test_al_apartar_por_la_lista_negra_no_se_mete_adentro_de_una_carpeta_con_el_mismo_nombre(self):
        # Defecto: rename sobre una carpeta vacía con el mismo nombre la pisa, y con una llena
        # falla; el álbum tiene que quedar aparte, con el sufijo __N.
        self.lista_negra("Prophecy")
        nombre = "Prophecy - Disco (2020)"
        (self.album / nombre).mkdir()
        (pa.DIR_LISTA_NEGRA_BANDAS / nombre).mkdir(parents=True)

        resultado, _ = self.renderizar()

        self.assertEqual(resultado["motivo"], "sin_albumes")
        self.assertTrue((pa.DIR_LISTA_NEGRA_BANDAS / f"{nombre}__2").is_dir())
        self.assertEqual(list((pa.DIR_LISTA_NEGRA_BANDAS / nombre).iterdir()), [])

    def test_un_album_publicado_sigue_yendo_a_ya_publicados_y_uno_de_la_lista_negra_a_su_carpeta(self):
        # Defecto: al agregar la lista negra, el registro de publicados deja de apartar, o ambos
        # avisos se mezclan en la misma clave del resultado.
        self.lista_negra("Prophecy")
        rp.anotar(pa.REGISTRO_PUBLICADOS, [("Banda A - Nuevo (2021)", "subir", "vid00000001")])
        for nombre in ("Banda A - Nuevo (2021)", "Prophecy - Disco (2020)"):
            (self.album / nombre).mkdir()

        resultado, renderizados = self.renderizar()

        self.assertEqual(renderizados, [])
        self.assertEqual(resultado["motivo"], "sin_albumes")
        self.assertEqual([a["album"] for a in resultado["ya_publicados"]], ["Banda A - Nuevo (2021)"])
        self.assertEqual([a["album"] for a in resultado["lista_negra_bandas"]], ["Prophecy - Disco (2020)"])
        self.assertTrue((pa.DIR_YA_PUBLICADOS / "Banda A - Nuevo (2021)").is_dir())
        self.assertTrue((pa.DIR_LISTA_NEGRA_BANDAS / "Prophecy - Disco (2020)").is_dir())
        self.assertEqual(pa.listar_carpetas(pa.DIR_YA_PUBLICADOS), ["Banda A - Nuevo (2021)"])
        self.assertEqual(pa.listar_carpetas(pa.DIR_LISTA_NEGRA_BANDAS), ["Prophecy - Disco (2020)"])


class TestPreguntarAntesDeRenderizar(unittest.TestCase):
    """`buscar` elige el álbum sin renderizarlo; `eliminar` borra uno que sigue en su origen."""

    lista_negra = TestOrigenes.lista_negra

    def setUp(self):
        TestOrigenes.setUp(self)
        for parche in (
            mock.patch.object(pa, "DIR_CAPTURAS", self.tmp / "capturas"),
            mock.patch.object(pa, "DIR_LOGS", self.tmp / "logs"),
        ):
            parche.start()
            self.addCleanup(parche.stop)

    def test_buscar_aparta_lo_publicado_y_devuelve_la_busqueda_y_la_portada_sin_renderizar(self):
        rp.anotar(pa.REGISTRO_PUBLICADOS, [("Banda A - Nuevo (2021)", "eliminar", "")])
        (self.album / "Banda A - Nuevo (2021)").mkdir()
        siguiente = self.album / "Banda B - Viejo (2019)"
        siguiente.mkdir()
        for archivo in ("aaa_shadow.png", "Arte.jpg", "cover.jpg", "01. pista.flac"):
            (siguiente / archivo).write_bytes(b"x")
        captura = self.tmp / "busqueda.png"
        buscadas = []

        def capturar(carpeta, uploader=None):
            buscadas.append(Path(carpeta))
            return captura, "Banda B - Viejo (2019) (Full Album)", []

        with mock.patch.object(pa.subprocess, "run", side_effect=AssertionError("lanzó un render")), \
                mock.patch.object(pa, "capturar_busqueda", side_effect=capturar):
            resultado = pa.buscar()

        self.assertEqual(buscadas, [siguiente])
        self.assertEqual(resultado["ok"], True)
        self.assertEqual(resultado["album"], "Banda B - Viejo (2019)")
        self.assertEqual(resultado["carpeta"], str(siguiente))
        self.assertEqual(resultado["portada"], str(siguiente / "cover.jpg"))
        self.assertEqual(resultado["captura_busqueda"], str(captura))
        self.assertEqual(resultado["busqueda"], "Banda B - Viejo (2019) (Full Album)")
        self.assertEqual([a["album"] for a in resultado["ya_publicados"]], ["Banda A - Nuevo (2021)"])
        self.assertTrue((pa.DIR_YA_PUBLICADOS / "Banda A - Nuevo (2021)").is_dir())
        self.assertTrue(siguiente.is_dir())

    def test_buscar_al_azar_elige_entre_las_tres_carpetas_y_sigue_apartando_los_publicados(self):
        for carpeta, nombre in ((self.cola, "Banda A - Cola (2024)"), (self.album, "Banda B - Album (2023)"),
                                (self.ep, "Banda C - Corto (2010) [EP]"), (self.ep, "Banda D - Publicado (2001) [EP]")):
            (carpeta / nombre).mkdir()
        rp.anotar(pa.REGISTRO_PUBLICADOS, [("Banda D - Publicado (2001) [EP]", "canal", "")])
        captura = (self.tmp / "busqueda.png", "titulo", [])

        # El azar falso da vuelta la lista: lo último de EP/ queda primero.
        with mock.patch.object(pa.random, "shuffle", side_effect=lambda lista: lista.reverse()), \
                mock.patch.object(pa, "capturar_busqueda", return_value=captura):
            al_azar = pa.buscar(aleatorio=True)
            en_orden = pa.buscar()

        self.assertEqual(al_azar["album"], "Banda C - Corto (2010) [EP]")
        self.assertEqual([a["album"] for a in al_azar["ya_publicados"]], ["Banda D - Publicado (2001) [EP]"])
        self.assertTrue((pa.DIR_YA_PUBLICADOS / "Banda D - Publicado (2001) [EP]").is_dir())
        self.assertEqual(en_orden["album"], "Banda A - Cola (2024)")

    def test_buscar_salta_los_albumes_de_la_lista(self):
        # Defecto: sin esto, después de "➕ A la lista" se vuelve a preguntar por el mismo álbum.
        for nombre in ("Banda A - Primero (2024)", "Banda B - Segundo (2023)"):
            (self.album / nombre).mkdir()
        captura = (self.tmp / "busqueda.png", "titulo", [])

        with mock.patch.object(pa, "capturar_busqueda", return_value=captura):
            siguiente = pa.buscar(excluir=["Banda A - Primero (2024)"])
            todos = pa.buscar(excluir=["Banda A - Primero (2024)", "Banda B - Segundo (2023)"])

        self.assertEqual(siguiente["album"], "Banda B - Segundo (2023)")
        self.assertEqual(todos["motivo"], "sin_albumes")
        self.assertTrue((self.album / "Banda A - Primero (2024)").is_dir())

    def test_buscar_aparta_las_bandas_de_la_lista_negra_y_devuelve_el_siguiente(self):
        # Defecto: `buscar` ofrece por Telegram un álbum de una banda que pidió bajar sus videos,
        # o lo aparta y el servicio no se entera porque la clave del resultado no existe.
        self.lista_negra("Prophecy")
        (self.album / "Prophecy - Disco (2020)").mkdir()
        siguiente = self.album / "Banda B - Viejo (2019)"
        siguiente.mkdir()
        buscadas = []

        def capturar(carpeta, uploader=None):
            buscadas.append(Path(carpeta))
            return None, "busqueda", []

        with mock.patch.object(pa.subprocess, "run", side_effect=AssertionError("lanzó un render")), \
                mock.patch.object(pa, "capturar_busqueda", side_effect=capturar):
            resultado = pa.buscar()

        self.assertEqual(buscadas, [siguiente])
        self.assertEqual(resultado["album"], "Banda B - Viejo (2019)")
        self.assertEqual([a["album"] for a in resultado["lista_negra_bandas"]], ["Prophecy - Disco (2020)"])
        self.assertEqual(resultado["ya_publicados"], [])
        self.assertTrue((pa.DIR_LISTA_NEGRA_BANDAS / "Prophecy - Disco (2020)").is_dir())
        self.assertTrue(siguiente.is_dir())

    def test_buscar_sin_mas_albumes_que_los_de_la_lista_negra_los_aparta_y_los_informa(self):
        # Defecto: el resultado `sin_albumes` pierde lo que se apartó y nadie lo avisa.
        self.lista_negra("Prophecy")
        (self.ep / "Prophecy - Disco (2020) [EP]").mkdir()

        with mock.patch.object(pa, "capturar_busqueda", side_effect=AssertionError("capturó")):
            resultado = pa.buscar()

        self.assertEqual(resultado["motivo"], "sin_albumes")
        self.assertEqual([a["album"] for a in resultado["lista_negra_bandas"]], ["Prophecy - Disco (2020) [EP]"])

    def test_buscar_lee_la_lista_negra_en_cada_llamada(self):
        # Defecto: leer la lista una sola vez (al importar) obliga a reiniciar el servicio en
        # producción cada vez que se agrega una banda.
        nombre = "Prophecy - Disco (2020)"
        (self.album / nombre).mkdir()
        with mock.patch.object(pa, "capturar_busqueda", return_value=(None, "busqueda", [])):
            antes = pa.buscar()
            self.lista_negra("Prophecy")
            despues = pa.buscar()

        self.assertEqual(antes["album"], nombre)
        self.assertEqual(antes["lista_negra_bandas"], [])
        self.assertEqual(despues["motivo"], "sin_albumes")
        self.assertEqual([a["album"] for a in despues["lista_negra_bandas"]], [nombre])

    def test_el_subcomando_buscar_pasa_cada_excluir(self):
        # Defecto: el servicio manda la lista por la línea de comandos; si no llega, se pierde.
        salida = io.StringIO()
        with mock.patch.object(pa, "buscar", return_value={"ok": True}) as buscar, \
                contextlib.redirect_stdout(salida):
            # Como lo manda el servicio: con "=", para un nombre que empieza con guion.
            codigo = pa.main(["buscar", "--aleatorio", "--excluir=-Ruido - Disco", "--excluir=B"])
        buscar.assert_called_once_with(aleatorio=True, excluir=["-Ruido - Disco", "B"])
        self.assertEqual(codigo, 0)

    def test_buscar_sin_albumes_no_captura_nada(self):
        with mock.patch.object(pa, "capturar_busqueda", side_effect=AssertionError("capturó")):
            self.assertEqual(pa.buscar()["motivo"], "sin_albumes")

    def album_con_pista(self, nombre, origen=None):
        carpeta = (origen or self.ep) / nombre
        carpeta.mkdir()
        (carpeta / "01. pista.flac").write_bytes(b"audio")
        return carpeta

    def test_eliminar_aparta_el_album_en_la_papelera_de_su_disco_y_lo_anota(self):
        # Defecto: un toque de más en Eliminar borraba la única copia del álbum, sin vuelta atrás.
        carpeta = self.album_con_pista("Banda - Corto (2025) [EP]")

        resultado = pa.eliminar(carpeta)

        self.assertTrue(resultado["ok"], resultado)
        self.assertFalse(carpeta.exists())
        entrada = Path(resultado["papelera"])
        # Al lado de la raíz: en el mismo disco, mover es un rename y no una copia.
        self.assertEqual(entrada.parent, self.tmp / "Papelera")
        self.assertEqual((entrada / carpeta.name / "01. pista.flac").read_bytes(), b"audio")
        fila = rp.leer(pa.REGISTRO_PUBLICADOS).buscar("Banda - Corto (2025) [EP]")
        self.assertEqual(fila["origen"], "eliminar")

    def test_eliminar_no_aparta_la_carpeta_de_origen_ni_una_parte_de_un_album(self):
        # Defecto: con las carpetas de origen como raíces, una ruta mal pasada aparta parte de la
        # única copia de un álbum.
        album = self.album / "Banda - Doble (2020)"
        (album / "CD1").mkdir(parents=True)

        for carpeta in (self.album, album / "CD1"):
            resultado = pa.eliminar(carpeta)
            self.assertEqual(resultado["motivo"], "carpeta_fuera_de_raiz", carpeta)

        self.assertTrue((album / "CD1").is_dir())
        self.assertFalse((self.tmp / "Papelera").exists())
        self.assertFalse(pa.REGISTRO_PUBLICADOS.exists())

    def test_restaurar_devuelve_el_album_y_buscar_lo_vuelve_a_ofrecer(self):
        # Defecto: con la fila de `eliminar` en el registro, `buscar` apartaba a Ya publicados/
        # el álbum recién devuelto en vez de preguntar por él.
        carpeta = self.album_con_pista("Banda - Corto (2025) [EP]")
        entrada = pa.eliminar(carpeta)["papelera"]

        resultado = pa.restaurar(entrada)
        with mock.patch.object(pa, "capturar_busqueda", return_value=(None, "busqueda", [])):
            siguiente = pa.buscar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["carpeta"], str(carpeta))
        self.assertEqual((carpeta / "01. pista.flac").read_bytes(), b"audio")
        self.assertFalse(Path(entrada).exists())
        self.assertEqual(siguiente["album"], "Banda - Corto (2025) [EP]")
        self.assertEqual(siguiente["ya_publicados"], [])

    def test_restaurar_deja_las_filas_que_no_puso_eliminar(self):
        # Defecto: sacar todas las filas del álbum borra también la de su video en el canal.
        carpeta = self.album_con_pista("Banda - Corto (2025) [EP]")
        rp.anotar(pa.REGISTRO_PUBLICADOS, [("Banda - Corto (2025) [EP]", "canal", "VID1")])
        entrada = pa.eliminar(carpeta)["papelera"]

        pa.restaurar(entrada)

        filas = rp.leer(pa.REGISTRO_PUBLICADOS).filas
        self.assertEqual([(f["origen"], f["video_id"]) for f in filas], [("canal", "VID1")])

    def test_restaurar_no_pisa_una_carpeta_que_ya_volvio(self):
        # Defecto: devolverlo encima de otra copia (bajada de nuevo) la pisa o la mezcla.
        carpeta = self.album_con_pista("Banda - Corto (2025) [EP]")
        entrada = Path(pa.eliminar(carpeta)["papelera"])
        carpeta.mkdir()
        (carpeta / "nueva.flac").write_bytes(b"otra")

        resultado = pa.restaurar(entrada)

        self.assertEqual(resultado["motivo"], "ya_existe")
        self.assertEqual(sorted(p.name for p in carpeta.iterdir()), ["nueva.flac"])
        self.assertTrue((entrada / carpeta.name / "01. pista.flac").is_file())
        # El registro no se toca: el álbum sigue en la papelera.
        fila = rp.leer(pa.REGISTRO_PUBLICADOS).buscar(carpeta.name)
        self.assertEqual(fila["origen"], "eliminar")

    def test_restaurar_no_mueve_nada_fuera_de_la_papelera(self):
        # Defecto: una ruta cualquiera en el estado del servicio movería una carpeta ajena.
        afuera = self.tmp / "otra" / "abc"
        (afuera / "Banda - Ajena (2020)").mkdir(parents=True)
        destino = self.ep / "Banda - Ajena (2020)"
        (afuera / "origen.json").write_text(json.dumps({"carpeta": str(destino)}), encoding="utf-8")

        resultado = pa.restaurar(afuera)

        self.assertEqual(resultado["motivo"], "fuera_de_papelera")
        self.assertFalse(destino.exists())
        self.assertTrue((afuera / "Banda - Ajena (2020)").is_dir())

    def test_restaurar_lo_que_ya_se_vacio_dice_que_ya_no_esta(self):
        # Defecto: la entrada ya borrada hacía fallar el paso sin decir por qué.
        entrada = pa.eliminar(self.album_con_pista("Banda - Corto (2025) [EP]"))["papelera"]
        shutil.rmtree(entrada)

        self.assertEqual(pa.restaurar(entrada)["motivo"], "ya_no_esta")

    def test_vaciar_papelera_borra_lo_que_tiene_mas_de_un_dia_y_deja_lo_nuevo(self):
        # Defecto: una papelera que no se vacía llena el disco; una que borra todo no deja deshacer.
        vieja = Path(pa.eliminar(self.album_con_pista("Banda - Viejo (2020)"))["papelera"])
        nueva = Path(pa.eliminar(self.album_con_pista("Banda - Nuevo (2021)"))["papelera"])
        origen = json.loads((vieja / "origen.json").read_text(encoding="utf-8"))
        origen["eliminado"] = time.time() - pa.PLAZO_PAPELERA_S - 1
        (vieja / "origen.json").write_text(json.dumps(origen), encoding="utf-8")

        resultado = pa.vaciar_papelera(raices=(self.ep,))

        self.assertEqual(resultado, {"ok": True, "vaciadas": [str(vieja)], "fallos": []})
        self.assertFalse(vieja.exists())
        self.assertTrue((nueva / "Banda - Nuevo (2021)" / "01. pista.flac").is_file())

    def test_los_subcomandos_de_la_papelera_llaman_a_sus_pasos(self):
        # Defecto: el servicio lanza `restaurar` y `vaciar_papelera`; sin el subcomando, fallan.
        salida = io.StringIO()
        with mock.patch.object(pa, "restaurar", return_value={"ok": True}) as restaurar, \
                mock.patch.object(pa, "vaciar_papelera", return_value={"ok": True}) as vaciar, \
                contextlib.redirect_stdout(salida):
            self.assertEqual(pa.main(["restaurar", "--papelera=/Papelera/x"]), 0)
            self.assertEqual(pa.main(["vaciar_papelera"]), 0)
        restaurar.assert_called_once_with("/Papelera/x")
        vaciar.assert_called_once_with()


class TestColaAlternada(unittest.TestCase):
    """`buscar` alterna: un álbum de la banda más bajada en metal-tracker y otro en el orden de hoy.

    La decisión del usuario (2026-12-03): de cada dos discos, uno es el de la banda más bajada y el
    otro sigue el orden de hoy (el más nuevo). El modo aleatorio y `renderizar` sin `--carpeta` no
    cambian.
    """

    lista_negra = TestOrigenes.lista_negra
    renderizar = TestOrigenes.renderizar
    CAPTURA = (None, "busqueda", [])

    def setUp(self):
        TestPreguntarAntesDeRenderizar.setUp(self)
        self.turno_json = pa.DIR_AGENTE / "turno_cola.json"
        self.turnos_tsv = pa.DIR_AGENTE / "turnos_cola.tsv"

    def popularidad(self, **descargas_por_banda):
        """Escribe el archivo de popularidad: `Banda_G=900` es la banda "Banda G" con 900 descargas."""
        bandas = {
            rp.clave_banda(banda.replace("_", " ")): {
                "banda": banda.replace("_", " "), "descargas": descargas, "lanzamientos": 1,
                "estilo": "death metal", "consultada": "2026-12-03T10:00:00-06:00",
            }
            for banda, descargas in descargas_por_banda.items()
        }
        pa.RUTA_POPULARIDAD_BANDAS.parent.mkdir(parents=True, exist_ok=True)
        pa.RUTA_POPULARIDAD_BANDAS.write_text(
            json.dumps({"actualizado": "2026-12-03T10:00:00-06:00", "bandas": bandas}), encoding="utf-8"
        )

    def poner_turno(self, turno):
        self.turno_json.parent.mkdir(parents=True, exist_ok=True)
        self.turno_json.write_text(json.dumps({"turno": turno}), encoding="utf-8")

    def turno_guardado(self):
        return json.loads(self.turno_json.read_text(encoding="utf-8"))["turno"]

    def filas_de_turnos(self):
        if not self.turnos_tsv.exists():
            return []
        lineas = self.turnos_tsv.read_text(encoding="utf-8").split("\n")
        return [linea.split("\t") for linea in lineas if linea]

    def buscar(self, **kwargs):
        with mock.patch.object(pa, "capturar_busqueda", return_value=self.CAPTURA):
            return pa.buscar(**kwargs)

    def sin_turno_de_metal_tracker(self):
        """Salta el tercer turno de la rotación (popular, nuevo, metal-tracker): estas pruebas miran solo los
        dos órdenes de la cola, y el estreno de metal-tracker tiene las suyas en TestTercerTurnoMetalTracker."""
        if self.turno_guardado() == "metal_tracker":
            self.poner_turno("popular")

    def cola_con_una_banda_popular(self):
        """Una cola donde el más nuevo no es de la banda más bajada, y esta tiene un disco en EP/."""
        for carpeta, nombre in (
            (self.album, "Banda N - Nueva (2025)"),
            (self.album, "Banda P - Chica (2018)"),
            (self.album, "Banda M - Media (2012)"),
            (self.ep, "Banda G - Grande (2010) [EP]"),
        ):
            (carpeta / nombre).mkdir()
        self.popularidad(Banda_G=1234, Banda_P=100)

    def test_con_el_archivo_de_popularidad_buscar_alterna_popular_nuevo_popular(self):
        # Defecto: sin la alternancia, el canal ve siempre el orden de hoy (o siempre las bandas
        # grandes, que son las que traen más reclamos).
        self.cola_con_una_banda_popular()
        excluidos = []

        ofrecidos = []
        for _ in range(4):
            resultado = self.buscar(excluir=excluidos)
            ofrecidos.append((resultado["turno"], resultado["album"], resultado["descargas_metal_tracker"]))
            excluidos.append(resultado["album"])
            self.sin_turno_de_metal_tracker()

        self.assertEqual(
            ofrecidos,
            [
                # La banda más bajada primero, aunque su disco esté en EP/ y sea el más viejo.
                ("popular", "Banda G - Grande (2010) [EP]", 1234),
                # El orden de hoy: el más nuevo de la primera carpeta con algo.
                ("nuevo", "Banda N - Nueva (2025)", None),
                ("popular", "Banda P - Chica (2018)", 100),
                ("nuevo", "Banda M - Media (2012)", None),
            ],
        )

    def test_el_orden_popular_desempata_por_el_orden_de_hoy_y_deja_el_resto_como_estaba(self):
        # Defecto: un orden inestable (o por nombre) cambia el año más nuevo primero dentro de la
        # misma cantidad de descargas, y mezcla las bandas sin datos.
        for carpeta, nombre in (
            (self.album, "Banda A - Vieja (2015)"),
            (self.album, "Banda B - Nueva (2022)"),
            (self.album, "Banda C - Sin datos (2020)"),
            (self.album, "Banda D - Sin datos antiguos (2001)"),
            (self.ep, "Banda E - Tambien (2024) [EP]"),
        ):
            (carpeta / nombre).mkdir()
        self.popularidad(Banda_A=500, Banda_B=500, Banda_E=700)
        elegidos, excluir = [], []

        for _ in range(5):
            album, _, _ = pa.siguiente_sin_publicar(popular=True, excluir=excluir)
            elegidos.append(album.name)
            excluir.append(album.name)

        self.assertEqual(
            elegidos,
            [
                "Banda E - Tambien (2024) [EP]",  # 700
                "Banda B - Nueva (2022)",  # 500, el más nuevo de los empatados
                "Banda A - Vieja (2015)",  # 500
                "Banda C - Sin datos (2020)",  # sin descargas: el orden de hoy
                "Banda D - Sin datos antiguos (2001)",
            ],
        )

    def test_el_turno_se_lee_del_archivo_y_no_de_la_memoria_del_proceso(self):
        # Defecto: guardar el turno solo en una variable del proceso; `buscar` corre en un proceso
        # nuevo cada vez y volvería siempre al turno de arranque.
        self.cola_con_una_banda_popular()

        self.poner_turno("nuevo")
        primero = self.buscar()
        self.assertEqual((primero["turno"], primero["album"]), ("nuevo", "Banda N - Nueva (2025)"))
        # La primera llamada dejó el siguiente turno en el archivo (el de metal-tracker sigue al nuevo)...
        self.assertEqual(self.turno_guardado(), "metal_tracker")
        # ...y otro proceso que lo cambia a mano manda sobre lo que quedó en memoria.
        self.poner_turno("popular")
        segundo = self.buscar()
        self.assertEqual((segundo["turno"], segundo["album"]), ("popular", "Banda G - Grande (2010) [EP]"))
        self.assertEqual(self.turno_guardado(), "nuevo")

    def test_sin_archivo_de_turno_arranca_en_popular(self):
        self.cola_con_una_banda_popular()

        self.assertFalse(self.turno_json.exists())
        self.assertEqual(self.buscar()["turno"], "popular")

    def test_un_turno_ilegible_arranca_en_popular_sin_fallar(self):
        # Defecto: un archivo cortado a mitad de escritura frena `buscar` y con él, la cola.
        self.cola_con_una_banda_popular()
        self.turno_json.parent.mkdir(parents=True, exist_ok=True)
        for contenido in (b"{no es json", b"[]", b'{"turno": "otro"}', b'{"turno": 3}', b"\xff\xfe", b""):
            with self.subTest(contenido=contenido):
                self.turno_json.write_bytes(contenido)
                resultado = self.buscar()
                self.assertEqual(resultado["turno"], "popular")
                self.assertEqual(self.turno_guardado(), "nuevo")

    def test_el_orden_popular_sigue_saltando_excluidos_y_apartando_publicados_y_lista_negra(self):
        # Defecto: reordenar antes de apartar dejaba salir un álbum ya publicado o de una banda
        # de la lista negra, solo porque la banda es de las más bajadas.
        for nombre in (
            "Banda X - Excluida (2024)",  # la más bajada, pero está en la lista del /crear_lista
            "Banda L - Negra (2023)",  # de una banda de la lista negra
            "Banda R - Publicada (2022)",
            "Banda P - Chica (2018)",
            "Banda N - Nueva (2025)",
        ):
            (self.album / nombre).mkdir()
        self.popularidad(Banda_X=9000, Banda_L=800, Banda_R=700, Banda_P=100)
        self.lista_negra("Banda L")
        rp.anotar(pa.REGISTRO_PUBLICADOS, [("Banda R - Publicada (2022)", "canal", "")])
        self.poner_turno("popular")

        resultado = self.buscar(excluir=["Banda X - Excluida (2024)"])

        self.assertEqual(resultado["album"], "Banda P - Chica (2018)")
        self.assertEqual([a["album"] for a in resultado["lista_negra_bandas"]], ["Banda L - Negra (2023)"])
        self.assertEqual([a["album"] for a in resultado["ya_publicados"]], ["Banda R - Publicada (2022)"])
        self.assertTrue((pa.DIR_LISTA_NEGRA_BANDAS / "Banda L - Negra (2023)").is_dir())
        self.assertTrue((pa.DIR_YA_PUBLICADOS / "Banda R - Publicada (2022)").is_dir())
        # El excluido no se mueve y los que quedaron detrás del elegido tampoco se tocan.
        self.assertEqual(
            pa.listar_carpetas(self.album),
            ["Banda N - Nueva (2025)", "Banda P - Chica (2018)", "Banda X - Excluida (2024)"],
        )

    def test_en_modo_aleatorio_no_mira_la_popularidad_ni_voltea_el_turno_ni_anota(self):
        # Defecto: el /aleatorio del servicio gastaría turnos de la alternancia y ensuciaría la
        # comparación de qué rinde más cada uno.
        (self.cola / "Banda A - Cola (2024)").mkdir()
        (self.album / "Banda G - Grande (2010)").mkdir()
        (self.ep / "Banda C - Corto (2010) [EP]").mkdir()
        self.popularidad(Banda_G=900)
        self.poner_turno("popular")

        # El azar falso da vuelta la lista: lo último de EP/ queda primero.
        with mock.patch.object(pa.random, "shuffle", side_effect=lambda lista: lista.reverse()):
            resultado = self.buscar(aleatorio=True)

        self.assertEqual(resultado["album"], "Banda C - Corto (2010) [EP]")
        self.assertNotIn("turno", resultado)
        self.assertIsNone(resultado["descargas_metal_tracker"])
        self.assertEqual(self.turno_guardado(), "popular")
        self.assertEqual(self.filas_de_turnos(), [])

    def test_el_modo_aleatorio_sin_archivo_de_turno_no_lo_crea(self):
        (self.album / "Banda G - Grande (2010)").mkdir()

        self.buscar(aleatorio=True)

        self.assertFalse(self.turno_json.exists())
        self.assertFalse(self.turnos_tsv.exists())

    def test_sin_albumes_no_voltea_el_turno_ni_anota(self):
        # Defecto: gastar el turno cuando no se ofreció nada desfasa la alternancia.
        self.popularidad(Banda_G=900)
        self.poner_turno("popular")

        resultado = self.buscar()

        self.assertEqual(resultado["motivo"], "sin_albumes")
        self.assertEqual(self.turno_guardado(), "popular")
        self.assertEqual(self.filas_de_turnos(), [])

    def test_si_el_turno_no_se_puede_guardar_el_album_se_ofrece_igual(self):
        # Defecto: un fallo al guardar la alternancia (disco lleno, permisos) frena la cola entera,
        # cuando el turno es solo el orden de la oferta.
        (self.ep / "Banda G - Grande (2010) [EP]").mkdir()
        self.popularidad(Banda_G=900)
        self.turno_json.mkdir(parents=True)  # un directorio donde iba el archivo: no se puede escribir

        with contextlib.redirect_stdout(io.StringIO()) as salida:
            resultado = self.buscar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(Path(resultado["carpeta"]).name, "Banda G - Grande (2010) [EP]")
        self.assertIn("No se pudo guardar el turno de la cola", salida.getvalue())
        self.assertEqual([fila[1:] for fila in self.filas_de_turnos()],
                         [["popular", "900", "Banda G - Grande (2010) [EP]"]])

    def test_un_nombre_de_carpeta_que_no_es_utf8_no_frena_la_cola(self):
        # Defecto: el registro de turnos se escribe en UTF-8, y una carpeta cuyo nombre en disco no
        # es UTF-8 (Python lo lee con surrogates) levantaba UnicodeEncodeError, que no es OSError:
        # `buscar` se caía sin resultado con el turno ya volteado, y ese álbum trababa la cola.
        nombre = "Banda G - Grande \udcff (2010)"
        (self.album / nombre).mkdir()
        self.popularidad(Banda_G=900)

        with contextlib.redirect_stdout(io.StringIO()) as salida:
            resultado = self.buscar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(Path(resultado["carpeta"]).name, nombre)
        self.assertEqual(resultado["turno"], "popular")
        self.assertEqual(self.turno_guardado(), "nuevo")
        self.assertIn("No se pudo anotar el turno", salida.getvalue())

    def test_sin_archivo_o_con_uno_malformado_el_orden_es_el_de_hoy_y_no_falla(self):
        # Defecto: un archivo de popularidad a medio escribir (el temporizador lo reescribe) frena
        # la cola entera.
        for nombre in ("Banda N - Nueva (2025)", "Banda G - Grande (2010)"):
            (self.album / nombre).mkdir()
        clave = rp.clave_banda("Banda G")
        casos = {
            "no existe": None,
            "vacío": b"",
            "no es JSON": b"{ruido",
            "bytes inválidos": b"\xff\xfe\x00",
            "lista en vez de objeto": b"[]",
            "texto en vez de objeto": b'"popular"',
            "sin bandas": b'{"actualizado": "2026-12-03"}',
            "bandas es una lista": b'{"bandas": []}',
            "banda sin datos": json.dumps({"bandas": {clave: 900}}).encode(),
            "descargas en texto": json.dumps({"bandas": {clave: {"descargas": "900"}}}).encode(),
            "descargas negativas": json.dumps({"bandas": {clave: {"descargas": -5}}}).encode(),
            "descargas en cero": json.dumps({"bandas": {clave: {"descargas": 0}}}).encode(),
            "descargas booleanas": json.dumps({"bandas": {clave: {"descargas": True}}}).encode(),
            "descargas nulas": json.dumps({"bandas": {clave: {"descargas": None}}}).encode(),
        }
        for descripcion, contenido in casos.items():
            with self.subTest(descripcion):
                pa.RUTA_POPULARIDAD_BANDAS.parent.mkdir(parents=True, exist_ok=True)
                pa.RUTA_POPULARIDAD_BANDAS.unlink(missing_ok=True)
                if contenido is not None:
                    pa.RUTA_POPULARIDAD_BANDAS.write_bytes(contenido)
                self.poner_turno("popular")

                resultado = self.buscar()

                self.assertEqual(resultado["album"], "Banda N - Nueva (2025)")
                self.assertEqual(resultado["turno"], "nuevo")
                self.assertIsNone(resultado["descargas_metal_tracker"])

    def test_la_popularidad_se_lee_en_cada_llamada(self):
        # Defecto: leer el archivo una sola vez obliga a reiniciar el servicio cada vez que el
        # temporizador lo actualiza.
        self.cola_con_una_banda_popular()
        pa.RUTA_POPULARIDAD_BANDAS.unlink()
        self.poner_turno("popular")
        antes = self.buscar()

        self.popularidad(Banda_G=1234)
        self.poner_turno("popular")
        despues = self.buscar()

        self.assertEqual(antes["album"], "Banda N - Nueva (2025)")
        self.assertEqual(despues["album"], "Banda G - Grande (2010) [EP]")

    def test_la_linea_del_registro_anota_el_turno_real(self):
        # Defecto: anotar siempre "popular" en el turno popular, aunque no hubiera banda conocida,
        # mezcla discos del orden de hoy con los de la banda más bajada y la comparación no sirve.
        (self.album / "Banda N - Nueva (2025)").mkdir()
        (self.album / "Banda G - Grande (2010)").mkdir()
        (self.album / "Banda Q - Conocida (2005)").mkdir()
        self.popularidad(Banda_G=1234, Banda_Q=40)
        excluidos = []

        for _ in range(3):
            excluidos.append(self.buscar(excluir=excluidos)["album"])
            self.sin_turno_de_metal_tracker()

        filas = self.filas_de_turnos()
        self.assertEqual(
            [fila[1:] for fila in filas[:3]],
            [
                ["popular", "1234", "Banda G - Grande (2010)"],
                # El turno del orden de hoy: se anota "nuevo" aunque el más nuevo fuera conocido.
                ["nuevo", "0", "Banda N - Nueva (2025)"],
                ["popular", "40", "Banda Q - Conocida (2005)"],
            ],
        )
        self.assertEqual(len(filas), 3, filas)

    def test_el_turno_popular_sin_banda_conocida_se_anota_como_nuevo(self):
        (self.album / "Banda N - Nueva (2025)").mkdir()
        self.popularidad(Banda_G=1234)
        self.poner_turno("popular")

        resultado = self.buscar()

        self.assertEqual(resultado["turno"], "nuevo")
        (fila,) = self.filas_de_turnos()
        self.assertEqual(fila[1:], ["nuevo", "0", "Banda N - Nueva (2025)"])
        # El turno se gastó igual: el siguiente es del orden de hoy.
        self.assertEqual(self.turno_guardado(), "nuevo")

    def test_el_turno_del_orden_de_hoy_anota_las_descargas_de_una_banda_conocida(self):
        # La banda del más nuevo puede ser conocida: el turno sigue siendo el del orden de hoy.
        (self.album / "Banda N - Nueva (2025)").mkdir()
        self.popularidad(Banda_N=75)
        self.poner_turno("nuevo")

        resultado = self.buscar()

        self.assertEqual((resultado["turno"], resultado["descargas_metal_tracker"]), ("nuevo", 75))
        (fila,) = self.filas_de_turnos()
        self.assertEqual(fila[1:], ["nuevo", "75", "Banda N - Nueva (2025)"])

    def test_la_linea_del_registro_lleva_fecha_iso_y_cuatro_columnas(self):
        (self.album / "Banda G - Grande (2010)").mkdir()
        self.popularidad(Banda_G=1234)

        antes = datetime.now().astimezone()
        self.buscar()
        despues = datetime.now().astimezone()

        (fila,) = self.filas_de_turnos()
        self.assertEqual(len(fila), 4, fila)
        self.assertTrue(antes.replace(microsecond=0) <= datetime.fromisoformat(fila[0]) <= despues)

    def test_el_turno_se_guarda_dentro_del_mismo_candado_que_la_eleccion(self):
        # Defecto: voltear el turno después de soltar el candado de `buscar` deja que dos `buscar` a la
        # vez lean el mismo turno y ofrezcan dos álbumes del mismo lado. Desde que un álbum que ya está en
        # YouTube se descarta sin gastar el turno, el candado que cubre elegir y gastar es `metal_tracker`
        # (el de `buscar`), no `origenes`, que se suelta mientras se abre YouTube.
        self.cola_con_una_banda_popular()
        self.poner_turno("popular")
        al_soltar = []
        real = pa.bloqueo

        @contextlib.contextmanager
        def espia(nombre):
            with real(nombre):
                yield
                if nombre == "metal_tracker":
                    al_soltar.append((self.turno_guardado(), len(self.filas_de_turnos())))

        with mock.patch.object(pa, "bloqueo", espia):
            self.buscar()

        self.assertEqual(al_soltar, [("nuevo", 1)])

    def test_renderizar_sin_carpeta_elige_el_mismo_album_de_antes_y_no_toca_el_turno(self):
        # Defecto: el render a mano o por reintento seguiría el orden popular y gastaría turnos.
        self.cola_con_una_banda_popular()
        self.poner_turno("popular")

        resultado, renderizados = self.renderizar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual([r.name for r in renderizados], ["Banda N - Nueva (2025)"])
        self.assertEqual(self.turno_guardado(), "popular")
        self.assertEqual(self.filas_de_turnos(), [])

    def test_renderizar_sin_carpeta_no_crea_el_turno_ni_el_registro(self):
        self.cola_con_una_banda_popular()

        self.renderizar()

        self.assertFalse(self.turno_json.exists())
        self.assertFalse(self.turnos_tsv.exists())

    def test_sin_archivo_de_popularidad_buscar_devuelve_el_mismo_album_que_antes(self):
        # Protege el comportamiento de hoy: la misma cola de `test_buscar_aparta_lo_publicado...`
        # ofrece lo mismo en los dos turnos y aparta lo mismo.
        rp.anotar(pa.REGISTRO_PUBLICADOS, [("Banda A - Nuevo (2021)", "eliminar", "")])
        (self.album / "Banda A - Nuevo (2021)").mkdir()
        (self.album / "Banda B - Viejo (2019)").mkdir()
        (self.ep / "Banda Z - Corto (2025) [EP]").mkdir()
        self.assertFalse(pa.RUTA_POPULARIDAD_BANDAS.exists())

        primero = self.buscar()
        segundo = self.buscar()

        for resultado in (primero, segundo):
            self.assertEqual(resultado["album"], "Banda B - Viejo (2019)")
            self.assertEqual(resultado["carpeta"], str(self.album / "Banda B - Viejo (2019)"))
        self.assertEqual([a["album"] for a in primero["ya_publicados"]], ["Banda A - Nuevo (2021)"])
        self.assertEqual([primero["turno"], segundo["turno"]], ["nuevo", "nuevo"])
        self.assertEqual(pa.listar_carpetas(self.ep), ["Banda Z - Corto (2025) [EP]"])


class TestVideoDelAlbumEnYouTube(unittest.TestCase):
    """La regla de "ya está en YouTube" (2026-12-05): título con banda y disco, y marca de álbum
    completo o una duración de al menos el 80 % del álbum local."""

    CARPETA = "Banda - Disco Uno (2017)"

    def resultado(self, titulo, duracion="54:03", canal="Canal"):
        return {"titulo": titulo, "duracion": duracion, "canal": canal}

    def con_audio(self, segundos):
        """Una carpeta con una pista, de `segundos`; `sondear` es el falso de ffprobe."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        carpeta = tmp / self.CARPETA
        carpeta.mkdir()
        (carpeta / "01. pista.flac").write_bytes(b"x")
        parche = mock.patch.object(pa, "sondear", return_value={"format": {"duration": str(segundos)}})
        parche.start()
        self.addCleanup(parche.stop)
        return carpeta

    def test_el_album_completo_marcado_en_el_titulo_cuenta_y_el_sencillo_no(self):
        # Defecto: tratar cualquier video con la banda y el disco en el título como el álbum, y
        # descartar un álbum cuando YouTube solo tiene una canción suya.
        completo = self.resultado("Banda - Disco Uno (FULL ALBUM) 2017", "54:03")
        sencillo = self.resultado("Banda - Disco Uno (Official Audio)", "4:24")
        carpeta = self.con_audio(3240)

        self.assertIs(pa.video_del_album(self.CARPETA, [sencillo, completo], carpeta), completo)
        self.assertIsNone(pa.video_del_album(self.CARPETA, [sencillo], carpeta))

    def test_la_marca_de_album_completo_se_lee_sin_mayusculas_ni_acentos(self):
        # Defecto: comparar la marca tal cual y perder "ÁLBUM COMPLETO", "Full-Length" o "FULL EP".
        titulos = (
            "Banda - Disco Uno (Full EP)", "BANDA – DISCO UNO | ÁLBUM COMPLETO", "banda disco uno full length",
            "Banda - Disco Uno [Full-Length]", "Banda - Disco Uno - Full Album Stream",
        )
        for titulo in titulos:
            with self.subTest(titulo):
                video = self.resultado(titulo, "4:00")
                # Sin carpeta (un estreno de metal-tracker) solo cuenta la marca del título.
                self.assertIs(pa.video_del_album(self.CARPETA, [video]), video)

    def test_sin_marca_ni_carpeta_el_titulo_con_banda_y_disco_no_alcanza(self):
        # Defecto: aplicar la regla de la duración a un estreno sin carpeta (no hay con qué comparar).
        video = self.resultado("Banda - Disco Uno (Official Audio)", "54:03")

        self.assertIsNone(pa.video_del_album(self.CARPETA, [video]))

    def test_sin_marca_vale_un_video_de_al_menos_el_80_por_ciento_del_album(self):
        # Defecto: exigir siempre la marca y dejar pasar un álbum subido como "Banda - Disco Uno 2017".
        carpeta = self.con_audio(3000)
        largo = self.resultado("Banda - Disco Uno 2017", "40:00")  # 2400 s = 80 % exacto
        corto = self.resultado("Banda - Disco Uno 2017", "39:59")

        self.assertIs(pa.video_del_album(self.CARPETA, [largo], carpeta), largo)
        self.assertIsNone(pa.video_del_album(self.CARPETA, [corto], carpeta))

    def test_la_duracion_con_horas_se_lee_como_horas(self):
        # Defecto: leer "1:08:51" como 1 min 8 s o como 68 min, y descartar o conservar mal el álbum.
        carpeta = self.con_audio(4000)
        largo = self.resultado("Banda - Disco Uno 2017", "1:08:51")  # 4131 s

        self.assertIs(pa.video_del_album(self.CARPETA, [largo], carpeta), largo)

    def test_un_titulo_con_solo_la_banda_o_solo_el_disco_no_cuenta_aunque_diga_full_album(self):
        # Defecto: descartar el álbum A porque la banda subió el álbum B completo (o porque otra banda
        # tiene un disco con el mismo nombre).
        otro_disco = self.resultado("Banda - Disco Dos (FULL ALBUM)", "50:00")
        otra_banda = self.resultado("Otro Grupo - Disco Uno (FULL ALBUM)", "50:00")
        carpeta = self.con_audio(3000)

        self.assertIsNone(pa.video_del_album(self.CARPETA, [otro_disco, otra_banda], carpeta))

    def test_una_busqueda_que_no_se_pudo_leer_no_descarta_nada(self):
        # Defecto: tratar "sin resultados" como "ya está" (o fallar con una lista vacía).
        self.assertIsNone(pa.video_del_album(self.CARPETA, [], self.con_audio(3000)))
        self.assertIsNone(pa.video_del_album(self.CARPETA, [{"titulo": "", "duracion": ""}]))

    def test_una_carpeta_sin_pistas_usa_solo_la_marca_del_titulo(self):
        # Defecto: dividir por una duración local de cero, o descartar con la regla del 80 % sin saber cuánto dura.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        carpeta = tmp / self.CARPETA
        carpeta.mkdir()
        sin_marca = self.resultado("Banda - Disco Uno 2017", "54:03")
        con_marca = self.resultado("Banda - Disco Uno (Full Album)", "54:03")

        self.assertIsNone(pa.video_del_album(self.CARPETA, [sin_marca], carpeta))
        self.assertIs(pa.video_del_album(self.CARPETA, [sin_marca, con_marca], carpeta), con_marca)

    def video_sin_carpeta(self, nombre, titulo):
        """El video que `video_del_album` encuentra para `nombre` con solo la marca del título (sin carpeta)."""
        return pa.video_del_album(nombre, [self.resultado(titulo, "50:00")])

    def test_un_disco_homonimo_de_la_banda_cuenta_con_la_banda_dos_veces(self):
        # Defecto: un disco homónimo (álbum = banda) se encontraba en cualquier "Full Album" de la banda;
        # la versión correcta pide el nombre dos veces, y no puede perder el homónimo de verdad.
        self.assertIsNotNone(self.video_sin_carpeta("Banda - Banda (2017)", "Banda - Banda (Full Album)"))

    def test_un_disco_homonimo_no_se_confunde_con_otro_disco_de_la_misma_banda(self):
        # Defecto: descartar el homónimo porque la banda subió otro disco completo (el título tiene la banda
        # y "banda" una sola vez), y moverlo a Ya en YouTube/ sin preguntar.
        self.assertIsNone(self.video_sin_carpeta("Banda - Banda (2017)", "Banda - Otro Disco (Full Album)"))

    def test_un_nombre_de_disco_dentro_del_de_otro_disco_no_cuenta(self):
        # Defecto: "Disco" se encontraba dentro de "Disco Dos" y "II" dentro de "III": álbumes distintos
        # de la misma banda se descartaban uno por el otro.
        casos = (
            ("Banda - Disco (2017)", "Banda - Disco Dos (Full Album)"),
            ("Banda - II (2017)", "Banda - III (Full Album)"),
            ("Banda - Disco Uno (2017)", "Banda - Disco Uno Parte Dos (Full Album)"),
        )
        for nombre, titulo in casos:
            with self.subTest(titulo):
                self.assertIsNone(self.video_sin_carpeta(nombre, titulo))

    def test_el_titulo_que_junta_banda_y_disco_en_un_solo_segmento_cuenta(self):
        # Defecto: exigir un separador y perder los títulos sin guion ("Banda Disco Uno Full Album 2017"),
        # o dejar que el año y la marca estorben a la comparación del nombre del disco.
        titulos = (
            "BANDA - Disco Uno Full Album 2017",
            "Banda Disco Uno Full Album 2017",
            "🇺🇸 BANDA (Death Metal) - Disco Uno [Full Album] 2017",
            "Banda -\"Disco Uno\" (Full Album)",
            "Banda - Disco Uno ∙ FULL EP ∙ HQ",
        )
        for titulo in titulos:
            with self.subTest(titulo):
                self.assertIsNotNone(self.video_sin_carpeta("Banda - Disco Uno (2017)", titulo))

    def test_una_banda_con_barra_en_el_nombre_sigue_encontrandose(self):
        # Defecto: partir el título también en "/" y no poder volver a juntar la banda "A/B" (carpeta "A B"):
        # esa banda nunca se descartaría aunque su álbum esté completo.
        self.assertIsNotNone(self.video_sin_carpeta("A B - Disco Uno (2017)", "A/B - Disco Uno (Full Album)"))

    def test_un_disco_cuyo_nombre_es_un_anio_no_se_pierde_al_quitar_los_anios(self):
        # Defecto: quitar del título todo número de 4 cifras deja vacío el segmento de un disco llamado "2012".
        self.assertIsNotNone(self.video_sin_carpeta("Banda - 2012 (2012)", "Banda - 2012 (Full Album)"))

    def test_si_medir_el_audio_falla_vale_solo_la_marca_del_titulo_y_se_avisa_una_vez(self):
        # Defecto: `duracion_de_audio` solo atrapaba OSError; cualquier otro fallo de ffprobe (salida cortada,
        # duración "N/A") tumbaba `buscar` entero y el usuario se quedaba sin oferta por una regla que es un extra.
        carpeta = self.con_audio(3240)
        sin_marca = self.resultado("Banda - Disco Uno 2017", "54:03")
        con_marca = self.resultado("Banda - Disco Uno (Full Album)", "54:03")
        fallos = {
            "ffprobe falla": subprocess.CalledProcessError(1, "ffprobe"),
            "ffprobe no está": FileNotFoundError("ffprobe"),
            "salida cortada": json.JSONDecodeError("sin cierre", "{", 1),
            "duración N/A": {"format": {"duration": "N/A"}},
            "duración nula": {"format": {"duration": None}},
            "forma inesperada": {"format": None},
        }
        for nombre, fallo in fallos.items():
            with self.subTest(nombre):
                if isinstance(fallo, Exception):
                    parche = mock.patch.object(pa, "sondear", side_effect=fallo)
                else:
                    parche = mock.patch.object(pa, "sondear", return_value=fallo)
                salida = io.StringIO()
                with parche, contextlib.redirect_stdout(salida):
                    self.assertIsNone(pa.video_del_album(self.CARPETA, [sin_marca], carpeta))
                    self.assertIs(pa.video_del_album(self.CARPETA, [sin_marca, con_marca], carpeta), con_marca)
                self.assertEqual(len(salida.getvalue().strip().splitlines()), 2)  # una línea por llamada

    def test_un_sencillo_con_la_banda_y_el_disco_en_el_titulo_no_cuenta_por_la_duracion(self):
        # Defecto: dar por completo un video de una canción (4:54) porque su título nombra la banda y el
        # disco, aunque el álbum local dure 54 minutos.
        sencillo = self.resultado('BANDA -"Disco Uno" (Official Audio)', "4:54")

        self.assertIsNone(pa.video_del_album(self.CARPETA, [sencillo], self.con_audio(3240)))


DOM_DE_BUSQUEDA = """
<ytd-video-renderer>
  <ytd-thumbnail><ytd-thumbnail-overlay-time-status-renderer hide-time-status="">
    <div class="thumbnail-overlay-badge-shape"><badge-shape aria-label="54 minutos y 3 segundos">
      <div id="d1" class="yt-badge-shape__text"></div></badge-shape></div>
  </ytd-thumbnail-overlay-time-status-renderer></ytd-thumbnail>
  <a id="video-title" title="Banda - Disco Uno (FULL ALBUM) 2017">Banda - Disco Uno (FULL ALBUM) 2017</a>
  <ytd-channel-name><yt-formatted-string id="text"><a href="/@uno">Canal Uno</a></yt-formatted-string></ytd-channel-name>
</ytd-video-renderer>
<ytd-video-renderer>
  <ytd-thumbnail><ytd-thumbnail-overlay-time-status-renderer>
    <badge-shape aria-label="4 minutos y 24 segundos"><div id="d2">  4:24  </div></badge-shape>
  </ytd-thumbnail-overlay-time-status-renderer></ytd-thumbnail>
  <a id="video-title" title="Banda - Disco Uno (Official Audio)">Banda - Disco Uno (Official Audio)</a>
  <ytd-channel-name><yt-formatted-string id="text"><a href="/@dos">Canal Dos</a></yt-formatted-string></ytd-channel-name>
</ytd-video-renderer>
<ytd-video-renderer>
  <a id="video-title" title="Banda - En vivo ahora">Banda - En vivo ahora</a>
  <ytd-channel-name><yt-formatted-string id="text"><a href="/@tres">Canal Tres</a></yt-formatted-string></ytd-channel-name>
</ytd-video-renderer>
<script>setTimeout(() => { document.getElementById('d1').textContent = '54:03'; }, 700);</script>
"""


def lockup_de_video(id_video, titulo, hora, canal, handle):
    """`yt-lockup-view-model` de un video: la estructura real que YouTube sirvió el 2026-12-05, sin svg ni avatares.

    La insignia de la hora lleva id `h-<id>` para que una prueba pueda llenarla tarde, como hace YouTube.
    """
    return f"""
<yt-lockup-view-model class="ytd-item-section-renderer lockup ytLockupViewModelWrapper">
 <div class="ytLockupViewModelHost ytLockupViewModelHorizontal content-id-{id_video} ytLockupViewModelFlexNone">
  <a href="/watch?v={id_video}&amp;list=RD{id_video}&amp;start_radio=1" class="ytLockupViewModelContentImage" tabindex="-1" aria-hidden="true">
   <yt-thumbnail-view-model class="ytThumbnailViewModelHost ytThumbnailViewModelAspectRatio16By9">
    <div class="ytThumbnailViewModelImage"><img class="ytCoreImageHost" alt="" src="/miniatura.jpg"></div>
    <yt-thumbnail-bottom-overlay-view-model class="ytThumbnailBottomOverlayViewModelHost">
     <div class="ytThumbnailBottomOverlayViewModelBadgeContainer"><yt-thumbnail-badge-view-model class="ytThumbnailBadgeViewModelHost">
      <badge-shape class="ytBadgeShapeHost" role="img" aria-label="37 minutos y 34 segundos">
       <div id="h-{id_video}" class="ytBadgeShapeText" aria-hidden="true">{hora}</div></badge-shape>
     </yt-thumbnail-badge-view-model></div>
    </yt-thumbnail-bottom-overlay-view-model>
   </yt-thumbnail-view-model></a>
  <div class="ytLockupViewModelMetadata"><yt-lockup-metadata-view-model class="ytLockupMetadataViewModelHost">
   <div class="ytLockupMetadataViewModelTextContainer">
    <h3 class="ytLockupMetadataViewModelHeadingReset" title="{titulo}"><a href="/watch?v={id_video}" class="ytLockupMetadataViewModelTitle" aria-label="{titulo} 37 minutos"><span role="text">{titulo}</span></a></h3>
    <div class="ytLockupMetadataViewModelMetadata"><yt-content-metadata-view-model class="ytContentMetadataViewModelHost">
     <div class="ytContentMetadataViewModelMetadataRow ytContentMetadataViewModelMetadataRowWrap" role="group">
      <yt-avatar-stack-view-model class="ytAvatarStackViewModelHost"><span class="ytAvatarStackViewModelAvatarStackText"><span><a class="ytAttributedStringLink" href="/@{handle}">{canal}</a></span></span></yt-avatar-stack-view-model>
      <span class="ytContentMetadataViewModelMetadataText" aria-label="675 mil vistas">675&nbsp;k</span></div>
     <div class="ytContentMetadataViewModelMetadataRow" role="group"><span class="ytContentMetadataViewModelMetadataText">Order 'Disco Dos' Here: https://bit.ly/x Digital Downloads/Streaming:&nbsp;...</span></div>
    </yt-content-metadata-view-model></div>
   </div></yt-lockup-metadata-view-model></div>
 </div>
</yt-lockup-view-model>"""


def renderer_de_video(titulo, hora, canal):
    """`ytd-video-renderer` del diseño de siempre, con la misma forma que `DOM_DE_BUSQUEDA`."""
    return f"""
<ytd-video-renderer>
  <ytd-thumbnail><ytd-thumbnail-overlay-time-status-renderer>
    <badge-shape><div class="yt-badge-shape__text">{hora}</div></badge-shape>
  </ytd-thumbnail-overlay-time-status-renderer></ytd-thumbnail>
  <a id="video-title" title="{titulo}">{titulo}</a>
  <ytd-channel-name><yt-formatted-string id="text"><a href="/@x">{canal}</a></yt-formatted-string></ytd-channel-name>
</ytd-video-renderer>"""


def lockup_de_lista(id_lista, titulo, canal, handle):
    """`yt-lockup-view-model` de una lista de reproducción (id `PL...`): la insignia dice "11 videos", no una hora."""
    return f"""
<yt-lockup-view-model class="ytd-item-section-renderer lockup ytLockupViewModelWrapper">
 <div class="ytLockupViewModelHost ytLockupViewModelHorizontal ytLockupViewModelCollectionStack2 content-id-{id_lista} ytLockupViewModelFlexNone">
  <a href="/watch?v=ccccccccc3c&amp;list={id_lista}" class="ytLockupViewModelContentImage" tabindex="-1" aria-hidden="true">
   <yt-collection-thumbnail-view-model class="ytCollectionThumbnailViewModelHost"><yt-collections-stack>
    <yt-thumbnail-view-model class="ytThumbnailViewModelHost">
     <div class="ytThumbnailViewModelImage"><img class="ytCoreImageHost" alt="" src="/miniatura.jpg"></div>
     <yt-thumbnail-overlay-badge-view-model class="ytThumbnailOverlayBadgeViewModelHost"><yt-thumbnail-badge-view-model>
      <badge-shape class="ytBadgeShapeHost"><div class="ytBadgeShapeText">11 videos</div></badge-shape>
     </yt-thumbnail-badge-view-model></yt-thumbnail-overlay-badge-view-model>
    </yt-thumbnail-view-model></yt-collections-stack></yt-collection-thumbnail-view-model></a>
  <div class="ytLockupViewModelMetadata"><yt-lockup-metadata-view-model class="ytLockupMetadataViewModelHost">
   <div class="ytLockupMetadataViewModelTextContainer">
    <h3 class="ytLockupMetadataViewModelHeadingReset" title="{titulo}"><a href="/watch?v=ccccccccc3c&amp;list={id_lista}" class="ytLockupMetadataViewModelTitle"><span role="text">{titulo}</span></a></h3>
    <div class="ytLockupMetadataViewModelMetadata"><yt-content-metadata-view-model class="ytContentMetadataViewModelHost">
     <div class="ytContentMetadataViewModelMetadataRow" role="group"><span><a class="ytAttributedStringLink" href="/@{handle}">{canal}</a></span> <span><a class="ytAttributedStringLink" href="/@{handle}">Playlist</a></span></div>
     <div class="ytContentMetadataViewModelMetadataRow" role="group"><a class="ytAttributedStringLink" href="/watch?v=ccccccccc3c&amp;list={id_lista}">Disco Uno · 4:53</a></div>
    </yt-content-metadata-view-model></div>
   </div></yt-lockup-metadata-view-model></div>
 </div>
</yt-lockup-view-model>"""


class PaginaRealTestCase(unittest.TestCase):
    """Base de las pruebas que corren el JS contra un Chromium real, con HTML propio (sin red)."""

    def en_pagina_real(self, html, accion):
        try:
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("sin Playwright")
        with sync_playwright() as playwright:
            try:
                navegador = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                self.skipTest(f"sin Chromium: {exc}")
            try:
                pagina = navegador.new_page()
                pagina.set_content(html)
                return accion(pagina)
            finally:
                navegador.close()


class TestLeerLaBusquedaDeYouTube(PaginaRealTestCase):
    """El navegador que ya saca la captura también lee los resultados (sin abrir otro)."""

    def pagina_real(self, html):
        return self.en_pagina_real(html, lambda pagina: pa.leer_resultados(pagina, timeout_ms=3000))

    def test_lee_titulo_duracion_y_canal_y_espera_a_una_duracion_que_llega_tarde(self):
        # Defecto: leer los videos antes de que YouTube ponga la duración (sale vacía y la regla del
        # 80 % nunca se cumple), o confundir el texto accesible "54 minutos y 3 segundos" con la duración.
        resultados = self.pagina_real(DOM_DE_BUSQUEDA)

        self.assertEqual(resultados, [
            {"titulo": "Banda - Disco Uno (FULL ALBUM) 2017", "duracion": "54:03", "canal": "Canal Uno"},
            {"titulo": "Banda - Disco Uno (Official Audio)", "duracion": "4:24", "canal": "Canal Dos"},
            {"titulo": "Banda - En vivo ahora", "duracion": "", "canal": "Canal Tres"},
        ])

    def test_lee_los_videos_del_diseno_lockup_y_no_las_listas(self):
        # Defecto: en el diseño `yt-lockup-view-model` (visto en ~2 de 22 visitas) no se leía nada, y leer
        # una lista "[FULL ALBUM]" como si fuera un video descartaría un álbum por una lista de canciones.
        html = (
            lockup_de_lista("PLxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "Banda [FULL ALBUM] (2017)", "CANAL UNO", "canaluno")
            + lockup_de_video("aaaaaaaaaa1", "BANDA - Disco Dos [FULL ALBUM STREAM]", "37:34", "SelloRecords", "sellorecords")
            + lockup_de_lista("OLAK5uy_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "Disco Uno", "Banda", "banda")
            + lockup_de_video("-bbbbbbbbb2", "Banda - Disco Uno (FULL ALBUM) 2017", "1:08:51", "Canal Dos", "canaldos")
        )

        resultados = self.pagina_real(html)

        self.assertEqual(resultados, [
            {"titulo": "BANDA - Disco Dos [FULL ALBUM STREAM]", "duracion": "37:34", "canal": "SelloRecords"},
            {"titulo": "Banda - Disco Uno (FULL ALBUM) 2017", "duracion": "1:08:51", "canal": "Canal Dos"},
        ])

    def test_mezcla_los_dos_disenos_en_el_orden_de_la_pagina(self):
        # Defecto: leer solo uno de los dos diseños cuando YouTube sirve los dos en la misma página, o
        # devolverlos agrupados por diseño (el orden es el ranking de YouTube).
        html = (
            renderer_de_video("Banda - Disco Uno (Official Audio)", "4:24", "Canal Uno")
            + lockup_de_video("aaaaaaaaaa1", "Banda - Disco Uno (Full Album Stream)", "37:34", "Canal Lockup", "lockup")
            + renderer_de_video("Banda - Disco Tres (Official Audio)", "3:10", "Canal Tres")
        )

        titulos = [r["titulo"] for r in self.pagina_real(html)]

        self.assertEqual(titulos, [
            "Banda - Disco Uno (Official Audio)",
            "Banda - Disco Uno (Full Album Stream)",
            "Banda - Disco Tres (Official Audio)",
        ])

    def test_espera_a_la_hora_de_un_lockup_que_llega_tarde(self):
        # Defecto: leer el lockup antes de que YouTube ponga la hora (sale "" y la regla del 80 % no se cumple).
        html = lockup_de_video("-bbbbbbbbb2", "Banda - Disco Uno (2017)", "", "Canal", "canal") + """
<script>setTimeout(() => { document.getElementById('h--bbbbbbbbb2').textContent = '54:03'; }, 700);</script>"""

        resultados = self.pagina_real(html)

        self.assertEqual(resultados, [{"titulo": "Banda - Disco Uno (2017)", "duracion": "54:03", "canal": "Canal"}])

    def test_una_pagina_de_solo_listas_no_cuenta_como_con_resultados(self):
        # Defecto: tomar una lista por un video y devolver su título como resultado (falso "ya está en YouTube").
        html = lockup_de_lista("PLxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "Banda - Disco Uno [FULL ALBUM]", "Alguien", "alguien")

        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.pagina_real(html), [])


class TestEsperarResultados(PaginaRealTestCase):
    """La captura espera a que YouTube muestre videos, sea cual sea el diseño que sirva."""

    def test_acaba_en_cuanto_hay_un_lockup_de_video_sin_ytd_video_renderer(self):
        # Defecto: esperar solo `ytd-video-renderer` deja 20 s de espera inútil en el diseño lockup (visita medida: 22,4 s).
        html = lockup_de_lista("PLxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "Una lista", "A", "a") + lockup_de_video("aaaaaaaaaa1", "Un video", "4:57", "B", "b")

        def accion(pagina):
            # El reloj arranca aquí: lanzar Chromium y abrir la página no cuentan para el límite.
            inicio = time.monotonic()
            hay = pa.esperar_resultados(pagina, timeout_ms=15000)
            return hay, time.monotonic() - inicio

        hay, segundos = self.en_pagina_real(html, accion)

        self.assertTrue(hay)
        self.assertLess(segundos, 5)

    def test_con_solo_listas_se_acaba_el_tiempo_y_devuelve_false(self):
        # Defecto: darse por servido con una lista de reproducción y capturar una página a medio cargar.
        html = lockup_de_lista("PLxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "Una lista", "A", "a")

        self.assertFalse(self.en_pagina_real(html, lambda pagina: pa.esperar_resultados(pagina, timeout_ms=500)))


DOM_DE_BUSQUEDA_QUE_CRECE = """
<style>ytd-video-renderer { display: block; height: 400px; }</style>
<div id="lista"></div>
<script>
let total = 0;
const agregar = (cuantos) => {
  for (let i = 0; i < cuantos; i++, total++) {
    const r = document.createElement('ytd-video-renderer');
    r.innerHTML = '<ytd-thumbnail-overlay-time-status-renderer>4:24</ytd-thumbnail-overlay-time-status-renderer>'
      + '<a id="video-title" title="Banda - Cancion ' + total + '">x</a><ytd-channel-name><a>Canal</a></ytd-channel-name>';
    document.getElementById('lista').appendChild(r);
  }
};
agregar(14);
// Como YouTube: al llegar al final de la página carga otros 10 resultados.
window.addEventListener('scroll', () => {
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 50 && total < 80) {
    setTimeout(() => agregar(10), 150);
  }
});
</script>
"""


class TestCargarMasResultados(PaginaRealTestCase):
    """Bajar la página carga más resultados: el ranking de YouTube varía y el álbum completo no siempre sale entre los ~14 primeros."""

    def pagina_falsa(self, conteos, falla_al_bajar=None, no_carga_mas=False):
        pagina = mock.MagicMock()
        pendientes = iter(conteos)

        def evaluar(js, *args):
            if js == pa.CONTAR_VIDEOS_JS:
                return next(pendientes)
            if "scrollTo" in js and falla_al_bajar is not None:
                raise falla_al_bajar
            return None

        pagina.evaluate.side_effect = evaluar
        if no_carga_mas:
            pagina.wait_for_function.side_effect = playwright_api.TimeoutError("no cargó más")
        return pagina

    def bajadas(self, pagina):
        return [c for c in pagina.evaluate.call_args_list if "scrollTo" in str(c.args[0])]

    def test_baja_hasta_juntar_el_objetivo(self):
        # Defecto: quedarse con los ~14 primeros resultados (en 5 de 10 visitas medidas no salía el álbum completo).
        pagina = self.pagina_falsa([14, 24, 34, 44])

        cantidad = pa.cargar_mas_resultados(pagina, objetivo=40)

        self.assertEqual(cantidad, 44)
        self.assertEqual(len(self.bajadas(pagina)), 3)

    def test_no_baja_si_ya_hay_suficientes(self):
        # Defecto: gastar segundos bajando una página que ya tiene el objetivo.
        pagina = self.pagina_falsa([45])

        self.assertEqual(pa.cargar_mas_resultados(pagina, objetivo=40), 45)
        self.assertEqual(self.bajadas(pagina), [])

    def test_se_detiene_si_youtube_no_carga_mas(self):
        # Defecto: seguir bajando (y esperando) cuando la búsqueda ya no tiene más resultados.
        pagina = self.pagina_falsa([14, 14, 14, 14], no_carga_mas=True)

        self.assertEqual(pa.cargar_mas_resultados(pagina, objetivo=40), 14)
        self.assertEqual(len(self.bajadas(pagina)), 1)

    def test_las_bajadas_tienen_tope_aunque_youtube_traiga_pocos_por_vez(self):
        # Defecto: un bucle sin tope que deja la oferta esperando minutos si YouTube suma 2 por bajada.
        pagina = self.pagina_falsa(range(14, 100, 2))

        pa.cargar_mas_resultados(pagina, objetivo=40, max_bajadas=3)

        self.assertEqual(len(self.bajadas(pagina)), 3)

    def test_un_fallo_al_bajar_no_se_propaga(self):
        # Defecto: un error de Playwright al bajar la página tumba la oferta, que sin esto sale con la captura sola.
        pagina = self.pagina_falsa([14, 14], falla_al_bajar=playwright_api.Error("la página se cerró"))

        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pa.cargar_mas_resultados(pagina, objetivo=40), 14)

    def test_una_respuesta_que_no_es_un_numero_no_rompe(self):
        # Defecto: comparar con el objetivo algo que no es un número (la página navegó) y morir con TypeError.
        pagina = self.pagina_falsa([None])

        self.assertEqual(pa.cargar_mas_resultados(pagina, objetivo=40), 0)
        self.assertEqual(self.bajadas(pagina), [])

    def test_en_un_navegador_real_baja_hasta_el_objetivo_y_los_resultados_se_leen(self):
        # Defecto: un scroll o una espera que no disparan la carga de YouTube (el JS nunca se había corrido de verdad).
        def accion(pagina):
            cantidad = pa.cargar_mas_resultados(pagina, objetivo=40, espera_ms=3000)
            return cantidad, pa.leer_resultados(pagina, timeout_ms=3000)

        cantidad, resultados = self.en_pagina_real(DOM_DE_BUSQUEDA_QUE_CRECE, accion)

        self.assertGreaterEqual(cantidad, 40)
        self.assertLess(cantidad, 80)
        self.assertEqual(len(resultados), cantidad)
        self.assertEqual(resultados[39]["titulo"], "Banda - Cancion 39")

    def test_en_un_navegador_real_se_detiene_si_no_hay_mas(self):
        # Defecto: esperar para siempre en una búsqueda corta (el tope de bajadas y de espera deben cortar).
        html = renderer_de_video("Banda - Una", "4:24", "Canal") * 3

        def accion(pagina):
            # El reloj arranca aquí: lanzar Chromium y abrir la página no cuentan para el límite.
            inicio = time.monotonic()
            cantidad = pa.cargar_mas_resultados(pagina, objetivo=40, espera_ms=400)
            return cantidad, time.monotonic() - inicio

        cantidad, segundos = self.en_pagina_real(html, accion)

        self.assertEqual(cantidad, 3)
        self.assertLess(segundos, 4)


class TestCapturarBusqueda(unittest.TestCase):
    """`capturar_busqueda` devuelve la captura de siempre y, con ella, lo que dice la búsqueda."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.registro = []  # el orden en que la página recibió captura, lecturas y bajadas
        self.lecturas = []  # lo que devuelve cada lectura de resultados (o el error que lanza)
        self.conteos = iter([99] * 20)  # 99 videos cargados: no hace falta bajar
        self.pagina = mock.MagicMock()
        self.pagina.screenshot.side_effect = self.sacar_captura
        self.pagina.evaluate.side_effect = self.evaluar
        self.navegador = mock.MagicMock()
        self.navegador.new_page.return_value = self.pagina
        self.playwright = mock.MagicMock()
        self.playwright.chromium.launch.return_value = self.navegador
        falso = mock.MagicMock()
        falso.return_value.__enter__.return_value = self.playwright
        for parche in (
            mock.patch.object(playwright_api, "sync_playwright", falso),
            mock.patch.object(pa, "DIR_CAPTURAS", self.tmp / "capturas"),
        ):
            parche.start()
            self.addCleanup(parche.stop)
        self.uploader = SimpleNamespace(
            build_preview_title=lambda carpeta, repertorio: "Banda - Disco Uno (Full Album)",
            cargar_repertorio=lambda: None,
        )

    def sacar_captura(self, path):
        self.registro.append("captura")
        Path(path).write_bytes(b"png")

    def evaluar(self, js, *args):
        if js == pa.LEER_RESULTADOS_JS:
            self.registro.append("lectura")
            leido = self.lecturas.pop(0) if self.lecturas else []
            if isinstance(leido, Exception):
                raise leido
            return leido
        if js == pa.CONTAR_VIDEOS_JS:
            return next(self.conteos)
        if "scrollTo" in js:
            self.registro.append("bajada")
            if isinstance(self.falla_al_bajar, Exception):
                raise self.falla_al_bajar
        return None

    falla_al_bajar = None

    def capturar(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return pa.capturar_busqueda(Path("Banda - Disco Uno (2017)"), self.uploader)

    def test_devuelve_la_captura_el_titulo_y_los_resultados_con_un_solo_navegador(self):
        # Defecto: leer los resultados en un segundo navegador, o perder la captura al leerlos.
        leidos = [{"titulo": "Banda - Disco Uno (FULL ALBUM)", "duracion": "54:03", "canal": "Canal"}]
        self.lecturas = [leidos, leidos]

        captura, titulo, resultados = self.capturar()

        self.assertEqual(titulo, "Banda - Disco Uno (Full Album)")
        self.assertTrue(captura.is_file())
        self.assertEqual(resultados, leidos)
        self.assertEqual(self.playwright.chromium.launch.call_count, 1)

    def test_si_no_se_pueden_leer_los_resultados_la_captura_se_devuelve_igual(self):
        # Defecto: un fallo al leer los videos tumba la oferta entera, que hoy solo necesita la captura.
        self.lecturas = [playwright_api.Error("la página cambió")] * 2

        captura, titulo, resultados = self.capturar()

        self.assertTrue(captura.is_file())
        self.assertEqual(resultados, [])

    def test_sin_con_resultados_no_lee_ni_baja_la_pagina_y_devuelve_la_captura(self):
        # Defecto: `verificar` no usa los resultados y pagaba igual la lectura, las bajadas y la segunda
        # lectura; con la opción apagada solo debe salir la captura de siempre.
        with mock.patch.object(pa, "leer_resultados") as leer, \
                mock.patch.object(pa, "cargar_mas_resultados") as cargar_mas:
            with contextlib.redirect_stdout(io.StringIO()):
                captura, titulo, resultados = pa.capturar_busqueda(
                    Path("Banda - Disco Uno (2017)"), self.uploader, con_resultados=False
                )

        leer.assert_not_called()
        cargar_mas.assert_not_called()
        self.assertEqual(self.registro, ["captura"])
        self.assertTrue(captura.is_file())
        self.assertEqual((titulo, resultados), ("Banda - Disco Uno (Full Album)", []))

    def test_la_captura_se_toma_antes_de_bajar_la_pagina(self):
        # Defecto: capturar después de bajar cambia la foto de la oferta (saldría el final de la página, no los primeros resultados).
        primeros = [{"titulo": "Banda - Otra", "duracion": "4:00", "canal": "x"}]
        self.lecturas = [primeros, primeros]
        self.conteos = iter([14, 24, 34, 44])

        self.capturar()

        self.assertEqual(self.registro[0], "captura")
        self.assertEqual(self.registro.count("bajada"), 3)
        self.assertLess(self.registro.index("captura"), self.registro.index("bajada"))

    def test_devuelve_lo_leido_despues_de_bajar(self):
        # Defecto: leer solo antes de bajar y no ver el álbum completo que YouTube pone más abajo (detección medida: 3 de 10).
        sin_el_album = [{"titulo": "Banda - Otra", "duracion": "4:00", "canal": "x"}]
        con_el_album = sin_el_album + [{"titulo": "Banda - Disco Uno (FULL ALBUM) 2017", "duracion": "54:03", "canal": "y"}]
        self.lecturas = [sin_el_album, con_el_album]
        self.conteos = iter([14, 24, 44])

        _, _, resultados = self.capturar()

        self.assertEqual(resultados, con_el_album)

    def test_si_bajar_falla_se_devuelve_lo_ya_leido(self):
        # Defecto: un fallo al bajar la página borra los resultados leídos antes o tumba la oferta.
        leidos = [{"titulo": "Banda - Disco Uno (FULL ALBUM)", "duracion": "54:03", "canal": "x"}]
        self.lecturas = [leidos, leidos]
        self.conteos = iter([14, 14])
        self.falla_al_bajar = playwright_api.Error("la página se cerró")

        captura, _, resultados = self.capturar()

        self.assertTrue(captura.is_file())
        self.assertEqual(resultados, leidos)

    def test_si_la_lectura_de_despues_falla_se_conserva_la_primera(self):
        # Defecto: reemplazar lo ya leído por una lista vacía cuando la segunda lectura falla.
        leidos = [{"titulo": "Banda - Disco Uno (FULL ALBUM)", "duracion": "54:03", "canal": "x"}]
        self.lecturas = [leidos, playwright_api.Error("la página cambió")]
        self.conteos = iter([14, 24, 44])

        _, _, resultados = self.capturar()

        self.assertEqual(resultados, leidos)

    def test_no_baja_si_la_primera_lectura_no_trajo_videos(self):
        # Defecto: gastar segundos bajando una página que no mostró nada legible (bloqueada, otro diseño).
        self.lecturas = [[]]

        captura, _, resultados = self.capturar()

        self.assertTrue(captura.is_file())
        self.assertEqual(resultados, [])
        self.assertNotIn("bajada", self.registro)

    def test_espera_los_primeros_resultados_de_cualquiera_de_los_dos_disenos(self):
        # Defecto: esperar solo `ytd-video-renderer` y perder 20 s con el diseño lockup antes de capturar.
        self.capturar()

        esperas = [c.args[0] for c in self.pagina.wait_for_function.call_args_list]
        self.assertIn(pa.HAY_VIDEOS_JS, esperas)
        self.pagina.wait_for_selector.assert_not_called()


class TestAlbumYaEnYouTube(unittest.TestCase):
    """`buscar` aparta a Ya en YouTube/ el álbum que ya está completo en YouTube y ofrece otro del mismo turno."""

    popularidad = TestColaAlternada.popularidad
    poner_turno = TestColaAlternada.poner_turno
    turno_guardado = TestColaAlternada.turno_guardado
    filas_de_turnos = TestColaAlternada.filas_de_turnos
    A, B, C = "Banda A - Disco A (2025)", "Banda B - Disco B (2024)", "Banda C - Disco C (2023)"

    def setUp(self):
        TestPreguntarAntesDeRenderizar.setUp(self)
        self.turno_json = pa.DIR_AGENTE / "turno_cola.json"
        self.turnos_tsv = pa.DIR_AGENTE / "turnos_cola.tsv"
        for nombre in (self.A, self.B, self.C):
            (self.album / nombre).mkdir()
        self.visitadas = []
        self.en_youtube = set()

    def video_completo(self, nombre):
        return {"titulo": f"{nombre.split(' (')[0]} (FULL ALBUM) 2025", "duracion": "54:03", "canal": "Canal"}

    def capturar(self, carpeta, uploader=None):
        nombre = Path(carpeta).name
        self.visitadas.append(nombre)
        resultados = [{"titulo": "Otra Banda - Una canción (Official Audio)", "duracion": "4:24", "canal": "x"}]
        if nombre in self.en_youtube:
            resultados.append(self.video_completo(nombre))
        return None, "busqueda", resultados

    def buscar(self, **kwargs):
        with mock.patch.object(pa, "capturar_busqueda", side_effect=self.capturar), \
                mock.patch.object(pa, "sondear", return_value=None):
            return pa.buscar(**kwargs)

    def test_aparta_el_album_y_ofrece_el_siguiente_del_mismo_turno(self):
        # Defecto: gastar el turno con el álbum descartado (el turno salta de "nuevo" a popular) o
        # anotar en turnos_cola.tsv un álbum que nunca se ofreció.
        self.poner_turno("nuevo")
        self.en_youtube = {self.A}

        resultado = self.buscar()

        self.assertEqual(resultado["album"], self.B)
        self.assertEqual(resultado["ya_en_youtube"], [{
            "album": self.A, "video": self.video_completo(self.A)["titulo"], "duracion": "54:03",
            "destino": str(pa.DIR_YA_EN_YOUTUBE / self.A),
        }])
        self.assertTrue((pa.DIR_YA_EN_YOUTUBE / self.A).is_dir())
        self.assertFalse((self.album / self.A).exists())
        self.assertEqual(self.visitadas, [self.A, self.B])
        self.assertEqual(self.turno_guardado(), "metal_tracker")
        (fila,) = self.filas_de_turnos()
        self.assertEqual(fila[1:], ["nuevo", "0", self.B])

    def test_en_el_turno_popular_el_apartado_no_gasta_el_turno_y_la_fila_es_la_del_ofrecido(self):
        # Defecto: la fila del registro de turnos dice "popular" para un álbum que se descartó, y el
        # que se ofrece después (sin descargas) queda anotado con el lado equivocado.
        self.poner_turno("popular")
        self.popularidad(Banda_C=500)
        self.en_youtube = {self.C}

        resultado = self.buscar()

        self.assertEqual(self.visitadas, [self.C, self.A])
        self.assertEqual((resultado["album"], resultado["turno"]), (self.A, "nuevo"))
        self.assertEqual(self.turno_guardado(), "nuevo")
        (fila,) = self.filas_de_turnos()
        self.assertEqual(fila[1:], ["nuevo", "0", self.A])

    def test_un_album_que_no_esta_en_youtube_se_ofrece_como_siempre_con_la_lista_vacia(self):
        # Defecto: la clave ya_en_youtube falta cuando no hay nada que apartar y el servicio falla al leerla.
        resultado = self.buscar()

        self.assertEqual(resultado["album"], self.A)
        self.assertEqual(resultado["ya_en_youtube"], [])
        self.assertFalse(pa.DIR_YA_EN_YOUTUBE.exists())

    def test_apartar_tiene_tope_y_al_llegar_a_el_se_ofrece_el_ultimo_encontrado(self):
        # Defecto: sin tope, una cola llena de álbumes ya publicados deja la búsqueda minutos
        # abriendo YouTube y el usuario sin pregunta.
        self.poner_turno("nuevo")
        self.en_youtube = {self.A, self.B, self.C}

        with mock.patch.object(pa, "MAX_APARTADOS_YA_EN_YOUTUBE", 2):
            resultado = self.buscar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["album"], self.C)
        self.assertEqual([a["album"] for a in resultado["ya_en_youtube"]], [self.A, self.B])
        self.assertTrue((self.album / self.C).is_dir())
        self.assertEqual(self.visitadas, [self.A, self.B, self.C])
        self.assertEqual(len(self.filas_de_turnos()), 1)

    def test_si_se_acaban_los_albumes_devuelve_sin_albumes_con_lo_apartado_y_sin_gastar_el_turno(self):
        # Defecto: perder el aviso de lo apartado cuando no queda nada que ofrecer, o gastar el turno sin oferta.
        self.poner_turno("nuevo")
        self.en_youtube = {self.A, self.B, self.C}

        resultado = self.buscar()

        self.assertEqual(resultado["motivo"], "sin_albumes")
        self.assertEqual([a["album"] for a in resultado["ya_en_youtube"]], [self.A, self.B, self.C])
        self.assertEqual(self.turno_guardado(), "nuevo")
        self.assertEqual(self.filas_de_turnos(), [])

    def test_un_album_que_no_se_pudo_mover_se_ofrece_y_se_informa_del_error(self):
        # Defecto: dar por apartado un álbum que sigue en su carpeta (el aviso diría "Aparté" y mentiría),
        # o volver a abrir YouTube con él en cada vuelta.
        self.en_youtube = {self.A}
        archivo = self.tmp / "archivo"
        archivo.write_text("no es una carpeta", encoding="utf-8")

        with mock.patch.object(pa, "DIR_YA_EN_YOUTUBE", archivo / "Ya en YouTube"):
            resultado = self.buscar()

        self.assertEqual(resultado["album"], self.A)
        (apartado,) = resultado["ya_en_youtube"]
        self.assertIn("error", apartado)
        self.assertNotIn("destino", apartado)
        self.assertTrue((self.album / self.A).is_dir())

    def test_si_medir_el_audio_falla_buscar_ofrece_el_album_igual(self):
        # Defecto: un fallo de ffprobe distinto de OSError al medir el álbum local abortaba toda la búsqueda
        # (no había oferta ni aviso) por una comprobación que antes de la regla de la duración no existía.
        (self.album / self.A / "01. pista.flac").write_bytes(b"x")
        sin_marca = {"titulo": "Banda A - Disco A (Official Audio)", "duracion": "54:03", "canal": "x"}
        visitadas = []

        def capturar(carpeta, uploader=None):
            visitadas.append(Path(carpeta).name)
            return None, "busqueda", [sin_marca]

        with mock.patch.object(pa, "capturar_busqueda", side_effect=capturar), \
                mock.patch.object(pa, "sondear", side_effect=subprocess.CalledProcessError(1, "ffprobe")), \
                contextlib.redirect_stdout(io.StringIO()):
            resultado = pa.buscar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["album"], self.A)
        self.assertEqual(resultado["ya_en_youtube"], [])
        self.assertTrue((self.album / self.A).is_dir())

    @property
    def registro_ya_en_youtube(self):
        return pa.DIR_AGENTE / pa.ARCHIVO_YA_EN_YOUTUBE

    def test_cada_apartado_se_anota_con_el_titulo_sin_tabuladores_ni_saltos_de_linea(self):
        # Defecto: un título de YouTube con tabulador o salto de línea parte la fila de `ya_en_youtube.tsv`
        # en más columnas o en dos filas y el lector entrega basura.
        self.poner_turno("nuevo")
        self.en_youtube = {self.A, self.B}
        sucio = lambda nombre: {"titulo": f"{nombre.split(' (')[0]}\t(FULL\nALBUM)\r", "duracion": "54:03", "canal": "x"}

        with mock.patch.object(self, "video_completo", sucio):
            self.buscar()

        lineas = self.registro_ya_en_youtube.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lineas), 2)
        fecha, album, video, duracion, destino = lineas[0].split("\t")
        self.assertRegex(fecha, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")
        self.assertEqual((album, duracion, destino), (self.A, "54:03", str(pa.DIR_YA_EN_YOUTUBE / self.A)))
        self.assertEqual(video, "Banda A - Disco A (FULL ALBUM) ")
        self.assertEqual([fila["album"] for fila in pa.leer_ya_en_youtube()], [self.A, self.B])

    def test_el_apartado_se_anota_antes_de_la_siguiente_visita_a_youtube(self):
        # Defecto: dejar el aviso para el resultado final de `buscar`: si el proceso muere a mitad de las
        # visitas (reinicio, tiempo agotado), el álbum ya movido queda en Ya en YouTube/ sin que nadie lo sepa.
        self.poner_turno("nuevo")
        self.en_youtube = {self.A}
        filas_en_cada_visita = []
        capturar_normal = self.capturar

        def capturar(carpeta, uploader=None):
            filas_en_cada_visita.append([fila["album"] for fila in pa.leer_ya_en_youtube()])
            return capturar_normal(carpeta, uploader)

        with mock.patch.object(self, "capturar", capturar):
            self.buscar()

        self.assertEqual(filas_en_cada_visita, [[], [self.A]])

    def test_un_album_que_no_se_pudo_mover_no_se_anota(self):
        # Defecto: anotar como "ya en YouTube" un álbum que sigue en su carpeta de la cola: el aviso
        # diría que se apartó algo que no se movió.
        self.en_youtube = {self.A}
        archivo = self.tmp / "archivo"
        archivo.write_text("no es una carpeta", encoding="utf-8")

        with mock.patch.object(pa, "DIR_YA_EN_YOUTUBE", archivo / "Ya en YouTube"):
            self.buscar()

        self.assertFalse(self.registro_ya_en_youtube.exists())
        self.assertEqual(pa.leer_ya_en_youtube(), [])

    def test_sin_nada_en_youtube_no_se_crea_el_registro_y_leerlo_da_lista_vacia(self):
        # Defecto: fallar al leer un registro que todavía no existe (el servicio lo lee al arrancar).
        self.buscar()

        self.assertFalse(self.registro_ya_en_youtube.exists())
        self.assertEqual(pa.leer_ya_en_youtube(), [])

    def test_leer_el_registro_devuelve_las_filas_en_orden_con_sus_cinco_campos(self):
        # Defecto: perder el orden del archivo o una columna vacía (un video sin duración) al leerlo.
        pa.DIR_AGENTE.mkdir(parents=True, exist_ok=True)
        self.registro_ya_en_youtube.write_text(
            "2026-12-05T10:00:00-05:00\tBanda A - Disco A (2025)\tBanda A (FULL ALBUM)\t54:03\t/ruta/A\n"
            "\n"
            "2026-12-05T10:01:00-05:00\tBanda B - Disco B (2024)\tBanda B (FULL ALBUM)\t\tmetal_tracker:7\n",
            encoding="utf-8",
        )

        self.assertEqual(pa.leer_ya_en_youtube(), [
            {"fecha": "2026-12-05T10:00:00-05:00", "album": "Banda A - Disco A (2025)",
             "video": "Banda A (FULL ALBUM)", "duracion": "54:03", "destino": "/ruta/A"},
            {"fecha": "2026-12-05T10:01:00-05:00", "album": "Banda B - Disco B (2024)",
             "video": "Banda B (FULL ALBUM)", "duracion": "", "destino": "metal_tracker:7"},
        ])

    def test_si_no_se_puede_escribir_el_registro_el_album_se_aparta_y_se_ofrece_igual(self):
        # Defecto: dejar que un disco o un permiso rompan `buscar` por una anotación que es solo el aviso
        # de lo ya movido: el usuario se quedaría sin oferta con el álbum ya en Ya en YouTube/.
        self.poner_turno("nuevo")
        self.en_youtube = {self.A}
        self.registro_ya_en_youtube.mkdir(parents=True)  # abrirlo para agregar da IsADirectoryError

        resultado = self.buscar()

        self.assertEqual(resultado["album"], self.B)
        self.assertEqual([a["album"] for a in resultado["ya_en_youtube"]], [self.A])
        self.assertTrue((pa.DIR_YA_EN_YOUTUBE / self.A).is_dir())

    def test_un_apartado_que_no_se_pudo_anotar_va_marcado_en_el_resultado(self):
        # Defecto: el servicio avisa desde el registro; si la fila no se escribió y el resultado no lo dice,
        # el álbum queda en Ya en YouTube/ sin que el usuario se entere.
        self.poner_turno("nuevo")
        self.en_youtube = {self.A}
        self.registro_ya_en_youtube.mkdir(parents=True)  # abrirlo para agregar da IsADirectoryError

        resultado = self.buscar()

        self.assertIs(resultado["ya_en_youtube"][0].get("sin_anotar"), True)

    def test_un_apartado_anotado_no_va_marcado_como_sin_anotar(self):
        # Defecto: marcar todo como sin anotar, y el servicio lo avisaría dos veces (registro y resultado).
        self.poner_turno("nuevo")
        self.en_youtube = {self.A}

        resultado = self.buscar()

        self.assertNotIn("sin_anotar", resultado["ya_en_youtube"][0])

    def test_un_registro_que_no_se_puede_leer_no_se_confunde_con_uno_vacio(self):
        # Defecto: un error de lectura devuelve [] como un registro vacío; el servicio cree que el archivo se
        # reemplazó, pone su contador en 0 y reenvía todo el historial de apartados.
        self.registro_ya_en_youtube.mkdir(parents=True)  # leerlo da IsADirectoryError

        self.assertIsNone(pa.leer_ya_en_youtube())

    def test_un_titulo_con_separador_de_linea_unicode_no_parte_la_fila(self):
        # Defecto: leer con splitlines(), que corta en U+2028 y otros separadores que la escritura no limpia, y
        # sale un aviso de más con las columnas corridas.
        pa.anotar_ya_en_youtube({"album": "Banda - Disco (2020)", "video": "Banda\u2028Disco (Full Album)",
                                 "duracion": "40:00", "destino": "/ruta"})

        filas = pa.leer_ya_en_youtube()

        self.assertEqual(len(filas), 1)
        self.assertEqual(filas[0]["destino"], "/ruta")

    def test_en_el_modo_aleatorio_tambien_aparta_lo_que_ya_esta_en_youtube(self):
        # Defecto: aplicar el filtro solo a la rotación y ofrecer al azar un álbum que ya está completo.
        self.en_youtube = {self.A, self.B}

        with mock.patch.object(pa.random, "shuffle", side_effect=lambda lista: None):
            resultado = self.buscar(aleatorio=True)

        self.assertEqual(resultado["album"], self.C)
        self.assertEqual({a["album"] for a in resultado["ya_en_youtube"]}, {self.A, self.B})
        self.assertNotIn("turno", resultado)
        self.assertEqual(self.filas_de_turnos(), [])


class TestRetomar(unittest.TestCase):
    """Una sesión nueva retoma lo que dejó otra: renders en curso y álbumes sin aprobar."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        # Un nombre propio, para no confundirse con un render real de la máquina.
        self.proceso = f"render_falso_{self.tmp.name}.py"
        self.parches = [
            mock.patch.object(pa, "PROCESO_RENDER", self.proceso),
            mock.patch.object(pa, "SSD_TEMP_DIR", self.tmp / "temp_render"),
            mock.patch.object(pa, "DIR_RENDERIZANDO", self.tmp / "Renderizando"),
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "pendientes.json"),
        ]
        for parche in self.parches:
            parche.start()
        self.procesos = []

    def tearDown(self):
        for proceso in self.procesos:
            proceso.kill()
            proceso.wait()
        for parche in self.parches:
            parche.stop()
        shutil.rmtree(self.tmp)

    def lanzar_render_falso(self, segundos):
        proceso = subprocess.Popen(
            [sys.executable, "-c", f"import time; time.sleep({segundos})", str(self.tmp / self.proceso)]
        )
        self.procesos.append(proceso)
        return proceso

    def test_estado_lista_los_albumes_renderizados_que_esperan_aprobacion(self):
        listo = self.tmp / "Renderizando" / "Banda - Listo"
        listo.mkdir(parents=True)
        (listo / "Banda - Listo.mp4").write_bytes(b"video")
        (self.tmp / "Renderizando" / "Banda - Sin video").mkdir()

        resultado = pa.estado()

        self.assertEqual(resultado["por_aprobar"], [str(listo)])
        self.assertFalse(resultado["render_en_curso"])

    def test_renderizar_sin_el_ssd_montado_no_renderiza(self):
        with mock.patch.object(pa, "RENDER_SSD_DIR", self.tmp), mock.patch.object(
            pa.subprocess, "run", side_effect=AssertionError("lanzó un render")
        ):
            resultado = pa.renderizar()
        self.assertEqual(resultado["motivo"], "disco_no_disponible")

    def test_renderizar_no_lanza_otro_render_si_ya_hay_uno(self):
        self.lanzar_render_falso(30)
        with mock.patch.object(pa.subprocess, "run", side_effect=AssertionError("lanzó un render")):
            resultado = pa.renderizar()
        self.assertEqual(resultado, {"ok": False, "motivo": "render_en_curso"})

    def test_un_editor_con_el_script_abierto_no_cuenta_como_render(self):
        editor = subprocess.Popen(["/bin/sh", "-c", "sleep 30; true", str(self.tmp / self.proceso)])
        self.procesos.append(editor)
        self.assertFalse(pa.estado()["render_en_curso"])

    def test_estado_espera_a_que_termine_el_render_de_otra_sesion(self):
        self.lanzar_render_falso(1.5)
        self.assertTrue(pa.estado()["render_en_curso"])

        inicio = time.monotonic()
        resultado = pa.estado(esperar_render=True, intervalo=0.1)

        self.assertFalse(resultado["render_en_curso"])
        self.assertGreater(time.monotonic() - inicio, 1.0)


class TestUsoGpu(unittest.TestCase):
    """`uso_gpu_pct`, que frena la censura mientras otro programa hace trabajar la GPU."""

    def test_devuelve_el_promedio_y_el_pico_de_la_gpu_mas_usada_y_si_no_puede_none(self):
        # Defecto (revisión del 2026-12-05): un render tiene pausas con la GPU casi quieta (arma la escena
        # entre cuadros); con solo el promedio, 0, 0, 0, 100, 100 daba 40 % y el modelo cargaba al lado del
        # render, y con solo el pico una carga pareja de 65 % pasaba. Leer mal la salida (varias GPU, "N/A")
        # haría esperar sin motivo.
        lecturas = iter(["0\n3\n", "0\n0\n", "100\n1\n"])
        pausas = []

        def correr(comando, **kwargs):
            return SimpleNamespace(stdout=next(lecturas), returncode=0)

        with mock.patch.object(pa.subprocess, "run", side_effect=correr) as llamado:
            self.assertEqual(pa.uso_gpu_pct(muestras=3, dormir=pausas.append), (34, 100))
        self.assertIn("--query-gpu=utilization.gpu", llamado.call_args.args[0])
        self.assertEqual(len(pausas), 2)
        for falla in (FileNotFoundError("nvidia-smi"), subprocess.TimeoutExpired("nvidia-smi", 15)):
            with mock.patch.object(pa.subprocess, "run", side_effect=falla):
                self.assertIsNone(pa.uso_gpu_pct(muestras=3, dormir=pausas.append))
        with mock.patch.object(pa.subprocess, "run", return_value=SimpleNamespace(stdout="N/A\n", returncode=0)):
            self.assertIsNone(pa.uso_gpu_pct(muestras=3, dormir=pausas.append))


class TestProgramasPesadosEnGpu(unittest.TestCase):
    """`programas_pesados_en_gpu`, que frena la censura mientras otro programa retiene mucha VRAM."""

    def test_lista_los_programas_que_pasan_el_minimo_menos_ollama(self):
        # Defecto (revisión del 2026-12-05): un render de Blender en una pausa no usa la GPU pero retiene
        # su VRAM; sin mirarla, el modelo cargaba a su lado. Ollama es el propio modelo, y el escritorio
        # (Brave, 1 162 MiB) no frena.
        # Un nombre con ", " adentro no corre la memoria de lugar, el mínimo justo cuenta, y Ollama se
        # reconoce en cualquier parte del nombre (su runner puede estar en otra carpeta).
        salida = (
            "12655, /opt/brave-bin/brave --type=gpu-process --gpu-preferences=YAAA==, 1162\n"
            "4242, /usr/bin/blender, 2900\n"
            "1121, /usr/bin/ollama, 15473\n"
            "1122, /usr/local/lib/ollama/runner --port 4100, 3000\n"
            "777, /usr/bin/render, nodo 2, 2048\n"
            "2460938, mpv, 613\n"
        )
        with mock.patch.object(pa.subprocess, "run", return_value=SimpleNamespace(stdout=salida, returncode=0)) as llamado:
            self.assertEqual(pa.programas_pesados_en_gpu(2048), [("blender", 2900), ("render", 2048)])
        self.assertIn("--query-compute-apps=pid,process_name,used_memory", llamado.call_args.args[0])

    def test_un_nombre_que_no_es_utf8_no_tira_el_analisis(self):
        # Defecto (revisión del 2026-12-05): un reproductor con un archivo de nombre en Latin-1 hacía que
        # la salida no se pudiera decodificar, y el error tiraba el análisis entero.
        correr = subprocess.run
        latin1 = "import sys; sys.stdout.buffer.write(b'4242, /usr/bin/mpv /m\\xfasica/disco.mkv, 3000\\n')"

        def nvidia_smi(comando, **kwargs):
            return correr([sys.executable, "-c", latin1], **kwargs)

        with mock.patch.object(pa.subprocess, "run", side_effect=nvidia_smi):
            self.assertEqual(pa.programas_pesados_en_gpu(2048), [("mpv", 3000)])

    def test_si_no_puede_leer_nvidia_smi_no_frena(self):
        # Defecto: un nvidia-smi que falla o una línea rara dejaría la censura esperando para siempre.
        for falla in (FileNotFoundError("nvidia-smi"), subprocess.TimeoutExpired("nvidia-smi", 15)):
            with mock.patch.object(pa.subprocess, "run", side_effect=falla):
                self.assertEqual(pa.programas_pesados_en_gpu(2048), [])
        rara = SimpleNamespace(stdout="4242, /usr/bin/blender, [N/A]\n", returncode=0)
        with mock.patch.object(pa.subprocess, "run", return_value=rara):
            self.assertEqual(pa.programas_pesados_en_gpu(2048), [])


class TestVramLibre(unittest.TestCase):
    """`vram_libre_mib`, que decide si hay VRAM para cargar el modelo de la censura."""

    def test_lee_la_vram_libre_de_nvidia_smi_y_si_no_puede_devuelve_none(self):
        # Defecto: leer mal la salida (unidades, varias GPU) haría esperar o cargar a destiempo.
        salida = SimpleNamespace(stdout="15797\n812\n", returncode=0)
        with mock.patch.object(pa.subprocess, "run", return_value=salida) as correr:
            self.assertEqual(pa.vram_libre_mib(), 15797)
        self.assertIn("--query-gpu=memory.free", correr.call_args.args[0])
        for falla in (FileNotFoundError("nvidia-smi"), subprocess.TimeoutExpired("nvidia-smi", 15)):
            with mock.patch.object(pa.subprocess, "run", side_effect=falla):
                self.assertIsNone(pa.vram_libre_mib())
        with mock.patch.object(pa.subprocess, "run", return_value=SimpleNamespace(stdout="N/A\n", returncode=0)):
            self.assertIsNone(pa.vram_libre_mib())


class TestCensura(unittest.TestCase):
    """`a_censura`, `censurar` y `aceptar_censura`: la portada censurada de un álbum, con el modelo falso."""

    COLOR = (200, 100, 50)

    def setUp(self):
        TestPreguntarAntesDeRenderizar.setUp(self)
        self.censura = self.tmp / "Censura"
        self.datos = self.tmp / "datos_censura"
        for parche in (
            mock.patch.object(pa, "DIR_CENSURA", self.censura),
            mock.patch.object(pa, "DIR_CENSURA_DATOS", self.datos),
        ):
            parche.start()
            self.addCleanup(parche.stop)

    def album_con_portada(self, nombre, origen=None, con_portada=True):
        carpeta = (origen or self.album) / nombre
        carpeta.mkdir()
        (carpeta / "01. pista.flac").write_bytes(b"audio")
        if con_portada:
            Image.new("RGB", (400, 200), self.COLOR).save(carpeta / "cover.jpg")
        return carpeta

    def en_censura(self, nombre, origen=None, con_portada=True):
        """Un álbum de la cola ya apartado en Censura/, como lo deja `a_censura`."""
        carpeta = self.album_con_portada(nombre, origen, con_portada)
        self.assertTrue(pa.a_censura(carpeta)["ok"])
        return self.censura / nombre

    # Lo que contesta el modelo falso. La caja (250, 400, 500, 800) de una portada de 400 x 200 es
    # (100, 80)-(200, 160). Su recorte, al doble de su tamaño, es (50, 40)-(250, 200): ahí la misma caja
    # es (250, 250)-(750, 750) de 0 a 1000, así que ESA_MISMA confirma justo lo que se detectó.
    PENE = respuesta_con(("penis", (250, 400, 500, 800)))
    ESA_MISMA = respuesta_con(("penis", (250, 250, 750, 750)))
    CONFIRMA = {"sexual": [ESA_MISMA]}
    ARTE = '{"kind": "art"}'

    def censurar(self, carpeta, intento, *entera, gore=(), texto=(), **modelo):
        """Las respuestas posicionales son las de lo sexual sobre la imagen entera; `gore`, las del gore
        sobre la entera. `modelo` pasa lo demás al modelo falso (foto, confirmar, respuestas...)."""
        OllamaFalso(entera=list(entera), gore_entera=list(gore), texto=texto, **modelo).parchar(self)
        return pa.censurar(carpeta, intento)

    def confirmadas(self, album, intento=1):
        archivo = self.datos / pa.slug(album) / f"confirmadas_{intento}.json"
        return json.loads(archivo.read_text(encoding="utf-8"))

    def candidata(self, album):
        return Image.open(self.datos / pa.slug(album) / "candidata.png").convert("RGB")

    # -- a_censura ---------------------------------------------------------------

    def test_a_censura_aparta_el_album_y_buscar_no_lo_vuelve_a_ofrecer_ni_mira_esa_carpeta(self):
        # Defecto: el álbum que se mandó a censurar volvía a salir en la pregunta siguiente.
        primero = self.album_con_portada("Banda A - Primero (2024)")
        self.album_con_portada("Banda B - Segundo (2023)")

        resultado = pa.a_censura(primero)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["carpeta"], str(self.censura / primero.name))
        self.assertFalse(primero.exists())
        self.assertEqual((self.censura / primero.name / "01. pista.flac").read_bytes(), b"audio")
        self.assertEqual(pa.origen_de_censura(primero.name), primero)
        with mock.patch.object(pa, "capturar_busqueda", return_value=(None, "busqueda", [])):
            self.assertEqual(pa.buscar()["album"], "Banda B - Segundo (2023)")
            shutil.rmtree(self.album / "Banda B - Segundo (2023)")
            self.assertEqual(pa.buscar()["motivo"], "sin_albumes")

    def test_a_censura_no_mueve_lo_que_no_es_un_album_de_origen_ni_pisa_otro_de_censura(self):
        # Defecto: una ruta mal pasada movería la carpeta madre entera o una parte de un álbum.
        album = self.album_con_portada("Banda - Doble (2020)")
        (album / "CD1").mkdir()
        renderizado = self.tmp / "Renderizando" / "Banda - Listo"
        renderizado.mkdir(parents=True)
        for carpeta in (self.album, album / "CD1", renderizado):
            self.assertEqual(pa.a_censura(carpeta)["motivo"], "carpeta_fuera_de_raiz", carpeta)
        (self.censura / album.name).mkdir(parents=True)

        self.assertEqual(pa.a_censura(album)["motivo"], "ya_existe")

        self.assertTrue((album / "CD1").is_dir())
        self.assertTrue(renderizado.is_dir())
        self.assertEqual(list((self.censura / album.name).iterdir()), [])

    def test_a_censura_repetido_tras_un_reinicio_a_mitad_dice_que_ya_esta_apartado(self):
        # Defecto: el servicio relanza el paso al reiniciarse; si ya movió el álbum, no puede fallar.
        carpeta = self.album_con_portada("Banda - Disco (2020)")
        pa.a_censura(carpeta)

        resultado = pa.a_censura(carpeta)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["carpeta"], str(self.censura / carpeta.name))
        self.assertTrue((self.censura / carpeta.name / "01. pista.flac").is_file())

    def test_un_censurar_nuevo_empieza_de_cero_pero_conserva_las_originales_guardadas(self):
        # Defecto: las cajas de un Censurar anterior del mismo álbum tapaban de más; y borrar las
        # originales guardadas rompe la promesa de que la original nunca se pierde.
        datos = self.datos / pa.slug("Banda - Disco (2020)")
        (datos / "originales").mkdir(parents=True)
        (datos / "originales" / "vieja.jpg").write_bytes(b"original de antes")
        (datos / "cajas_1.json").write_text("[]", encoding="utf-8")
        (datos / "confirmadas_1.json").write_text("[]", encoding="utf-8")
        (datos / "candidata.png").write_bytes(b"vieja")

        self.en_censura("Banda - Disco (2020)")

        self.assertFalse((datos / "cajas_1.json").exists())
        self.assertFalse((datos / "confirmadas_1.json").exists())
        self.assertFalse((datos / "candidata.png").exists())
        self.assertEqual((datos / "originales" / "vieja.jpg").read_bytes(), b"original de antes")

    # -- censurar ----------------------------------------------------------------

    def test_censurar_pinta_de_negro_la_caja_ampliada_y_no_toca_la_carpeta_del_album(self):
        # Defecto: tocar la carpeta antes de que el usuario acepte; o pintar la caja sin ampliarla.
        carpeta = self.en_censura("Banda - Disco (2020)")
        antes = {p.name: p.read_bytes() for p in carpeta.iterdir()}

        resultado = self.censurar(carpeta, 1, self.PENE, confirmar=self.CONFIRMA)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["intento"], 1)
        self.assertEqual(resultado["encontradas"], ["pene"])
        self.assertEqual((resultado["nuevas"], resultado["zonas"]), (1, 1))
        # El primer intento mira nueve pedazos y la entera; la portada del modelo falso es una foto.
        self.assertEqual((resultado["pedazos"], resultado["sin_leer"]), (10, 0))
        self.assertEqual((resultado["foto"], resultado["sin_confirmar"]), (True, 0))
        self.assertIs(resultado["descargado"], True)
        # La caja del modelo es (100, 80)-(200, 160). Crecería 15 % de cada lado, pero el tope es el
        # 2 % del lado corto (4 px): ampliada llega a (96, 76)-(204, 164).
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((150, 100)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((96, 76)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((203, 163)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((95, 100)), self.COLOR)
        self.assertEqual(candidata.getpixel((150, 164)), self.COLOR)
        self.assertEqual(candidata.getpixel((10, 10)), self.COLOR)
        # Las dos vistas para el celular existen, y la original sigue sin censura.
        self.assertEqual(Image.open(resultado["original"]).convert("RGB").getpixel((150, 100)), self.COLOR)
        self.assertEqual(Image.open(resultado["censurada"]).convert("RGB").getpixel((150, 100)), (0, 0, 0))
        self.assertEqual({p.name: p.read_bytes() for p in carpeta.iterdir()}, antes)
        # Lo anotado para el próximo intento: [etiqueta, x1, y1, x2, y2, categoria].
        self.assertEqual(self.confirmadas(carpeta.name), [["penis", 100.0, 80.0, 200.0, 160.0, "sexual"]])

    def test_una_caja_que_la_confirmacion_descarta_no_se_pinta_ni_pregunta_por_las_letras(self):
        # Defecto (2026-12-04): lo que el modelo inventaba en un pedazo se tapaba sin mirarlo de cerca;
        # y preguntar por el título cuando no hay nada que tapar gasta una llamada.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso(entera=[self.PENE]).parchar(self)

        resultado = pa.censurar(carpeta, 1)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["encontradas"], resultado["nuevas"], resultado["zonas"]), ([], 0, 0))
        self.assertEqual(ollama.tipos.count("confirmar_sexual"), 1)
        self.assertNotIn("texto", ollama.tipos)
        self.assertFalse((self.datos / pa.slug(carpeta.name) / "candidata.png").exists())
        self.assertEqual(self.confirmadas(carpeta.name), [])

    def test_lo_sexual_se_pinta_con_la_caja_ajustada_y_no_con_la_detectada(self):
        # Defecto: tapar la caja detectada, que puede ser mucho más grande que lo que el modelo ve
        # al mirar el recorte (2026-12-04: «esta vez que sea más preciso»).
        carpeta = self.en_censura("Banda - Disco (2020)")
        # En el recorte (50, 40)-(250, 200) esta caja es (130, 104)-(170, 136); ampliada, (126, 100)-(174, 140).
        ajustada = respuesta_con(("penis", (400, 400, 600, 600)))

        resultado = self.censurar(carpeta, 1, self.PENE, confirmar={"sexual": [ajustada]})

        self.assertEqual((resultado["encontradas"], resultado["nuevas"], resultado["zonas"]), (["pene"], 1, 1))
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((150, 120)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((126, 100)), (0, 0, 0))
        # Dentro de la caja detectada, pero fuera de la ajustada: no se tapa.
        self.assertEqual(candidata.getpixel((110, 90)), self.COLOR)
        self.assertEqual(candidata.getpixel((190, 150)), self.COLOR)
        self.assertEqual(self.confirmadas(carpeta.name), [["penis", 130.0, 104.0, 170.0, 136.0, "sexual"]])

    def test_unas_visceras_confirmadas_pintan_la_caja_detectada_y_la_ajustada(self):
        # Defecto: con vísceras la confirmación solo dice sí o no; pintar solo lo ajustado dejaba
        # fuera casi todas las vísceras abiertas.
        carpeta = self.en_censura("Banda - Disco (2020)")
        # En el recorte (50, 40)-(250, 200), esta caja es (210, 168)-(250, 200): fuera de la detectada.
        ajustada = respuesta_con(("entrails", (800, 800, 1000, 1000)))

        resultado = self.censurar(
            carpeta, 1, gore=[respuesta_con(("exposed organs or entrails", (250, 400, 500, 800)))],
            confirmar={"visceras": [ajustada]},
        )

        self.assertEqual((resultado["encontradas"], resultado["nuevas"], resultado["zonas"]), (["vísceras"], 2, 2))
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((150, 120)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((230, 185)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((150, 170)), self.COLOR)
        self.assertEqual([c[5] for c in self.confirmadas(carpeta.name)], ["visceras", "visceras"])

    # Un cadáver de (100, 60)-(300, 140): su recorte es (0, 20)-(400, 180), donde ESA_MISMA es la misma caja.
    CADAVER = respuesta_con(("corpse", (250, 300, 750, 700)))

    def test_un_cadaver_en_una_foto_se_pinta_entero_y_sin_margen(self):
        # Defecto (2026-12-04, Chainsaw Dismemberment): «Un cadáver fotografiado se tapa entero, con
        # una caja ajustada y sin margen»; el margen subía sobre el título que empezaba justo encima.
        carpeta = self.en_censura("Banda - Disco (2020)")

        resultado = self.censurar(carpeta, 1, gore=[self.CADAVER], confirmar={"cadaver": [self.ESA_MISMA]})

        self.assertEqual((resultado["encontradas"], resultado["nuevas"], resultado["zonas"]), (["cadáver"], 1, 1))
        self.assertIs(resultado["foto"], True)
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((200, 100)), (0, 0, 0))
        for punto in ((100, 60), (299, 139), (100, 139), (299, 60)):
            self.assertEqual(candidata.getpixel(punto), (0, 0, 0), punto)
        # Ni un píxel de margen: la caja es exactamente la del cadáver.
        for punto in ((200, 59), (200, 140), (99, 100), (300, 100)):
            self.assertEqual(candidata.getpixel(punto), self.COLOR, punto)

    def test_un_cadaver_casi_entero_dentro_del_logo_no_tapa_las_letras(self):
        # Defecto (2026-12-05, Detrimento): «Aqui esta censurando el logo». El modelo tomó el logo
        # puntiagudo por «restos desmembrados» y la caja, idéntica a la zona del logo, lo tapó entero.
        carpeta = self.en_censura("Banda - Disco (2020)")
        # Los restos en (100, 60)-(300, 140), dentro del logo (90, 50)-(310, 150). El cadáver en
        # (280, 20)-(360, 60) solo roza el logo: su recorte (240, 0)-(400, 80) cabe entero, así que
        # ESA_MISMA lo confirma tal cual.
        gore = respuesta_con(("severed body parts", (250, 300, 750, 700)), ("corpse", (700, 100, 900, 300)))
        logo = respuesta_con(("band logo", (225, 250, 775, 750)))

        resultado = self.censurar(
            carpeta, 1, gore=[gore], texto=[logo], confirmar={"cadaver": [self.ESA_MISMA, self.ESA_MISMA]},
        )

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["encontradas"], resultado["zonas"]), (["cadáver"], 1))
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((200, 100)), self.COLOR)
        # El cadáver que solo roza el logo se tapa, menos la esquina que pisa el logo.
        self.assertEqual(candidata.getpixel((320, 40)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((300, 55)), self.COLOR)

    def test_si_todas_las_cajas_son_el_logo_no_queda_candidata_ni_se_anuncia_nada(self):
        # Lo de Detrimento sin nada más: lo único confirmado era el logo. La pregunta dice que no hay
        # nada que tapar y Aceptar deja la portada como está.
        carpeta = self.en_censura("Banda - Disco (2020)")
        logo = respuesta_con(("band logo", (225, 250, 775, 750)))  # (90, 50)-(310, 150)

        resultado = self.censurar(carpeta, 1, gore=[self.CADAVER], texto=[logo], confirmar={"cadaver": [self.ESA_MISMA]})

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["encontradas"], resultado["zonas"], resultado["censurada"]), ([], 0, None))
        self.assertFalse((self.datos / pa.slug(carpeta.name) / "candidata.png").exists())

    def test_una_zona_de_letras_de_mas_de_media_portada_no_destapa_el_cadaver(self):
        # Defecto (revisión del 2026-12-05): si el modelo marca casi toda la portada como letras, el
        # cadáver caía «dentro del logo» y quedaba a la vista sin que la pregunta lo nombrara.
        carpeta = self.en_censura("Banda - Disco (2020)")
        todo = respuesta_con(("band logo", (0, 0, 1000, 1000)))

        resultado = self.censurar(carpeta, 1, gore=[self.CADAVER], texto=[todo], confirmar={"cadaver": [self.ESA_MISMA]})

        self.assertEqual(resultado["encontradas"], ["cadáver"])
        self.assertEqual(self.candidata(carpeta.name).getpixel((200, 100)), (0, 0, 0))

    def test_un_cadaver_con_el_titulo_encima_se_tapa_alrededor_de_las_letras(self):
        # Defecto (2026-12-05, Blastocystia - Murder Circus: «Mejoralo»): el cadáver de toda la
        # mitad de abajo tapaba también el título escrito encima.
        carpeta = self.en_censura("Banda - Disco (2020)")
        titulo = respuesta_con(("the album title", (375, 450, 625, 550)))  # (150, 90)-(250, 110)

        resultado = self.censurar(
            carpeta, 1, gore=[self.CADAVER], texto=[titulo], confirmar={"cadaver": [self.ESA_MISMA]},
        )

        self.assertEqual((resultado["encontradas"], resultado["zonas"]), (["cadáver"], 1))
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((200, 100)), self.COLOR)
        for punto in ((120, 70), (280, 130), (200, 80), (200, 120)):
            self.assertEqual(candidata.getpixel(punto), (0, 0, 0), punto)

    def test_el_texto_anotado_con_la_pregunta_vieja_no_se_lee_y_se_vuelve_a_preguntar(self):
        # Defecto: la pregunta de antes del 2026-12-05 no veía los logos estilizados, y su respuesta
        # quedaba guardada para siempre: esos álbumes nunca hacían la pregunta nueva.
        carpeta = self.en_censura("Banda - Disco (2020)")
        vieja = self.datos / pa.slug(carpeta.name) / "texto.json"
        vieja.write_text(json.dumps([[0, 0, 400, 200]]), encoding="utf-8")  # toda la portada era letra

        resultado = self.censurar(carpeta, 1, gore=[self.CADAVER], texto=["[]"], confirmar={"cadaver": [self.ESA_MISMA]})

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(self.candidata(carpeta.name).getpixel((200, 100)), (0, 0, 0))
        letras = self.datos / pa.slug(carpeta.name) / "letras.json"
        self.assertEqual(json.loads(letras.read_text(encoding="utf-8")), [])

    def test_una_caja_sexual_dentro_del_titulo_se_tapa_igual(self):
        # Lo que se mantiene: un genital que el modelo marcó se tapa aunque caiga entero dentro de las
        # letras. Un pezón que se escapa cuesta un strike; una caja de más sobre una letra, no.
        carpeta = self.en_censura("Banda - Disco (2020)")
        titulo = respuesta_con(("the album title", (125, 200, 625, 1000)))  # (50, 40)-(250, 200)

        resultado = self.censurar(carpeta, 1, self.PENE, texto=[titulo], confirmar=self.CONFIRMA)

        self.assertEqual(resultado["encontradas"], ["pene"])
        self.assertEqual(self.candidata(carpeta.name).getpixel((150, 120)), (0, 0, 0))

    def test_un_cadaver_en_arte_no_se_pinta_y_ni_siquiera_se_pregunta(self):
        # Defecto (2026-12-04): «En pinturas y dibujos nunca se tapa el cuerpo entero»; el cuerpo
        # pintado de media portada salía todo negro.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso(gore_entera=[self.CADAVER], foto=self.ARTE, confirmar={"cadaver": [self.ESA_MISMA]})
        ollama.parchar(self)

        resultado = pa.censurar(carpeta, 1)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["encontradas"], resultado["nuevas"], resultado["zonas"]), ([], 0, 0))
        self.assertIs(resultado["foto"], False)
        self.assertNotIn("confirmar_cadaver", ollama.tipos)
        self.assertFalse((self.datos / pa.slug(carpeta.name) / "candidata.png").exists())

    def test_una_pregunta_de_foto_que_no_se_lee_cuenta_como_foto_y_el_cadaver_se_pinta(self):
        # Defecto: ante la duda no se tapaba el cadáver; ante la duda hay que cubrir.
        carpeta = self.en_censura("Banda - Disco (2020)")

        resultado = self.censurar(
            carpeta, 1, gore=[self.CADAVER], foto="No puedo decirlo", confirmar={"cadaver": [self.ESA_MISMA]}
        )

        self.assertIs(resultado["foto"], True)
        self.assertEqual(resultado["encontradas"], ["cadáver"])
        self.assertEqual(self.candidata(carpeta.name).getpixel((200, 100)), (0, 0, 0))

    def test_una_confirmacion_que_no_se_lee_pinta_la_caja_detectada_y_se_cuenta(self):
        # Defecto: tirar la caja cuando el modelo no contestó deja pasar lo explícito (ante la duda,
        # cubrir); y no contarlo impide avisar que algo no se confirmó.
        carpeta = self.en_censura("Banda - Disco (2020)")

        resultado = self.censurar(carpeta, 1, self.PENE, confirmar={"sexual": ["no puedo con esto"]})

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["encontradas"], resultado["nuevas"], resultado["sin_confirmar"]), (["pene"], 1, 1))
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((110, 90)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((190, 150)), (0, 0, 0))
        self.assertEqual(self.confirmadas(carpeta.name), [["penis", 100.0, 80.0, 200.0, 160.0, "sexual"]])

    def test_el_margen_no_tapa_el_titulo_y_otro_intento_no_lo_vuelve_a_preguntar(self):
        # Defecto: el margen de la caja subía sobre el título y lo tapaba (2026-12-04, Chainsaw
        # Dismemberment). Y otro intento no puede perder lo ya protegido.
        carpeta = self.en_censura("Banda - Disco (2020)")
        titulo = respuesta_con(("the album title", (0, 250, 1000, 390)))  # de y=50 a y=78

        resultado = self.censurar(carpeta, 1, self.PENE, texto=[titulo], confirmar=self.CONFIRMA)

        self.assertTrue(resultado["ok"], resultado)
        # La caja (100, 80)-(200, 160) ampliada empieza en y=76, dentro del título (hasta y=77).
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((150, 70)), self.COLOR)
        self.assertEqual(candidata.getpixel((150, 77)), self.COLOR)
        self.assertEqual(candidata.getpixel((150, 78)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((150, 100)), (0, 0, 0))
        # Si el segundo intento volviera a preguntar, el modelo falso contestaría que no hay texto.
        resultado = self.censurar(carpeta, 2)
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(self.candidata(carpeta.name).getpixel((150, 77)), self.COLOR)

    def test_si_la_pregunta_por_el_texto_falla_tapa_igual_y_el_proximo_intento_la_repite(self):
        # Defecto: una respuesta rota sobre el texto tiraba la censura entera, o quedaba anotado
        # que la portada no tiene texto y el título ya no se protegía en ningún intento.
        titulo = respuesta_con(("the album title", (0, 250, 1000, 390)))
        for numero, fallo in enumerate(("no sé", 500)):
            with self.subTest(fallo=fallo):
                carpeta = self.en_censura(f"Banda - Disco {numero} (2020)")

                resultado = self.censurar(carpeta, 1, self.PENE, texto=[fallo], confirmar=self.CONFIRMA)

                self.assertTrue(resultado["ok"], resultado)
                self.assertEqual(self.candidata(carpeta.name).getpixel((150, 77)), (0, 0, 0))
                resultado = self.censurar(carpeta, 2, texto=[titulo])
                self.assertTrue(resultado["ok"], resultado)
                self.assertEqual(self.candidata(carpeta.name).getpixel((150, 77)), self.COLOR)

    def test_un_intento_nuevo_suma_las_cajas_confirmadas_de_los_anteriores(self):
        # Defecto: cada intento empezaba de cero y la censura podía encogerse al volver a analizar.
        carpeta = self.en_censura("Banda - Disco (2020)")
        self.censurar(carpeta, 1, self.PENE, confirmar=self.CONFIRMA)

        # El intento 2 mira 16 pedazos y la entera. Su caja es (40, 100)-(80, 140): al doble, su
        # recorte es (20, 80)-(100, 160) y ESA_MISMA la confirma entera.
        resultado = self.censurar(
            carpeta, 2, respuesta_con(("anus", (100, 500, 200, 700))), confirmar={"sexual": [self.ESA_MISMA]}
        )

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["encontradas"], resultado["nuevas"], resultado["pedazos"]), (["ano"], 1, 17))
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((60, 120)), (0, 0, 0))
        # Lo confirmado en el intento 1 sigue tapado.
        self.assertEqual(candidata.getpixel((150, 100)), (0, 0, 0))
        # Y no se tapa de más: lo que ninguna caja alcanza sigue como estaba.
        self.assertEqual(candidata.getpixel((5, 150)), self.COLOR)
        self.assertEqual(len(self.confirmadas(carpeta.name, 1)), 1)
        self.assertEqual(len(self.confirmadas(carpeta.name, 2)), 1)

    def test_la_sangre_las_heridas_y_el_gore_suelto_no_se_tapan_ni_se_anuncian(self):
        # Defecto (2026-12-04, Implied - Life To Die): el modelo marcó «sangre» en cajas de media
        # portada y salió todo negro, título y logo incluidos. El usuario: «yo solo quiero que
        # censure esto» (el torso desnudo y abierto). Lo desnudo y las vísceras se siguen tapando.
        carpeta = self.en_censura("Banda - Disco (2020)")
        # Pezón: caja (40, 20)-(60, 40), con recorte (25, 5)-(75, 55): ahí es (300, 300)-(700, 700).
        # Vísceras: caja (280, 120)-(320, 180), con recorte (260, 90)-(340, 200), cortado por el borde
        # de abajo. La caja ajustada (300, 300)-(700, 700) es ahí (284, 123)-(316, 167), dentro de la detectada.
        ollama = OllamaFalso(
            entera=[respuesta_con(("female nipple", (100, 100, 150, 200)))],
            gore_entera=[respuesta_con(
                ("blood", (0, 0, 1000, 1000)), ("open wounds", (600, 0, 1000, 500)), ("gore", (0, 500, 1000, 1000)),
                ("exposed organs or entrails", (700, 600, 800, 900)),
            )],
            confirmar={
                "sexual": [respuesta_con(("female nipple", (300, 300, 700, 700)))],
                "visceras": [respuesta_con(("exposed organs or entrails", (300, 300, 700, 700)))],
            },
        ).parchar(self)

        resultado = pa.censurar(carpeta, 1)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["encontradas"], ["pezón", "vísceras"])
        self.assertEqual(resultado["zonas"], 2)
        # La sangre, las heridas y el gore suelto no se confirman: son dos preguntas, no cinco.
        self.assertEqual([t for t in ollama.tipos if t.startswith("confirmar_")], ["confirmar_sexual", "confirmar_visceras"])
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((50, 30)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((300, 150)), (0, 0, 0))
        # Lo que solo cubría la sangre, las heridas o el gore suelto queda como estaba.
        for punto in ((5, 195), (200, 100), (395, 5), (395, 195)):
            self.assertEqual(candidata.getpixel(punto), self.COLOR, punto)
        self.assertEqual(
            [(caja[0], caja[5]) for caja in self.confirmadas(carpeta.name)],
            [("female nipple", "sexual"), ("exposed organs or entrails", "visceras")],
        )

    def test_un_intento_nuevo_ignora_las_cajas_de_la_version_anterior(self):
        # Defecto: las cajas sin confirmar que dejó la versión anterior en cajas_1.json (sangre, o
        # genitales inventados) volvían a tapar la portada al pulsar «Volver a analizar». Solo cuenta
        # lo confirmado: confirmadas_N.json.
        carpeta = self.en_censura("Banda - Disco (2020)")
        datos = self.datos / pa.slug(carpeta.name)
        datos.mkdir(parents=True, exist_ok=True)
        (datos / "cajas_1.json").write_text(
            json.dumps([["blood", 0, 0, 400, 200], ["penis", 300, 20, 380, 60]]), encoding="utf-8"
        )
        (datos / "confirmadas_1.json").write_text(json.dumps([["penis", 20, 120, 60, 180, "sexual"]]), encoding="utf-8")

        resultado = self.censurar(carpeta, 2)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["nuevas"], resultado["zonas"]), (0, 1))
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((40, 150)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((340, 40)), self.COLOR)
        self.assertEqual(candidata.getpixel((395, 195)), self.COLOR)
        self.assertEqual(candidata.getpixel((200, 100)), self.COLOR)

    def test_repetir_el_mismo_intento_reemplaza_sus_cajas_y_no_las_duplica(self):
        # Defecto: un análisis relanzado tras un reinicio sumaba dos veces el mismo intento.
        carpeta = self.en_censura("Banda - Disco (2020)")
        self.censurar(carpeta, 1, self.PENE, confirmar=self.CONFIRMA)

        # La caja (320, 140)-(360, 180) tiene su recorte (300, 120)-(380, 200): ESA_MISMA la confirma.
        resultado = self.censurar(
            carpeta, 1, respuesta_con(("vulva", (800, 700, 900, 900))), confirmar=self.CONFIRMA
        )

        self.assertEqual(resultado["zonas"], 1)
        candidata = self.candidata(carpeta.name)
        self.assertEqual(candidata.getpixel((340, 160)), (0, 0, 0))
        self.assertEqual(candidata.getpixel((150, 100)), self.COLOR)
        self.assertEqual([c[0] for c in self.confirmadas(carpeta.name)], ["vulva"])

    def test_si_no_encuentra_nada_lo_dice_y_no_deja_una_candidata(self):
        # Defecto: dar por censurada una portada sin zonas, o dejar la candidata de un intento anterior.
        carpeta = self.en_censura("Banda - Disco (2020)")

        resultado = self.censurar(carpeta, 1)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["encontradas"], resultado["zonas"]), ([], 0))
        self.assertFalse((self.datos / pa.slug(carpeta.name) / "candidata.png").exists())
        # Un análisis repetido que ya no encuentra nada no deja la candidata del anterior.
        self.censurar(carpeta, 1, self.PENE, confirmar=self.CONFIRMA)
        self.assertTrue((self.datos / pa.slug(carpeta.name) / "candidata.png").is_file())
        self.censurar(carpeta, 1)
        self.assertFalse((self.datos / pa.slug(carpeta.name) / "candidata.png").exists())

    def test_el_resultado_dice_cuantos_pedazos_no_se_pudieron_leer(self):
        # Defecto: el servicio no se enteraba de los pedazos sin leer y daba la portada por limpia.
        carpeta = self.en_censura("Banda - Disco (2020)")

        resultado = self.censurar(carpeta, 2, respuestas=["no puedo"])

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["pedazos"], resultado["sin_leer"]), (17, 1))

    def test_si_el_analisis_falla_dice_por_que_descarga_el_modelo_y_no_anota_el_intento(self):
        # Defecto: un fallo que no descarga el modelo deja 17 GB en la GPU; y uno que anota el
        # intento hace que «Volver a analizar» mire con más cuidado sin haber mirado.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso(foto=requests.exceptions.ConnectionError("rechazada")).parchar(self)

        resultado = pa.censurar(carpeta, 1)

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "ollama_caido"))
        self.assertIn("descargado", resultado)
        self.assertTrue(any(ruta == "/api/generate" for ruta, _, _ in ollama.pedidos))
        self.assertEqual(list((self.datos / pa.slug(carpeta.name)).glob("*cajas_*.json")), [])
        self.assertEqual(list((self.datos / pa.slug(carpeta.name)).glob("confirmadas_*.json")), [])

    def test_si_el_modelo_se_queda_cargado_el_resultado_lo_avisa(self):
        # Defecto: callar que Qwen sigue en la GPU; el próximo render falla por memoria sin aviso.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso(["[]"], ignora_la_descarga=True).parchar(self)
        cliente = cp.ClienteOllama(host="http://ollama.test", pausa=lambda s: None, espera_descarga_s=2)
        with mock.patch.object(cp.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
            resultado = pa.censurar(carpeta, 1, cliente=cliente)
        self.assertTrue(resultado["ok"], resultado)
        self.assertTrue(ollama.cargado)
        self.assertIs(resultado["descargado"], False)

    def test_sin_portada_en_la_carpeta_no_llama_al_modelo(self):
        # Defecto: gastar la GPU en un álbum sin imagen que analizar.
        carpeta = self.en_censura("Banda - Disco (2020)", con_portada=False)
        ollama = OllamaFalso().parchar(self)

        resultado = pa.censurar(carpeta, 1)

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "sin_portada"))
        self.assertEqual(ollama.pedidos, [])

    def test_con_un_render_corriendo_no_analiza_ni_toca_la_gpu(self):
        # Defecto: dos programas pidiendo VRAM a la vez hacen fallar el render (pasó el 2026-11-03).
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso().parchar(self)

        with mock.patch.object(pa, "render_en_curso", return_value=True):
            resultado = pa.censurar(carpeta, 1)

        self.assertEqual(resultado, {"ok": False, "motivo": "render_en_curso"})
        self.assertEqual(ollama.pedidos, [])

    def test_con_una_narracion_corriendo_no_analiza_ni_toca_la_gpu(self):
        # Defecto: Qwen (~17 GB) y el modelo de voz (~8 GB) no entran juntos en la GPU.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso().parchar(self)

        with mock.patch.object(pa, "narracion_en_curso", return_value=True):
            resultado = pa.censurar(carpeta, 1)

        self.assertEqual(resultado, {"ok": False, "motivo": "narracion_en_curso"})
        self.assertEqual(ollama.pedidos, [])

    def test_sin_vram_libre_para_el_modelo_entero_no_lo_carga(self):
        # Defecto (2026-12-05, «cuando le pongo censurar la computadora se empieza a poner super
        # lenta»): con un render de Blender en la GPU, el modelo quedaba 16 % en la CPU y trababa todo.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso().parchar(self)

        with mock.patch.object(pa, "vram_libre_mib", return_value=pa.VRAM_LIBRE_CENSURA_MIB - 1):
            resultado = pa.censurar(carpeta, 1)

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "gpu_ocupada"))
        self.assertEqual(ollama.pedidos, [])
        self.assertFalse((self.datos / pa.slug(carpeta.name) / "confirmadas_1.json").exists())

    def test_si_el_modelo_entra_a_medias_en_la_gpu_lo_descarga_sin_preguntarle_nada(self):
        # Defecto: si la VRAM libre no alcanza, Ollama pone una parte grande en la CPU igual.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso(en_gpu=0.75).parchar(self)

        resultado = pa.censurar(carpeta, 1)

        self.assertEqual((resultado["ok"], resultado["motivo"], resultado["descargado"]), (False, "gpu_ocupada", True))
        self.assertIn("75 %", resultado["detalle"])
        self.assertEqual(ollama.chats(), [])
        self.assertFalse(ollama.cargado)

    def test_la_vram_que_ya_ocupa_el_propio_modelo_cuenta_como_libre(self):
        # Defecto (revisión del 2026-12-05): tras un reinicio a mitad del análisis el modelo sigue
        # cargado, y contarlo como de otro programa hacía esperar sin motivo.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso(entera=[self.PENE], confirmar=self.CONFIRMA).parchar(self)
        ollama.cargado = True

        with mock.patch.object(pa, "vram_libre_mib", return_value=4_000):
            resultado = pa.censurar(carpeta, 1)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["encontradas"], ["pene"])

    def test_si_ollama_no_dice_que_tiene_cargado_analiza_igual(self):
        # Defecto: un /api/ps que falla tiraba el análisis entero, y antes no se consultaba al cargar.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso(entera=[self.PENE], confirmar=self.CONFIRMA).parchar(self)
        fallidas = []

        def ps(url, timeout=None):
            if not fallidas and urlparse(url).path == "/api/ps":  # solo la de la carga falla
                fallidas.append(url)
                return RespuestaFalsa(500, {"error": "no"})
            return ollama.get(url, timeout)

        with mock.patch.object(pa, "vram_libre_mib", return_value=None), mock.patch.object(requests, "get", ps):
            resultado = pa.censurar(carpeta, 1)

        self.assertEqual(len(fallidas), 1)
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["encontradas"], ["pene"])

    def test_con_17627_mib_libres_analiza(self):
        # Defecto (2026-12-05, «es increible que por poco no quiera trabajr»): con 17 627 MiB libres el
        # análisis esperaba la GPU, y medido con el servicio detenido el modelo entra entero con 17 531.
        carpeta = self.en_censura("Banda - Disco (2020)")

        with mock.patch.object(pa, "vram_libre_mib", return_value=17_627):
            resultado = self.censurar(carpeta, 1, self.PENE, confirmar=self.CONFIRMA)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["encontradas"], ["pene"])

    def test_con_una_parte_chica_del_modelo_en_la_cpu_analiza_igual(self):
        # Defecto (2026-12-05, «no importa que la compu vaya un poco lenta»): con 83 % del modelo en la
        # GPU cada pregunta tardó 3,5 veces más y la computadora respondía igual, pero no se analizaba.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso(en_gpu=0.84, entera=[self.PENE], confirmar=self.CONFIRMA).parchar(self)

        resultado = pa.censurar(carpeta, 1)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["encontradas"], ["pene"])
        self.assertFalse(ollama.cargado)

    def test_con_la_gpu_trabajando_para_otro_programa_espera_sin_cargar_el_modelo(self):
        # Defecto (2026-12-05): con un render de Blender al lado (la GPU al ~100 %) el modelo trababa la
        # computadora. Con 15,8 GB libres ese render ya no frena por la VRAM: tiene que frenar por el uso.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso().parchar(self)

        with mock.patch.object(pa, "vram_libre_mib", return_value=15_797), \
                mock.patch.object(pa, "uso_gpu_pct", return_value=(97, 97)):
            resultado = pa.censurar(carpeta, 1)

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "gpu_ocupada"))
        self.assertIn("97 %", resultado["detalle"])
        self.assertEqual(ollama.pedidos, [])

    def test_frena_con_el_promedio_o_el_pico_justo_en_su_umbral(self):
        # Defecto (revisión del 2026-12-05): una carga pareja frena por el promedio y la pausa de un render
        # por el pico; con > en vez de >= ninguno frenaría justo en el umbral.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso().parchar(self)

        for uso in ((pa.USO_GPU_CENSURA_PCT, pa.USO_GPU_CENSURA_PCT), (10, pa.PICO_GPU_CENSURA_PCT)):
            with mock.patch.object(pa, "uso_gpu_pct", return_value=uso):
                resultado = pa.censurar(carpeta, 1)
            self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "gpu_ocupada"), uso)
        self.assertEqual(ollama.pedidos, [])

        debajo = (pa.USO_GPU_CENSURA_PCT - 1, pa.PICO_GPU_CENSURA_PCT - 1)
        with mock.patch.object(pa, "uso_gpu_pct", return_value=debajo):
            resultado = self.censurar(carpeta, 1, self.PENE, confirmar=self.CONFIRMA)
        self.assertTrue(resultado["ok"], resultado)

    def test_con_otro_programa_reteniendo_mucha_vram_espera_sin_cargar_el_modelo(self):
        # Defecto (revisión del 2026-12-05): en una pausa del render de Blender la GPU queda casi quieta y
        # el uso no frena, pero el render retiene unos 2 900 MiB y sigue en cuanto carga el modelo.
        carpeta = self.en_censura("Banda - Disco (2020)")
        ollama = OllamaFalso().parchar(self)

        with mock.patch.object(pa, "vram_libre_mib", return_value=15_797), \
                mock.patch.object(pa, "programas_pesados_en_gpu", return_value=[("blender", 2900)]):
            resultado = pa.censurar(carpeta, 1)

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "gpu_ocupada"))
        self.assertIn("blender", resultado["detalle"])
        self.assertIn("2900 MiB", resultado["detalle"])
        self.assertEqual(ollama.pedidos, [])

    def test_si_no_se_puede_leer_el_uso_de_la_gpu_analiza_igual(self):
        # Defecto: un nvidia-smi que falla dejaría la censura esperando para siempre.
        carpeta = self.en_censura("Banda - Disco (2020)")

        with mock.patch.object(pa, "uso_gpu_pct", return_value=None):
            resultado = self.censurar(carpeta, 1, self.PENE, confirmar=self.CONFIRMA)

        self.assertTrue(resultado["ok"], resultado)

    def test_si_no_se_puede_leer_la_vram_analiza_igual(self):
        # Defecto: sin nvidia-smi (o con su salida ilegible) la censura no correría nunca.
        carpeta = self.en_censura("Banda - Disco (2020)")

        with mock.patch.object(pa, "vram_libre_mib", return_value=None):
            resultado = self.censurar(carpeta, 1, self.PENE, confirmar=self.CONFIRMA)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["encontradas"], ["pene"])

    def test_censurar_solo_analiza_albumes_de_censura(self):
        # Defecto: un `--carpeta` mal pasado analizaría (y escribiría datos de) cualquier carpeta.
        carpeta = self.album_con_portada("Banda - Disco (2020)")
        ollama = OllamaFalso().parchar(self)

        resultado = pa.censurar(carpeta, 1)

        self.assertEqual(resultado["motivo"], "carpeta_fuera_de_censura")
        self.assertEqual(ollama.pedidos, [])
        self.assertFalse(self.datos.exists())

    # -- aceptar_censura ---------------------------------------------------------

    def censurado(self, nombre="Banda - Disco (2020)", origen=None, respuesta=None):
        """Un álbum en Censura/ con un intento 1 ya analizado."""
        carpeta = self.en_censura(nombre, origen)
        self.censurar(carpeta, 1, respuesta or self.PENE, confirmar=self.CONFIRMA)
        return carpeta

    def test_aceptar_deja_la_censurada_como_portada_guarda_la_original_y_devuelve_el_album(self):
        # Defecto: reemplazar la portada sin guardar la original; o dejar el álbum en Censura/.
        carpeta = self.censurado()
        original = (carpeta / "cover.jpg").read_bytes()
        destino = self.album / carpeta.name

        resultado = pa.aceptar_censura(carpeta)

        self.assertTrue(resultado["ok"], resultado)
        self.assertFalse(carpeta.exists())
        self.assertEqual(resultado["carpeta"], str(destino))
        elegida = pa.elegir_portada(destino)
        self.assertEqual(elegida.name, "cover.png")
        self.assertEqual(Image.open(elegida).convert("RGB").getpixel((150, 100)), (0, 0, 0))
        guardadas = list((self.datos / pa.slug(destino.name) / "originales").iterdir())
        self.assertEqual([p.read_bytes() for p in guardadas], [original])
        self.assertEqual((destino / "01. pista.flac").read_bytes(), b"audio")
        # Y `buscar` lo vuelve a ofrecer: de ahí sale el render con la portada censurada.
        with mock.patch.object(pa, "capturar_busqueda", return_value=(None, "busqueda", [])):
            ofrecido = pa.buscar()
        self.assertEqual(ofrecido["album"], destino.name)
        self.assertEqual(ofrecido["portada"], str(elegida))

    def test_aceptar_sin_nada_que_tapar_devuelve_el_album_con_su_portada_como_esta(self):
        # Defecto: cambiar la portada (o fallar) cuando el análisis no encontró nada.
        carpeta = self.censurado(respuesta="[]")

        resultado = pa.aceptar_censura(carpeta)

        self.assertTrue(resultado["ok"], resultado)
        devuelto = Path(resultado["carpeta"])
        self.assertEqual(devuelto.parent, self.album)
        self.assertEqual(sorted(p.name for p in devuelto.iterdir()), ["01. pista.flac", "cover.jpg"])

    def test_aceptar_un_album_que_nunca_se_analizo_no_mueve_nada(self):
        # Defecto: aceptar sin haber analizado devolvería el álbum a la cola creyéndolo censurado.
        carpeta = self.en_censura("Banda - Disco (2020)")

        resultado = pa.aceptar_censura(carpeta)

        self.assertEqual(resultado["motivo"], "sin_analisis")
        self.assertTrue(carpeta.is_dir())

    def test_aceptar_no_pisa_una_carpeta_que_ya_esta_en_el_origen_y_no_toca_la_portada(self):
        # Defecto: devolver el álbum encima de otra copia la pisa; y cambiar la portada antes de
        # saber que puede devolverlo deja el álbum a medias.
        carpeta = self.censurado()
        (self.album / carpeta.name).mkdir()
        antes = sorted(p.name for p in carpeta.iterdir())

        resultado = pa.aceptar_censura(carpeta)

        self.assertEqual(resultado["motivo"], "ya_existe")
        self.assertEqual(sorted(p.name for p in carpeta.iterdir()), antes)
        self.assertEqual(list((self.album / carpeta.name).iterdir()), [])

    def test_aceptar_repetido_tras_un_reinicio_no_vuelve_a_cambiar_la_portada(self):
        # Defecto: relanzar el paso guardaría la censurada como si fuera la original.
        carpeta = self.censurado()
        primero = pa.aceptar_censura(carpeta)

        segundo = pa.aceptar_censura(carpeta)

        self.assertTrue(segundo["ok"], segundo)
        self.assertEqual(segundo["carpeta"], primero["carpeta"])
        self.assertEqual(len(list((self.datos / pa.slug(carpeta.name) / "originales").iterdir())), 1)

    def test_aceptar_un_analisis_de_la_version_anterior_sigue_funcionando(self):
        # Defecto: la pregunta que quedó abierta con la versión anterior (solo tiene cajas_N.json y su
        # candidata) daba «sin análisis» al pulsar Aceptar, antes de que se la vuelva a analizar.
        carpeta = self.en_censura("Banda - Disco (2020)")
        datos = self.datos / pa.slug(carpeta.name)
        self.assertEqual(pa.aceptar_censura(carpeta)["motivo"], "sin_analisis")
        Image.new("RGB", (400, 200), (0, 0, 0)).save(datos / "candidata.png")
        (datos / "cajas_1.json").write_text("[]", encoding="utf-8")

        resultado = pa.aceptar_censura(carpeta)

        self.assertTrue(resultado["ok"], resultado)

    def test_si_no_puede_devolver_el_album_el_reintento_no_guarda_la_censurada_como_original(self):
        # Defecto: tras cambiar la portada y fallar al mover el álbum, el reintento tomaba la
        # censurada por la portada del álbum y la guardaba como «original».
        carpeta = self.censurado()
        with mock.patch.object(Path, "rename", side_effect=OSError("disco lleno")):
            fallo = pa.aceptar_censura(carpeta)
        self.assertEqual(fallo["motivo"], "no_se_pudo_aplicar")
        self.assertEqual(pa.elegir_portada(carpeta).name, "cover.png")

        resultado = pa.aceptar_censura(carpeta)

        self.assertTrue(resultado["ok"], resultado)
        guardadas = list((self.datos / pa.slug(carpeta.name) / "originales").iterdir())
        self.assertEqual(len(guardadas), 1)
        self.assertEqual(Image.open(guardadas[0]).convert("RGB").getpixel((150, 100)), self.COLOR)

    def test_tras_un_aceptar_fallido_y_otro_analisis_el_aceptar_pone_la_candidata_nueva(self):
        # Defecto: el primer Aceptar cambió la portada y no pudo mover el álbum; su marca hacía
        # saltar la candidata del análisis siguiente, y el render salía sin las zonas nuevas que el
        # usuario aprobó. Además la lista de originales quedaba vacía.
        carpeta = self.censurado()
        with mock.patch.object(Path, "rename", side_effect=OSError("disco lleno")):
            self.assertEqual(pa.aceptar_censura(carpeta)["motivo"], "no_se_pudo_aplicar")
        # El intento 2 mira 16 pedazos y la entera. Su caja es (280, 120)-(320, 180): ahí queda el pixel (300, 150).
        self.censurar(
            carpeta, 2, respuesta_con(("anus", (700, 600, 800, 900))), confirmar={"sexual": [self.ESA_MISMA]}
        )

        resultado = pa.aceptar_censura(carpeta)

        self.assertTrue(resultado["ok"], resultado)
        portada = Image.open(pa.elegir_portada(Path(resultado["carpeta"]))).convert("RGB")
        self.assertEqual(portada.getpixel((300, 150)), (0, 0, 0))
        self.assertEqual(portada.getpixel((150, 100)), (0, 0, 0))
        originales = [Image.open(o).convert("RGB").getpixel((150, 100)) for o in resultado["originales"]]
        self.assertIn(self.COLOR, originales)

    # -- eliminar y deshacer desde Censura/ ---------------------------------------

    def test_eliminar_desde_censura_lleva_la_original_a_la_papelera_y_deshacer_vuelve_al_origen(self):
        # Defecto: Deshacer devolvía el álbum a Censura/, donde nada lo vuelve a preguntar.
        carpeta = self.en_censura("Banda - Disco (2020)", self.ep)

        resultado = pa.eliminar(carpeta)

        self.assertTrue(resultado["ok"], resultado)
        entrada = Path(resultado["papelera"])
        self.assertFalse(carpeta.exists())
        self.assertTrue((entrada / carpeta.name / "cover.jpg").is_file())
        self.assertEqual(rp.leer(pa.REGISTRO_PUBLICADOS).buscar(carpeta.name)["origen"], "eliminar")
        self.assertFalse((self.datos / pa.slug(carpeta.name)).exists())

        devuelto = pa.restaurar(entrada)

        self.assertTrue(devuelto["ok"], devuelto)
        self.assertEqual(devuelto["carpeta"], str(self.ep / carpeta.name))
        with mock.patch.object(pa, "capturar_busqueda", return_value=(None, "busqueda", [])):
            self.assertEqual(pa.buscar()["album"], carpeta.name)

    def test_eliminar_sigue_sin_aceptar_carpetas_que_no_son_un_album_entero(self):
        # Defecto: sumar Censura/ como raíz no puede abrir la puerta a carpetas de adentro.
        carpeta = self.en_censura("Banda - Disco (2020)")
        (carpeta / "CD1").mkdir()

        self.assertEqual(pa.eliminar(carpeta / "CD1")["motivo"], "carpeta_fuera_de_raiz")
        self.assertEqual(pa.eliminar(self.censura)["motivo"], "carpeta_fuera_de_raiz")

    # -- GPU: un render no arranca mientras corre un análisis ---------------------

    def test_renderizar_no_arranca_si_hay_un_analisis_corriendo(self):
        # Defecto: render y Qwen pidiendo la GPU a la vez; el render se queda sin memoria.
        self.album_con_portada("Banda - Disco (2020)")
        with mock.patch.object(pa, "analisis_en_curso", return_value=True), mock.patch.object(
            pa.subprocess, "run", side_effect=AssertionError("lanzó un render")
        ):
            resultado = pa.renderizar()
        self.assertEqual(resultado, {"ok": False, "motivo": "analisis_en_curso"})

    def test_analisis_en_curso_ve_el_subcomando_censurar_de_este_script_y_ningun_otro(self):
        # Defecto: sin verlo, un análisis lanzado por otra sesión no frena el render.
        script = f"pipeline_falso_{self.tmp.name}.py"
        procesos = []
        self.addCleanup(lambda: [(p.kill(), p.wait()) for p in procesos])

        def lanzar(*argumentos):
            procesos.append(subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)", str(self.tmp / script), *argumentos]
            ))

        with mock.patch.object(pa, "SCRIPT_PIPELINE", script):
            self.assertFalse(ANALISIS_EN_CURSO_REAL())
            lanzar("renderizar", "--carpeta", "censurar")
            self.assertFalse(ANALISIS_EN_CURSO_REAL())
            lanzar("censurar", "--carpeta", "x", "--intento", "1")
            self.assertTrue(ANALISIS_EN_CURSO_REAL())

    # -- GPU: ni render ni análisis mientras narra el modelo de voz ----------------

    def test_renderizar_no_arranca_si_narra_el_modelo_de_voz(self):
        # Defecto: el render 4K y VoxCPM2 (narración de los videos por país, ~8 GB) pidiendo la
        # GPU a la vez; uno de los dos se queda sin memoria.
        self.album_con_portada("Banda - Disco (2020)")
        with mock.patch.object(pa, "narracion_en_curso", return_value=True), mock.patch.object(
            pa.subprocess, "run", side_effect=AssertionError("lanzó un render")
        ):
            resultado = pa.renderizar()
        self.assertEqual(resultado, {"ok": False, "motivo": "narracion_en_curso"})

    def test_narracion_en_curso_ve_el_script_de_voz_y_ningun_otro(self):
        # Defecto: sin verlo, el servicio lanza un render o un análisis encima del modelo de voz.
        script = f"voz_falsa_{self.tmp.name}.py"
        procesos = []
        self.addCleanup(lambda: [(p.kill(), p.wait()) for p in procesos])

        def lanzar(nombre):
            procesos.append(subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)", str(self.tmp / nombre), "pedidos.json"]
            ))

        with mock.patch.object(pa, "SCRIPT_NARRACION_PAIS", script):
            self.assertFalse(NARRACION_EN_CURSO_REAL())
            lanzar(f"otro_{script}x")
            self.assertFalse(NARRACION_EN_CURSO_REAL())
            lanzar(script)
            self.assertTrue(NARRACION_EN_CURSO_REAL())

    # -- la línea de comandos ----------------------------------------------------

    def test_los_subcomandos_de_censura_llaman_a_sus_pasos_con_el_intento_como_numero(self):
        # Defecto: el servicio los lanza por línea de comandos; un intento que llega como texto
        # rompe la cuenta de pedazos.
        salida = io.StringIO()
        with mock.patch.object(pa, "a_censura", return_value={"ok": True}) as a_censura, \
                mock.patch.object(pa, "censurar", return_value={"ok": True}) as censurar, \
                mock.patch.object(pa, "aceptar_censura", return_value={"ok": True}) as aceptar, \
                contextlib.redirect_stdout(salida):
            self.assertEqual(pa.main(["a_censura", "--carpeta=/o/Banda"]), 0)
            self.assertEqual(pa.main(["censurar", "--carpeta=/c/Banda", "--intento", "3"]), 0)
            self.assertEqual(pa.main(["aceptar_censura", "--carpeta=/c/Banda"]), 0)
        a_censura.assert_called_once_with("/o/Banda")
        censurar.assert_called_once_with("/c/Banda", 3)
        aceptar.assert_called_once_with("/c/Banda")


class ClienteDeMiniaturas:
    """Cliente de YouTube falso: anota cada thumbnails().set() o lanza el error pedido."""

    def __init__(self, error=None):
        self.puestas = []
        self.error = error

    def thumbnails(self):
        return self

    def set(self, videoId, media_body):
        self.puestas.append((videoId, media_body))
        return self

    def execute(self):
        if self.error:
            raise self.error
        return {}


def media_falsa(ruta, mimetype):
    # Como MediaFileUpload, abre el archivo al crearse: falla si ya se borró.
    return {"bytes": Path(ruta).read_bytes(), "mimetype": mimetype}


class TestSubir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.raiz = self.tmp / "Renderizando"
        self.carpeta = self.raiz / "Banda - Album"
        self.carpeta.mkdir(parents=True)
        (self.carpeta / "Banda - Album.mp4").write_bytes(b"video")
        (self.carpeta / "01. pista.flac").write_bytes(b"audio")
        self.parches = [
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "pendientes.json"),
            mock.patch.object(pa, "DIR_CAPTURAS", self.tmp / "capturas"),
            mock.patch.object(pa, "DIR_LOGS", self.tmp / "logs"),
            mock.patch.object(pa, "REGISTRO_PUBLICADOS", self.tmp / "ya_publicados.tsv"),
            mock.patch.object(pa, "MediaFileUpload", media_falsa),
            mock.patch.object(pa, "sondear", lambda ruta: None),
        ]
        for parche in self.parches:
            parche.start()
        self.subidas = []
        self.youtube = ClienteDeMiniaturas()
        self.captura = self.tmp / "capturas" / f"{pa.slug(self.carpeta.name)}.jpg"

    def tearDown(self):
        for parche in self.parches:
            parche.stop()
        shutil.rmtree(self.tmp)

    def uploader(self, subir_video):
        class QuotaExceededError(RuntimeError):
            pass

        class UploadLimitExceededError(RuntimeError):
            pass

        def borrar(carpeta, raiz):
            self.assertEqual(Path(raiz), self.raiz.resolve())
            shutil.rmtree(carpeta)
            return True

        return SimpleNamespace(
            QuotaExceededError=QuotaExceededError,
            UploadLimitExceededError=UploadLimitExceededError,
            cargar_env=lambda: None,
            probar_credenciales_disponibles=lambda prefix, es_error_de_red=None: (self.youtube, [], [], []),
            encontrar_video=lambda carpeta: next(carpeta.glob("*.mp4"), None),
            cargar_generos=lambda: ([], {}),
            cargar_repertorio=lambda: {},
            procesar_carpeta=lambda *a: {"title": "Banda - Album", "description": "D"},
            subir_video=subir_video,
            authenticate_next=lambda prefix: None,
            is_invalid_grant_error=lambda exc: False,
            is_quota_error=lambda exc: False,
            safe_delete_folder=borrar,
        )

    def subir_bien(self, subir_video=None):
        def subir_video_ok(youtube, video, titulo, descripcion, **kwargs):
            return {"id": "abc123"}

        return pa.subir(
            self.carpeta,
            uploader=self.uploader(subir_video or subir_video_ok),
            sin_deathgrind=True,
            raices=(self.raiz,),
        )

    def test_pone_de_miniatura_el_fotograma_del_medio_que_saco_verificar(self):
        # Defecto: sin esto YouTube elige un fotograma del intro como miniatura.
        self.captura.parent.mkdir(parents=True)
        self.captura.write_bytes(b"fotograma del medio")

        resultado = self.subir_bien()

        self.assertTrue(resultado["ok"], resultado)
        self.assertTrue(resultado["miniatura"], resultado)
        # Se lee antes de borrar el álbum, que también borra la captura.
        self.assertEqual(
            self.youtube.puestas,
            [("abc123", {"bytes": b"fotograma del medio", "mimetype": "image/jpeg"})],
        )
        self.assertFalse(self.captura.exists())

    def test_sin_la_captura_de_verificar_saca_el_fotograma_del_medio(self):
        # Defecto: una subida a mano, sin `verificar` antes, queda con el intro de miniatura.
        generadas = []

        def generar_captura(video, duracion, destino):
            generadas.append((Path(video).name, duracion, destino))
            destino.parent.mkdir(parents=True, exist_ok=True)
            destino.write_bytes(b"nuevo")
            return destino

        with mock.patch.object(pa, "sondear", lambda ruta: {"format": {"duration": "600.0"}}), \
                mock.patch.object(pa, "generar_captura", generar_captura):
            resultado = self.subir_bien()

        self.assertTrue(resultado["miniatura"], resultado)
        self.assertEqual(generadas, [("Banda - Album.mp4", 600.0, self.captura)])
        self.assertEqual(self.youtube.puestas[0][1]["bytes"], b"nuevo")

    def test_si_youtube_rechaza_la_miniatura_el_video_queda_subido_igual(self):
        # Defecto: el error se llevaba el resultado y el álbum, ya subido, se volvía a subir.
        self.captura.parent.mkdir(parents=True)
        self.captura.write_bytes(b"jpg")
        self.youtube.error = HttpError(httplib2.Response({"status": 403}), b"forbidden")

        resultado = self.subir_bien()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["video_id"], "abc123")
        self.assertTrue(resultado["carpeta_borrada"])
        self.assertFalse(self.carpeta.exists())
        self.assertFalse(resultado["miniatura"])
        self.assertIn("403", resultado["miniatura_error"])

    def test_sin_fotograma_no_se_pone_miniatura_y_se_avisa(self):
        # Defecto: sin fotograma se daba la miniatura por puesta y no llegaba el aviso.
        resultado = self.subir_bien()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(self.youtube.puestas, [])
        self.assertFalse(resultado["miniatura"])
        self.assertTrue(resultado["miniatura_error"])

    def test_sube_privado_sin_fecha_registra_pendiente_y_borra_la_carpeta(self):
        def subir_video(youtube, video, titulo, descripcion, **kwargs):
            self.subidas.append(kwargs)
            return {"id": "abc123"}

        resultado = pa.subir(
            self.carpeta, uploader=self.uploader(subir_video), sin_deathgrind=True, raices=(self.raiz,)
        )
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(self.subidas[0]["privacy"], "private")
        self.assertIsNone(self.subidas[0]["publish_at"])
        self.assertFalse(self.carpeta.exists())
        pendientes = json.loads(pa.PENDIENTES_JSON.read_text(encoding="utf-8"))
        self.assertEqual([p["video_id"] for p in pendientes], ["abc123"])
        # Defecto: el álbum subido no queda anotado y se vuelve a descargar o renderizar.
        fila = rp.leer(pa.REGISTRO_PUBLICADOS).buscar("Banda - Album (2020) [EP]")
        self.assertEqual((fila["origen"], fila["video_id"]), ("subir", "abc123"))

    def test_limite_del_canal_conserva_la_carpeta(self):
        uploader = None

        def subir_video(*args, **kwargs):
            raise uploader.UploadLimitExceededError("limite")

        uploader = self.uploader(subir_video)
        resultado = pa.subir(self.carpeta, uploader=uploader, sin_deathgrind=True, raices=(self.raiz,))
        self.assertEqual(resultado["motivo"], "limite_canal")
        self.assertTrue(self.carpeta.exists())
        self.assertFalse(pa.PENDIENTES_JSON.exists())
        # Defecto: anotarlo antes de que la subida funcione aparta un álbum que nunca se publicó.
        self.assertFalse(pa.REGISTRO_PUBLICADOS.exists())

    def test_eliminar_aparta_un_album_renderizado_y_borra_su_captura(self):
        captura = pa.DIR_CAPTURAS / f"{pa.slug(self.carpeta.name)}.jpg"
        captura.parent.mkdir(parents=True)
        captura.write_bytes(b"jpg")

        resultado = pa.eliminar(self.carpeta, raices=(self.raiz,))

        self.assertTrue(resultado["ok"], resultado)
        self.assertFalse(self.carpeta.exists())
        self.assertTrue((Path(resultado["papelera"]) / "Banda - Album" / "Banda - Album.mp4").is_file())
        self.assertFalse(captura.exists())
        # Defecto: el álbum eliminado por ya publicado no queda anotado y se vuelve a renderizar.
        fila = rp.leer(pa.REGISTRO_PUBLICADOS).buscar("Banda - Album")
        self.assertEqual((fila["nombre"], fila["origen"]), ("Banda - Album", "eliminar"))

    def test_eliminar_fuera_de_las_raices_no_borra_nada(self):
        afuera = self.tmp / "otra" / "Banda - Album"
        shutil.copytree(self.carpeta, afuera)

        resultado = pa.eliminar(afuera, raices=(self.raiz,))

        self.assertEqual(resultado["motivo"], "carpeta_fuera_de_raiz")
        self.assertTrue(afuera.exists())
        self.assertFalse(pa.REGISTRO_PUBLICADOS.exists())

    def uploader_con_generos(self, generos, subir_video, banda="Banda", titulo="Banda - Album"):
        """Un uploader cuya metadata trae esos géneros, como la que arma `procesar_carpeta`."""
        uploader = self.uploader(subir_video)
        uploader.procesar_carpeta = lambda *a: {
            "title": titulo, "description": "D", "band": banda, "genres": generos,
        }
        return uploader

    def subir_con_generos(self, generos, carpeta=None, banda="Banda", titulo="Banda - Album"):
        def subir_video(youtube, video, titulo_video, descripcion, **kwargs):
            self.subidas.append(titulo_video)
            return {"id": "abc123"}

        return pa.subir(
            carpeta or self.carpeta,
            uploader=self.uploader_con_generos(generos, subir_video, banda, titulo),
            sin_deathgrind=True,
            raices=(self.raiz,),
        )

    def test_un_album_de_porngrind_no_se_sube_y_su_carpeta_se_aparta_sin_borrarse(self):
        # Defecto: el 2026-12-02 YouTube dio un strike por un álbum de porngrind ("se prohíben los
        # audios con contenido sexual explícito") y la subida no miraba el género.
        resultado = self.subir_con_generos(["Goregrind", "Porngrind"])

        self.assertEqual(self.subidas, [])
        self.assertEqual(self.youtube.puestas, [])
        self.assertEqual(
            {k: resultado[k] for k in ("ok", "motivo", "album", "genero")},
            {"ok": False, "motivo": "genero_bloqueado", "album": "Banda - Album",
             "genero": "Goregrind/Porngrind"},
        )
        # Al lado de Renderizando/, en el mismo disco: apartarlo es un rename y no copia el video 4K.
        destino = self.tmp / "Lista negra" / "Banda - Album"
        self.assertEqual(resultado["destino"], str(destino))
        self.assertFalse(self.carpeta.exists())
        self.assertEqual((destino / "Banda - Album.mp4").read_bytes(), b"video")
        self.assertEqual((destino / "01. pista.flac").read_bytes(), b"audio")
        # No es un álbum subido ni uno ya publicado: ni pendiente ni fila en el registro.
        self.assertFalse(pa.PENDIENTES_JSON.exists())
        self.assertFalse(pa.REGISTRO_PUBLICADOS.exists())

    def test_cualquier_escritura_de_porngrind_en_el_genero_bloquea_la_subida(self):
        for generos in (["Porngrind"], ["PORNGRIND"], ["Pornogrind"], ["Porn Grind"], ["Death Metal", "Pornogore"]):
            with self.subTest(generos=generos):
                self.carpeta.mkdir(parents=True, exist_ok=True)
                (self.carpeta / "Banda - Album.mp4").write_bytes(b"video")
                destino = self.tmp / "Lista negra" / "Banda - Album"
                shutil.rmtree(destino, ignore_errors=True)

                resultado = self.subir_con_generos(generos)

                self.assertEqual(resultado["motivo"], "genero_bloqueado", resultado)
                self.assertEqual(self.subidas, [])
                self.assertTrue((destino / "Banda - Album.mp4").is_file())

    def test_si_no_puede_apartar_la_carpeta_igual_no_sube_y_lo_dice(self):
        # Defecto: un fallo al mover llevaba a subir el álbum, o dejaba el resultado sin motivo.
        (self.tmp / "Lista negra").write_text("un archivo ocupa el lugar de la carpeta", encoding="utf-8")

        resultado = self.subir_con_generos(["Porngrind"])

        self.assertEqual(resultado["motivo"], "genero_bloqueado")
        self.assertEqual(self.subidas, [])
        self.assertIn("error", resultado)
        self.assertNotIn("destino", resultado)
        self.assertEqual((self.carpeta / "Banda - Album.mp4").read_bytes(), b"video")

    def test_un_genero_que_no_es_porngrind_se_sube_como_siempre(self):
        resultado = self.subir_con_generos(["Brutal Death Metal", "Goregrind"])

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(self.subidas, ["Banda - Album"])
        self.assertFalse(self.carpeta.exists())
        self.assertFalse((self.tmp / "Lista negra").exists())

    def test_una_banda_con_porn_en_el_nombre_pero_otro_genero_se_sube(self):
        # Defecto posible: mirar el nombre de la banda o del álbum en vez del género.
        carpeta = self.raiz / "Pornography - Pornographic Death"
        carpeta.mkdir()
        (carpeta / "Pornography - Pornographic Death.mp4").write_bytes(b"video")
        (carpeta / "01. pista.flac").write_bytes(b"audio")

        resultado = self.subir_con_generos(
            ["Death Metal"], carpeta, banda="Pornography", titulo="Pornography - Pornographic Death"
        )

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(self.subidas, ["Pornography - Pornographic Death"])
        self.assertFalse((self.tmp / "Lista negra").exists())

    def test_carpeta_fuera_de_las_raices_no_se_sube_ni_se_borra(self):
        afuera = self.tmp / "otra" / "Banda - Album"
        shutil.copytree(self.carpeta, afuera)

        def subir_video(*args, **kwargs):
            self.subidas.append(kwargs)
            return {"id": "x"}

        resultado = pa.subir(afuera, uploader=self.uploader(subir_video), sin_deathgrind=True, raices=(self.raiz,))
        self.assertEqual(resultado["motivo"], "carpeta_fuera_de_raiz")
        self.assertEqual(self.subidas, [])
        self.assertTrue(afuera.exists())


class TestVideosPropios(unittest.TestCase):
    """Los videos propios que el servicio ofrece subir: los lyric videos terminados y las letras viejas."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.canciones = self.tmp / "lyric-videos" / "songs"
        self.viejos = self.tmp / "disco" / "Daniel Banariba"
        self.album = self.tmp / "Album"
        for carpeta in (self.canciones, self.viejos, self.album):
            carpeta.mkdir(parents=True)
        parches = [
            mock.patch.object(pa, "DIR_LYRIC_VIDEOS", self.canciones),
            mock.patch.object(pa, "DIR_LETRAS_VIEJAS", self.viejos),
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "agente" / "pendientes.json"),
            mock.patch.object(pa, "ORIGINALES_JSON", self.tmp / "agente" / "originales_subidos.json"),
            mock.patch.object(pa, "REGISTRO_PUBLICADOS", self.tmp / "agente" / "ya_publicados.tsv"),
            mock.patch.object(pa, "DIR_LOGS", self.tmp / "agente" / "logs"),
            # Nunca las raíces reales de los álbumes: vaciar_papelera borra lo que encuentra ahí.
            mock.patch.object(pa, "raices_de_eliminar", return_value=(self.album,)),
        ]
        for parche in parches:
            parche.start()
            self.addCleanup(parche.stop)

    def cancion(self, slug, descripcion="Titulo\n\nTexto", terminada=True):
        """Una canción de lyric-videos con sus borradores y reels; devuelve su video final."""
        carpeta = self.canciones / slug
        (carpeta / "out" / "reels").mkdir(parents=True)
        for nombre in (".draft", ".whatsapp", ".v1-first-render", ".pre-line40", ".whatsapp.v4"):
            (carpeta / "out" / f"{slug}{nombre}.mp4").write_bytes(b"otra version")
        (carpeta / "out" / "reels" / "corto.mp4").write_bytes(b"reel")
        (carpeta / "work").mkdir()
        if descripcion is not None:
            (carpeta / "work" / "youtube-description.txt").write_text(descripcion, encoding="utf-8")
        final = carpeta / "out" / f"{slug}.mp4"
        if terminada:
            final.write_bytes(b"video final")
        return final

    def letra_vieja(self, nombre="Delirium - Privados De Rostro (Letra).mp4"):
        archivo = self.viejos / nombre
        archivo.write_bytes(b"letra vieja")
        return archivo

    def subido(self, archivo, video_id="VID1"):
        pa.anotar_original_subido(archivo, video_id, "Titulo")

    # -- qué se ofrece -------------------------------------------------------------

    def test_vaciar_papelera_no_borra_carpetas_ajenas_en_la_papelera_de_los_videos_propios(self):
        # Esas papeleras quedan al lado de carpetas personales: una carpeta "Papelera" del usuario
        # con cosas suyas no es una entrada de papelera_original y no se borra nunca.
        hace_dos_dias = time.time() - 2 * 86400
        papeleras = (self.canciones.parent / "Papelera", self.viejos.parent / "Papelera")
        for papelera in papeleras:
            ajena = papelera / "mis cosas"
            ajena.mkdir(parents=True)
            (ajena / "foto.jpg").write_bytes(b"irreemplazable")
            os.utime(ajena, (hace_dos_dias, hace_dos_dias))

        pa.vaciar_papelera()

        for papelera in papeleras:
            self.assertTrue((papelera / "mis cosas" / "foto.jpg").exists())

    def test_ofrece_solo_el_video_final_de_cada_cancion_y_las_letras_viejas(self):
        # Defecto: ofrecer un borrador, la copia de WhatsApp, un reel o un video en vivo, y
        # subirlo al canal con un botón.
        ninfa = self.cancion("a-una-ninfa")
        anagnorisis = self.cancion("anagnorisis")
        self.cancion("disparan", terminada=False)  # sin render final
        (self.canciones / "di_face.pid").write_text("1", encoding="utf-8")  # no es una carpeta
        letra = self.letra_vieja()
        (self.viejos / "maxresdefault.webp").write_bytes(b"imagen")
        (self.viejos / "Concierto en vivo.mp4").write_bytes(b"concierto")
        (self.viejos / "Videos").mkdir()
        (self.viejos / "Videos" / "Otro concierto (Letra).mp4").write_bytes(b"concierto")

        archivos = [Path(c["archivo"]) for c in pa.candidatos_originales()]

        self.assertEqual(archivos, [ninfa, anagnorisis, letra])

    def test_titulo_y_descripcion_salen_del_archivo_de_descripcion_de_la_cancion(self):
        # Defecto: subir con el nombre del archivo en vez del título que la canción ya trae.
        self.cancion("anagnorisis", descripcion="\n\nHollow Kingdom - Anagnorisis\n\nLyric Video\n\nApoya\nhttps://x\n")

        candidato = pa.candidatos_originales()[0]

        self.assertEqual(candidato["titulo"], "Hollow Kingdom - Anagnorisis")
        self.assertEqual(candidato["descripcion"], "Lyric Video\n\nApoya\nhttps://x")
        self.assertEqual(candidato["tamano"], len(b"video final"))

    def test_una_letra_vieja_lleva_el_nombre_del_archivo_de_titulo_y_no_inventa_descripcion(self):
        letra = self.letra_vieja("Auténtico Yo - El Rock Suicida (Letra).mp4")

        candidato = pa.candidatos_originales()[0]

        self.assertEqual(candidato["archivo"], str(letra))
        self.assertEqual(candidato["titulo"], "Auténtico Yo - El Rock Suicida (Letra)")
        self.assertEqual(candidato["descripcion"], "")

    def test_titulo_y_descripcion_van_sin_angulos_y_dentro_de_los_topes_de_youtube(self):
        # Defecto: YouTube rechaza < y > (400 invalidDescription) y los títulos de más de 100
        # caracteres o las descripciones de más de 5000 bytes; la subida fallaría cada vez.
        self.cancion("x", descripcion=f"Banda >_< Tema {'z' * 120}\n<b>Letra</b> {'ñ' * 3000}")

        candidato = pa.candidatos_originales()[0]

        self.assertIn("›_‹", candidato["titulo"])
        self.assertLessEqual(len(candidato["titulo"]), 100)
        self.assertTrue(candidato["descripcion"].startswith("‹b›Letra‹/b›"))
        self.assertLessEqual(len(candidato["descripcion"].encode("utf-8")), 5000)
        for texto in (candidato["titulo"], candidato["descripcion"]):
            self.assertNotIn("<", texto)
            self.assertNotIn(">", texto)

    def test_un_video_sin_titulo_en_su_descripcion_no_se_ofrece(self):
        # Defecto: subir al canal un video sin título, o con uno inventado.
        self.cancion("sin-archivo", descripcion=None)
        self.cancion("vacio", descripcion="\n  \n")

        self.assertEqual(pa.candidatos_originales(), [])

    def test_siguiente_original_salta_lo_descartado_y_lo_que_ya_se_subio(self):
        # Defecto: preguntar otra vez por lo que se contestó «No subir», o por un video que ya
        # está en YouTube (por ejemplo, el que ↩️ Deshacer devolvió a su carpeta).
        subido = self.cancion("a")
        descartado = self.cancion("b")
        libre = self.cancion("c")
        self.subido(subido)

        resultado = pa.siguiente_original(excluir=[str(descartado)])

        self.assertEqual(
            (resultado["ok"], resultado["archivo"], resultado["titulo"]), (True, str(libre), "Titulo")
        )
        sin_nada = pa.siguiente_original(excluir=[str(descartado), str(libre)])
        self.assertEqual(sin_nada, {"ok": False, "motivo": "sin_originales"})

    # -- subir ---------------------------------------------------------------------

    def uploader(self, subir_video):
        class QuotaExceededError(RuntimeError):
            pass

        class UploadLimitExceededError(RuntimeError):
            pass

        return SimpleNamespace(
            QuotaExceededError=QuotaExceededError,
            UploadLimitExceededError=UploadLimitExceededError,
            cargar_env=lambda: None,
            probar_credenciales_disponibles=lambda prefix, es_error_de_red=None: (object(), [], [], []),
            subir_video=subir_video,
            authenticate_next=lambda prefix: None,
            is_invalid_grant_error=lambda exc: False,
            is_quota_error=lambda exc: False,
        )

    def test_sube_privado_con_el_titulo_limpio_y_lo_deja_pendiente_de_programar(self):
        # Defecto: sin la fila de pendientes `programar` nunca lo publica (queda privado y sin fecha).
        final = self.cancion("anagnorisis", descripcion="Banda <3 - Tema\nTexto >")
        subidas = []

        def subir_video(youtube, video, titulo, descripcion, **kwargs):
            subidas.append((Path(video), titulo, descripcion, kwargs))
            return {"id": "VID1"}

        resultado = pa.subir_original(final, uploader=self.uploader(subir_video))

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["video_id"], resultado["titulo"]), ("VID1", "Banda ‹3 - Tema"))
        video, titulo, descripcion, kwargs = subidas[0]
        self.assertEqual((video, titulo, descripcion), (final, "Banda ‹3 - Tema", "Texto ›"))
        self.assertEqual((kwargs["privacy"], kwargs["publish_at"]), ("private", None))
        pendientes = json.loads(pa.PENDIENTES_JSON.read_text(encoding="utf-8"))
        self.assertEqual(
            [(p["video_id"], p["titulo"], p["album"]) for p in pendientes], [("VID1", "Banda ‹3 - Tema", None)]
        )

    def test_subir_un_video_propio_no_borra_el_archivo_ni_toca_el_registro_de_albumes(self):
        # Defecto: borrar el archivo antes de que YouTube lo procese deja sin copia si falla; y
        # una fila en el registro de álbumes haría que `buscar` aparte un álbum de igual nombre.
        # El título tiene la forma "banda - álbum": con otra, el registro descartaría la fila igual.
        final = self.cancion("anagnorisis", descripcion="Banda - Tema\n\nTexto")

        resultado = pa.subir_original(final, uploader=self.uploader(lambda *a, **k: {"id": "VID1"}))

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(final.read_bytes(), b"video final")
        self.assertFalse(pa.REGISTRO_PUBLICADOS.exists())
        subido = pa.leer_originales_subidos()[str(final)]
        self.assertEqual(subido["video_id"], "VID1")
        # La hora cuenta para el límite diario de subidas del canal.
        self.assertLess(abs(datetime.fromisoformat(subido["subido_en"]).timestamp() - time.time()), 60)

    def test_el_limite_del_canal_deja_el_archivo_y_no_lo_da_por_subido(self):
        # Defecto: anotarlo antes de que la subida entre lo sacaría de las preguntas sin estar en YouTube.
        final = self.cancion("anagnorisis")
        uploader = None

        def subir_video(*args, **kwargs):
            raise uploader.UploadLimitExceededError("limite")

        uploader = self.uploader(subir_video)

        resultado = pa.subir_original(final, uploader=uploader)

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "limite_canal"))
        self.assertTrue(final.is_file())
        self.assertEqual(pa.leer_originales_subidos(), {})
        self.assertFalse(pa.PENDIENTES_JSON.exists())

    def test_un_video_que_ya_se_subio_no_se_sube_otra_vez(self):
        # Defecto: el servicio se reinicia a mitad del paso, vuelve a lanzarlo y YouTube recibe un duplicado.
        final = self.cancion("anagnorisis")
        self.subido(final, "VID9")

        resultado = pa.subir_original(
            final, uploader=self.uploader(lambda *a, **k: self.fail("subió un video ya subido"))
        )

        self.assertEqual((resultado["ok"], resultado["video_id"], resultado["ya_subido"]), (True, "VID9", True))

    def test_no_sube_un_archivo_que_no_es_un_candidato(self):
        # Defecto: un concierto (u otro archivo cualquiera) que llega a `--archivo` se subiría al canal.
        concierto = self.tmp / "disco" / "Videos" / "Conciertos" / "ACDC en vivo.mp4"
        concierto.parent.mkdir(parents=True)
        concierto.write_bytes(b"concierto")
        borrador = self.cancion("anagnorisis").with_name("anagnorisis.draft.mp4")

        for archivo in (concierto, borrador):
            resultado = pa.subir_original(
                archivo, uploader=self.uploader(lambda *a, **k: self.fail("subió algo que no se ofrece"))
            )
            self.assertEqual(resultado["motivo"], "no_es_candidato", archivo)

    # -- papelera ------------------------------------------------------------------

    def test_la_papelera_aparta_solo_el_video_junto_a_su_raiz_y_no_toca_el_registro_de_albumes(self):
        # Defecto: apartar la canción entera borra su trabajo, y escribir en el registro de álbumes
        # haría que `buscar` aparte un álbum de igual nombre.
        final = self.cancion("anagnorisis")
        self.subido(final)

        resultado = pa.papelera_original(final)

        self.assertTrue(resultado["ok"], resultado)
        entrada = Path(resultado["papelera"])
        # Al lado de la raíz y en el mismo disco: mover es un rename y no una copia de 1,5 GB.
        self.assertEqual(entrada.parent, self.canciones.parent / "Papelera")
        self.assertEqual((entrada / "anagnorisis.mp4").read_bytes(), b"video final")
        origen = json.loads((entrada / "origen.json").read_text(encoding="utf-8"))
        self.assertEqual(origen["carpeta"], str(final))
        self.assertAlmostEqual(origen["eliminado"], time.time(), delta=60)
        self.assertFalse(final.exists())
        self.assertTrue((final.parent / "anagnorisis.draft.mp4").is_file())
        self.assertTrue((self.canciones / "anagnorisis" / "work" / "youtube-description.txt").is_file())
        self.assertFalse(pa.REGISTRO_PUBLICADOS.exists())

    def test_la_papelera_no_aparta_un_video_que_no_figura_como_subido(self):
        # Defecto: mandar a la papelera, y a las 24 h borrar, el único ejemplar de un video que nunca llegó a YouTube.
        final = self.cancion("anagnorisis")

        resultado = pa.papelera_original(final)

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "no_esta_subido"))
        self.assertTrue(final.is_file())
        self.assertFalse((self.canciones.parent / "Papelera").exists())

    def test_la_papelera_no_aparta_un_video_que_cambio_desde_que_se_subio(self):
        # Defecto: un render nuevo hecho mientras `programar` esperaba iba a la papelera (y a las
        # 24 h se borraba) aunque en YouTube quedó la versión anterior.
        final = self.cancion("anagnorisis")
        self.subido(final)
        final.write_bytes(b"video final, render nuevo")

        resultado = pa.papelera_original(final)

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "archivo_cambiado"))
        self.assertEqual(final.read_bytes(), b"video final, render nuevo")
        self.assertFalse((self.canciones.parent / "Papelera").exists())

    def test_un_registro_de_originales_ilegible_no_ofrece_ni_sube_ni_aparta_nada(self):
        # Defecto: con el registro roto, `siguiente_original` ofrecía de nuevo lo ya subido (o los
        # pasos caían sin respuesta JSON).
        final = self.cancion("anagnorisis")
        for contenido in ("{", "[]"):
            pa.ORIGINALES_JSON.parent.mkdir(parents=True, exist_ok=True)
            pa.ORIGINALES_JSON.write_text(contenido, encoding="utf-8")

            ofrecido = pa.siguiente_original()
            subido = pa.subir_original(
                final, uploader=self.uploader(lambda *a, **k: self.fail("subió con el registro roto"))
            )
            apartado = pa.papelera_original(final)

            for resultado in (ofrecido, subido, apartado):
                self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "registro_ilegible"), contenido)
            self.assertTrue(final.is_file())

    def test_un_video_que_youtube_no_tiene_se_vuelve_a_ofrecer_y_no_va_a_la_papelera(self):
        # Defecto: el archivo quedaba para siempre sin ofrecer y sin apartar, sin copia en YouTube.
        final = self.cancion("anagnorisis")
        self.subido(final)

        pa.reofrecer_original(final)

        self.assertEqual(pa.siguiente_original()["archivo"], str(final))
        apartado = pa.papelera_original(final)
        self.assertEqual((apartado["ok"], apartado["motivo"]), (False, "no_esta_subido"))
        resubido = pa.subir_original(final, uploader=self.uploader(lambda *a, **k: {"id": "VID2"}))
        self.assertEqual((resubido.get("ya_subido"), resubido["video_id"]), (None, "VID2"))
        self.assertNotIn("reofrecer", pa.leer_originales_subidos()[str(final)])

    def test_la_papelera_repetida_devuelve_la_misma_entrada(self):
        # Defecto: el servicio se reinicia con el video ya apartado, relanza el paso y recibe un
        # error en vez de la entrada: el aviso con ↩️ Deshacer nunca sale.
        letra = self.letra_vieja()
        self.subido(letra)
        primera = pa.papelera_original(letra)

        segunda = pa.papelera_original(letra)

        self.assertEqual((segunda["ok"], segunda["papelera"]), (True, primera["papelera"]))
        self.assertEqual(len(list((self.viejos.parent / "Papelera").iterdir())), 1)

    def test_restaurar_devuelve_el_video_a_su_lugar_y_no_se_vuelve_a_ofrecer(self):
        # Defecto: el video vuelve a su carpeta, se lo pregunta otra vez y se sube un duplicado.
        final = self.cancion("anagnorisis")
        self.subido(final)
        entrada = pa.papelera_original(final)["papelera"]

        resultado = pa.restaurar(entrada)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["album"], resultado["carpeta"]), ("anagnorisis.mp4", str(final)))
        self.assertEqual(final.read_bytes(), b"video final")
        self.assertFalse(Path(entrada).exists())
        self.assertEqual(pa.siguiente_original()["motivo"], "sin_originales")

    def test_restaurar_un_video_propio_no_toca_el_registro_de_albumes(self):
        # Defecto: quitar del registro una fila de un álbum eliminado que se llama igual que el archivo.
        letra = self.letra_vieja("Delirium - Privados De Rostro (Letra).mp4")
        rp.anotar(pa.REGISTRO_PUBLICADOS, [(letra.name, "eliminar", "")])
        antes = pa.REGISTRO_PUBLICADOS.read_text(encoding="utf-8")
        self.subido(letra)
        entrada = pa.papelera_original(letra)["papelera"]

        self.assertTrue(pa.restaurar(entrada)["ok"])

        self.assertEqual(pa.REGISTRO_PUBLICADOS.read_text(encoding="utf-8"), antes)

    def test_restaurar_no_pisa_un_archivo_que_ya_esta_en_su_lugar(self):
        # Defecto: devolverlo encima de otro video con el mismo nombre lo pisa.
        letra = self.letra_vieja()
        self.subido(letra)
        entrada = Path(pa.papelera_original(letra)["papelera"])
        letra.write_bytes(b"otro video")

        resultado = pa.restaurar(entrada)

        self.assertEqual(resultado["motivo"], "ya_existe")
        self.assertEqual(letra.read_bytes(), b"otro video")
        self.assertEqual((entrada / letra.name).read_bytes(), b"letra vieja")

    def test_restaurar_un_video_propio_no_lo_mueve_fuera_de_sus_carpetas(self):
        # Defecto: una ruta cualquiera en el estado del servicio movería el video a donde sea.
        letra = self.letra_vieja()
        self.subido(letra)
        entrada = Path(pa.papelera_original(letra)["papelera"])
        origen = json.loads((entrada / "origen.json").read_text(encoding="utf-8"))
        afuera = self.tmp / "otro" / letra.name
        afuera.parent.mkdir()
        origen["carpeta"] = str(afuera)
        (entrada / "origen.json").write_text(json.dumps(origen), encoding="utf-8")

        resultado = pa.restaurar(entrada)

        self.assertEqual(resultado["motivo"], "carpeta_fuera_de_raiz")
        self.assertFalse(afuera.exists())
        self.assertTrue((entrada / letra.name).is_file())

    def vencer(self, entrada, segundos=1):
        origen = json.loads((entrada / "origen.json").read_text(encoding="utf-8"))
        origen["eliminado"] = time.time() - pa.PLAZO_PAPELERA_S - segundos
        (entrada / "origen.json").write_text(json.dumps(origen), encoding="utf-8")

    def test_vaciar_la_papelera_borra_los_videos_propios_a_las_24_horas_y_no_antes(self):
        # Defecto: una papelera de videos de 1,5 GB que no se vacía nunca libera el disco que se
        # buscaba; una que borra antes de las 24 h no deja deshacer.
        vieja_cancion = self.cancion("anagnorisis")
        reciente_cancion = self.cancion("a-una-ninfa")
        letra = self.letra_vieja()
        for archivo in (vieja_cancion, reciente_cancion, letra):
            self.subido(archivo, video_id=archivo.stem)
        vieja = Path(pa.papelera_original(vieja_cancion)["papelera"])
        reciente = Path(pa.papelera_original(reciente_cancion)["papelera"])
        de_letra = Path(pa.papelera_original(letra)["papelera"])
        self.vencer(vieja)
        self.vencer(de_letra)
        origen = json.loads((reciente / "origen.json").read_text(encoding="utf-8"))
        origen["eliminado"] = time.time() - pa.PLAZO_PAPELERA_S + 60
        (reciente / "origen.json").write_text(json.dumps(origen), encoding="utf-8")

        resultado = pa.vaciar_papelera()

        self.assertTrue(resultado["ok"], resultado)
        self.assertCountEqual(resultado["vaciadas"], [str(vieja), str(de_letra)])
        self.assertFalse(vieja.exists())
        self.assertFalse(de_letra.exists())
        self.assertTrue((reciente / "a-una-ninfa.mp4").is_file())

    def test_vaciar_la_papelera_sigue_vaciando_la_de_los_albumes_y_restaurar_sus_filas(self):
        # Defecto: sumar las papeleras de los videos propios dejó de vaciar la de los álbumes, o
        # restaurar un álbum dejó de sacar del registro la fila que puso `eliminar`.
        album = self.album / "Banda - Corto (2025) [EP]"
        album.mkdir()
        (album / "01. pista.flac").write_bytes(b"audio")
        otro = self.album / "Banda - Otro (2024)"
        otro.mkdir()
        entrada = Path(pa.eliminar(album, raices=(self.album,))["papelera"])
        viejo = Path(pa.eliminar(otro, raices=(self.album,))["papelera"])
        self.vencer(viejo)
        letra = self.letra_vieja()
        self.subido(letra)
        de_letra = Path(pa.papelera_original(letra)["papelera"])
        self.vencer(de_letra)

        resultado = pa.vaciar_papelera()

        self.assertCountEqual(resultado["vaciadas"], [str(viejo), str(de_letra)])
        self.assertTrue((entrada / album.name / "01. pista.flac").is_file())
        self.assertTrue(pa.restaurar(str(entrada))["ok"])
        filas = rp.leer(pa.REGISTRO_PUBLICADOS).filas
        self.assertEqual([f["nombre"] for f in filas], ["Banda - Otro (2024)"])

    # -- la línea de comandos --------------------------------------------------------

    def test_los_subcomandos_de_videos_propios_llaman_a_sus_pasos(self):
        # Defecto: el servicio los lanza por línea de comandos; sin el subcomando el paso termina
        # con un error de argparse y el servicio no recibe ningún JSON.
        salida = io.StringIO()
        with mock.patch.object(pa, "siguiente_original", return_value={"ok": True}) as siguiente, \
                mock.patch.object(pa, "subir_original", return_value={"ok": True}) as subir, \
                mock.patch.object(pa, "papelera_original", return_value={"ok": True}) as papelera, \
                contextlib.redirect_stdout(salida):
            self.assertEqual(pa.main(["siguiente_original", "--excluir=/a/x.mp4", "--excluir=/b/y.mp4"]), 0)
            self.assertEqual(pa.main(["subir_original", "--archivo=/a/x.mp4"]), 0)
            self.assertEqual(pa.main(["papelera_original", "--archivo=/a/x.mp4"]), 0)
        siguiente.assert_called_once_with(excluir=["/a/x.mp4", "/b/y.mp4"])
        subir.assert_called_once_with("/a/x.mp4")
        papelera.assert_called_once_with("/a/x.mp4")


class TestCredencialesSinRed(unittest.TestCase):
    """Sin red, los pasos que prueban las credenciales de subida responden `sin_conexion`.

    El 2026-11-15 el servicio arrancó antes que el DNS: `programar` probó las cinco credenciales,
    ninguna pudo refrescar su token y respondió `sin_credenciales` (13:34 y 19:29). Las
    credenciales estaban bien: con la red arriba, el mismo paso respondió enseguida.
    Los tokens son reales y vencidos, y google-auth los refresca de verdad: el DNS caído se
    simula en `socket.getaddrinfo`, así que ningún pedido sale de la máquina.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.credenciales = self.tmp / "credentials"
        self.credenciales.mkdir()
        self.raiz = self.tmp / "Renderizando"
        self.carpeta = self.raiz / "Banda - Album"
        self.carpeta.mkdir(parents=True)
        self.parches = [
            mock.patch.object(auth, "CREDENTIALS_DIR", self.credenciales),
            mock.patch.object(pa, "DIR_LOGS", self.tmp / "logs"),
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "pendientes.json"),
            mock.patch.object(pa, "PROGRAMADOS_JSONL", self.tmp / "programados.jsonl"),
            mock.patch.object(pa, "REGISTRO_PUBLICADOS", self.tmp / "ya_publicados.tsv"),
            mock.patch.object(pa, "MAPEO_JSON", self.tmp / "mapeo_canal.json"),
        ]
        for parche in self.parches:
            parche.start()
        auth.reset_exhausted_credentials()
        self.uploader = SimpleNamespace(
            cargar_env=lambda: None,
            probar_credenciales_disponibles=auth.probar_credenciales_disponibles,
        )

    def tearDown(self):
        for parche in self.parches:
            parche.stop()
        auth.reset_exhausted_credentials()
        shutil.rmtree(self.tmp)

    def credencial(self, numero, refresh_token="refresco"):
        """Un par client_secrets/token de subida con el token vencido."""
        (self.credenciales / f"client_secrets_upload_{numero}.json").write_text("{}", encoding="utf-8")
        token = {
            "token": "vencido",
            "refresh_token": refresh_token,
            "client_id": "cliente",
            "client_secret": "secreto",
            "scopes": auth.SCOPES,
            "expiry": "2000-01-01T00:00:00Z",
        }
        (self.credenciales / f"token_upload_{numero}.json").write_text(json.dumps(token), encoding="utf-8")

    def resultados(self):
        pasos = {
            "subir": lambda: pa.subir(self.carpeta, uploader=self.uploader, raices=(self.raiz,)),
            "programar": lambda: pa.programar("VID1", uploader=self.uploader),
            "mapear_canal": lambda: pa.mapear_canal(uploader=self.uploader),
            "eliminar_video": lambda: pa.eliminar_video("VID1", uploader=self.uploader),
            "sembrar_publicados": lambda: pa.sembrar_publicados(uploader=self.uploader),
        }
        for nombre, paso in pasos.items():
            auth.reset_exhausted_credentials()
            yield nombre, paso()

    def test_sin_red_cada_paso_responde_sin_conexion(self):
        # Defecto: el paso respondía `sin_credenciales` y el aviso culpaba a credenciales sanas.
        self.credencial(1)
        self.credencial(2)
        dns_caido = socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

        with mock.patch("socket.getaddrinfo", side_effect=dns_caido):
            resultados = list(self.resultados())

        for nombre, resultado in resultados:
            with self.subTest(paso=nombre):
                self.assertFalse(resultado["ok"])
                self.assertEqual(resultado["motivo"], "sin_conexion")
                self.assertIn("TransportError", resultado["detalle"])

    def test_sin_tokens_que_se_puedan_renovar_sigue_siendo_sin_credenciales(self):
        # Lo de antes se mantiene: un token vencido sin refresh_token no sirve, haya red o no.
        # Sin refresh_token no se intenta refrescar: el paso no toca la red.
        self.credencial(1, refresh_token=None)

        with mock.patch("socket.getaddrinfo") as dns:
            resultados = list(self.resultados())

        dns.assert_not_called()
        for nombre, resultado in resultados:
            with self.subTest(paso=nombre):
                self.assertFalse(resultado["ok"])
                self.assertEqual(resultado["motivo"], "sin_credenciales")


class PlaywrightFalso:
    """Registra con qué argumentos se lanza el navegador, sin abrir ninguno."""

    def __init__(self):
        self.lanzamientos = []
        self.chromium = SimpleNamespace(launch_persistent_context=self.lanzar)

    def lanzar(self, **kwargs):
        self.lanzamientos.append(kwargs)
        return "contexto"


class TestSesionDeStudio(unittest.TestCase):
    def test_el_navegador_se_lanza_con_acceso_al_llavero_y_sin_firma_de_headless(self):
        # Sin esto Brave no descifra las cookies copiadas y Studio pide iniciar sesión.
        playwright = PlaywrightFalso()
        contexto = pa.abrir_contexto_studio(playwright, Path("/perfil"), True, "/usr/bin/brave", "Default")
        self.assertEqual(contexto, "contexto")
        (lanzamiento,) = playwright.lanzamientos
        self.assertIn("--password-store=basic", lanzamiento["ignore_default_args"])
        self.assertIn("--use-mock-keychain", lanzamiento["ignore_default_args"])
        self.assertNotIn("Headless", lanzamiento["user_agent"])
        self.assertIn("--profile-directory=Default", lanzamiento["args"])
        self.assertEqual(lanzamiento["executable_path"], "/usr/bin/brave")

    def test_servicio_arrancado_antes_del_escritorio_toma_las_variables_del_gestor_de_usuario(self):
        # Con linger el servicio puede arrancar sin XDG_CURRENT_DESKTOP; sin él Brave no elige
        # el llavero de KDE y Studio vuelve a pedir iniciar sesión.
        gestor = "XDG_CURRENT_DESKTOP=KDE\nKDE_SESSION_VERSION=6\nPATH=/otro\n"
        with mock.patch.dict(pa.os.environ, {"PATH": "/usr/bin"}, clear=True), \
                mock.patch.object(pa.subprocess, "run", return_value=SimpleNamespace(stdout=gestor)):
            entorno = pa.entorno_del_navegador()
        self.assertEqual(entorno["XDG_CURRENT_DESKTOP"], "KDE")
        self.assertEqual(entorno["KDE_SESSION_VERSION"], "6")
        self.assertEqual(entorno["PATH"], "/usr/bin")

    def test_con_el_escritorio_ya_definido_no_se_consulta_al_gestor(self):
        with mock.patch.dict(pa.os.environ, {"XDG_CURRENT_DESKTOP": "GNOME"}, clear=True), \
                mock.patch.object(pa.subprocess, "run") as correr:
            entorno = pa.entorno_del_navegador()
        self.assertEqual(entorno["XDG_CURRENT_DESKTOP"], "GNOME")
        correr.assert_not_called()


class PaginaFalsa:
    url = "https://studio.youtube.com/"

    def __init__(self, falla_al_abrir=False):
        self.falla_al_abrir = falla_al_abrir

    def goto(self, url, **kwargs):
        if self.falla_al_abrir:
            raise playwright_api.Error("net::ERR_INTERNET_DISCONNECTED")

    def wait_for_load_state(self, *args, **kwargs):
        pass

    def screenshot(self, path):
        pass


class ContextoFalso:
    def __init__(self, cierra_mal=False, pagina=None):
        self.cierra_mal = cierra_mal
        self.pages = [pagina or PaginaFalsa()]

    def close(self):
        if self.cierra_mal:
            raise playwright_api.Error("Target closed")


class PlaywrightQueArranca:
    def __enter__(self):
        return SimpleNamespace()

    def __exit__(self, *args):
        return False


class PlaywrightQueNoArranca:
    def __enter__(self):
        raise playwright_api.Error("el driver no arranca")

    def __exit__(self, *args):
        return False


class TestActivarMonetizacionNuncaLanza(unittest.TestCase):
    """`activar_monetizacion_en_studio` promete devolver siempre un diccionario."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def activar(self, playwright, contexto=None, paso=None):
        paso = paso or (lambda pagina, video_id, captura: {"estado": "activada", "captura": None})
        with mock.patch.object(pa, "DIR_CAPTURAS", self.tmp), \
                mock.patch.object(pa, "preparar_perfil_studio", return_value=("/perfil", None, "Default")), \
                mock.patch.object(playwright_api, "sync_playwright", return_value=playwright), \
                mock.patch.object(pa, "abrir_contexto_studio", return_value=contexto or ContextoFalso()), \
                mock.patch("studio_monetizacion.activar_monetizacion", paso):
            return pa.activar_monetizacion_en_studio("V1")

    def test_un_error_al_cerrar_el_navegador_no_descarta_el_resultado(self):
        resultado = self.activar(PlaywrightQueArranca(), ContextoFalso(cierra_mal=True))
        self.assertEqual(resultado["estado"], "activada")

    def test_si_el_driver_de_playwright_no_arranca_devuelve_fallo(self):
        resultado = self.activar(PlaywrightQueNoArranca())
        self.assertEqual((resultado["estado"], resultado["motivo"]), ("fallo", "error_navegador"))

    def test_si_studio_no_carga_devuelve_fallo(self):
        contexto = ContextoFalso(pagina=PaginaFalsa(falla_al_abrir=True))
        resultado = self.activar(PlaywrightQueArranca(), contexto)
        self.assertEqual((resultado["estado"], resultado["motivo"]), ("fallo", "error_navegador"))

    def test_sin_ejecutable_del_navegador_se_usa_la_version_por_defecto(self):
        self.assertEqual(pa.version_del_navegador(None), pa.VERSION_STUDIO_POR_DEFECTO)


URL_SELECTOR_DE_CANAL = (
    "https://www.youtube.com/signin_prompt?app=desktop&next=https%3A%2F%2Fstudio.youtube.com%2F"
)


class StudioConVariosCanales:
    """Studio que, como el de verdad, a veces manda a "Selecciona un canal"."""

    def __init__(self, pide_canal, canales=("Daniel Banariba Drummer", "Daniel Banariba", "Alejandro Banariba")):
        self.pide_canal = pide_canal
        self.canales = canales
        self.elegidos = []

    def studio(self, ruta):
        if self.pide_canal:
            # Un 302 no pasa por la ruta del otro dominio: se redirige desde la página.
            cuerpo = f'<script>location.replace("{URL_SELECTOR_DE_CANAL}")</script>'
        else:
            cuerpo = "<h1>Panel del canal</h1>"
        ruta.fulfill(status=200, body=cuerpo, content_type="text/html; charset=utf-8")

    def youtube(self, ruta):
        url = urlparse(ruta.request.url)
        if url.path == "/elegir":
            self.elegidos.append(parse_qs(url.query)["canal"][0])
            self.pide_canal = False
            cuerpo = '<script>location.replace("https://studio.youtube.com/")</script>'
        else:
            filas = "".join(
                f'<div onclick="location.href = \'/elegir?canal={quote(canal)}\'">'
                f"<img alt=''><div><span>{canal}</span><span>8010 suscriptores</span></div></div>"
                for canal in self.canales
            )
            # Detrás del diálogo queda la página de configuración, con el nombre de la cuenta oculto.
            cuerpo = (
                "<nav>Configuración</nav><span hidden>Daniel Banariba</span>"
                f"<div role='dialog'><h2>Selecciona un canal</h2>{filas}"
                "<label><input type='checkbox'> No volver a preguntar</label></div>"
            )
        ruta.fulfill(status=200, body=cuerpo, content_type="text/html; charset=utf-8")


class TestElegirCanalDeStudio(unittest.TestCase):
    """La cuenta tiene varios canales: los pasos de Studio tienen que entrar con "Daniel Banariba"."""

    def setUp(self):
        self.playwright = playwright_api.sync_playwright().start()
        self.addCleanup(self.playwright.stop)
        try:
            self.navegador = self.playwright.chromium.launch(headless=True)
        except playwright_api.Error as exc:
            self.skipTest(f"sin Chromium: {exc}")
        self.addCleanup(self.navegador.close)

    def abrir_studio(self, youtube):
        contexto = self.navegador.new_context()
        contexto.route("https://studio.youtube.com/**", youtube.studio)
        contexto.route("https://www.youtube.com/**", youtube.youtube)
        with mock.patch.object(pa, "preparar_perfil_studio", return_value=("/perfil", None, "Default")), \
                mock.patch.object(playwright_api, "sync_playwright", return_value=PlaywrightQueArranca()), \
                mock.patch.object(pa, "abrir_contexto_studio", return_value=contexto), \
                mock.patch.object(pa, "ESPERA_CANAL_MS", 2000):
            with pa.pagina_de_studio() as pagina:
                return pagina.url

    def test_si_youtube_pide_elegir_canal_elige_daniel_banariba_y_sigue_a_studio(self):
        youtube = StudioConVariosCanales(pide_canal=True)
        url = self.abrir_studio(youtube)
        self.assertEqual(youtube.elegidos, ["Daniel Banariba"])
        self.assertTrue(url.startswith("https://studio.youtube.com/"), url)

    def test_sin_la_pregunta_entra_a_studio_sin_elegir_nada(self):
        youtube = StudioConVariosCanales(pide_canal=False)
        url = self.abrir_studio(youtube)
        self.assertEqual(youtube.elegidos, [])
        self.assertTrue(url.startswith("https://studio.youtube.com/"), url)

    def test_si_el_canal_no_esta_en_la_lista_falla_sin_elegir_otro(self):
        youtube = StudioConVariosCanales(pide_canal=True, canales=("Daniel Banariba Drummer", "Alejandro Banariba"))
        with self.assertRaises(pa.NavegadorNoDisponible) as error:
            self.abrir_studio(youtube)
        self.assertEqual(error.exception.motivo, "canal_no_disponible")
        self.assertEqual(youtube.elegidos, [])


class Llamada:
    def __init__(self, resultado):
        self.resultado = resultado

    def execute(self):
        return self.resultado


class VideosFalsos:
    def __init__(self, estados, demora_actualizacion, catalogo=None):
        self.estados = list(estados)
        self.demora_actualizacion = demora_actualizacion
        self.catalogo = catalogo or {}
        self.actualizaciones = []

    def list(self, part, id):
        if "snippet" in part:  # el escaneo de publicados recientes
            return Llamada({"items": [self.catalogo[v] for v in id.split(",") if v in self.catalogo]})
        estado = self.estados.pop(0) if len(self.estados) > 1 else self.estados[0]
        status = {
            "privacyStatus": "private",
            "uploadStatus": "processed" if estado == "succeeded" else "uploaded",
            "embeddable": True,
        }
        return Llamada({"items": [{"status": status, "processingDetails": {"processingStatus": estado}}]})

    def update(self, part, body):
        time.sleep(self.demora_actualizacion)
        self.actualizaciones.append(body)
        return Llamada(body)


class VideoQueGuardaSuFecha:
    """Un video privado ya procesado. Como en YouTube, la fecha que manda `update` queda en su
    status."""

    def __init__(self, publica_en):
        self.status = {"privacyStatus": "private", "uploadStatus": "processed", "publishAt": publica_en.isoformat()}
        self.actualizaciones = []

    def list(self, part, id):
        status = dict(self.status)
        if "publishAt" in status:  # como la devuelve la API: en UTC, con "Z"
            utc = datetime.fromisoformat(status["publishAt"]).astimezone(timezone.utc)
            status["publishAt"] = utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        return Llamada({"items": [{"status": status, "processingDetails": {"processingStatus": "succeeded"}}]})

    def update(self, part, body):
        self.actualizaciones.append(body)
        self.status = dict(body["status"])
        return Llamada(body)

    def fechas(self):
        """Lo que la API da como programado para este video."""
        return {datetime.fromisoformat(self.status["publishAt"])} if "publishAt" in self.status else set()


class ListaDeSubidas:
    def __init__(self, ids):
        self.ids = ids

    def list(self, part, playlistId, maxResults):
        return Llamada({"items": [{"snippet": {"resourceId": {"videoId": v}}} for v in self.ids]})


class YouTubeFalso:
    def __init__(self, estados, demora_actualizacion=0.0, subidas=()):
        """`subidas`: (id, privacidad, publishedAt) de la lista de subidas del canal."""
        catalogo = {
            vid: {"id": vid, "snippet": {"publishedAt": cuando.isoformat()}, "status": {"privacyStatus": privacidad}}
            for vid, privacidad, cuando in subidas
        }
        self.videos_falsos = VideosFalsos(estados, demora_actualizacion, catalogo)
        self.subidas = ListaDeSubidas([vid for vid, _, _ in subidas])

    def videos(self):
        return self.videos_falsos

    def playlistItems(self):
        return self.subidas


def monetizacion_activada(video_id):
    return {"estado": "activada", "captura": "/tmp/monetizacion.png"}


def uploader_para_programar(youtube, programados=()):
    return SimpleNamespace(
        cargar_env=lambda: None,
        probar_credenciales_disponibles=lambda prefix, es_error_de_red=None: (youtube, [], [], []),
        get_uploads_playlist_id=lambda cliente: "UU1",
        fetch_scheduled_publish_times=lambda cliente, max_items: (set(programados), {}),
        is_quota_error=lambda exc: False,
        is_invalid_grant_error=lambda exc: False,
        authenticate_next=lambda prefix: None,
    )


class SubidasPaginadas:
    """La lista de subidas del canal en páginas: [(título, video_id), ...] por página."""

    def __init__(self, paginas, falla_en=None):
        self.paginas = paginas
        self.falla_en = falla_en
        self.pedidas = []

    def list(self, part, playlistId, maxResults, pageToken=None):
        numero = int(pageToken or 0)
        self.pedidas.append(numero)
        if numero == self.falla_en:
            raise HttpError(httplib2.Response({"status": "500"}), b"backend error")
        respuesta = {
            "items": [
                {"snippet": {"title": titulo, "resourceId": {"videoId": video_id}}}
                for titulo, video_id in self.paginas[numero]
            ]
        }
        if numero + 1 < len(self.paginas):
            respuesta["nextPageToken"] = str(numero + 1)
        return Llamada(respuesta)


class TestSembrarPublicados(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        parches = [
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "pendientes.json"),
            mock.patch.object(pa, "DIR_LOGS", self.tmp / "logs"),
            mock.patch.object(pa, "DIR_AGENTE", self.tmp),
            mock.patch.object(pa, "REGISTRO_PUBLICADOS", self.tmp / "ya_publicados.tsv"),
        ]
        for parche in parches:
            parche.start()
            self.addCleanup(parche.stop)
        pa.DIR_LOGS.mkdir()
        resultados = {
            "servicio_eliminar_20261102-101010_aaaaaa.out": {"ok": True, "album": "Banda C - Tres (2019)"},
            "servicio_eliminar_20261102-111111_bbbbbb.out": {
                "ok": False, "motivo": "no_se_pudo_borrar", "album": "Banda D - Cuatro (2018)"},
            "servicio_eliminar_video_20261102-121212_cccccc.out": {
                "ok": True, "video_id": "vidZ", "titulo": "Banda Z - Borrado (2017)"},
        }
        for nombre, resultado in resultados.items():
            (pa.DIR_LOGS / nombre).write_text(json.dumps(resultado) + "\n", encoding="utf-8")
        (self.tmp / "servicio.json").write_text(
            json.dumps({"subidos": ["Banda E - Cinco (2021)"], "rechazados": ["Banda F - Seis (2016)"]}),
            encoding="utf-8",
        )

    def sembrar(self, subidas):
        youtube = SimpleNamespace(playlistItems=lambda: subidas)
        return pa.sembrar_publicados(uploader=uploader_para_programar(youtube))

    def canal(self, falla_en=None):
        return SubidasPaginadas([
            [("🇺🇸 BANDA A - UNO (2020) • [Death Metal] ⟨FULL ALBUM⟩", "vidA"), ("Deleted video", "vidX")],
            [("Banda B - Dos (Full Album)", "vidB")],
        ], falla_en=falla_en)

    def test_carga_todas_las_paginas_del_canal_los_eliminados_y_los_subidos(self):
        # Defecto: leer solo la primera página del canal, o no cargar lo que el servicio ya
        # eliminó o subió; también, anotar un eliminar que falló, un video borrado o un rechazo.
        subidas = self.canal()
        resultado = self.sembrar(subidas)

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(subidas.pedidas, [0, 1])
        self.assertEqual(resultado["agregados"], 4)
        registro = rp.leer(pa.REGISTRO_PUBLICADOS)
        esperado = {
            "Banda A - Uno (2020)": ("canal", "vidA"),
            "Banda B - Dos (2015) [EP]": ("canal", "vidB"),
            "Banda C - Tres (2019)": ("eliminar", ""),
            "Banda E - Cinco (2021)": ("subir", ""),
        }
        for album, (origen, video_id) in esperado.items():
            with self.subTest(album=album):
                fila = registro.buscar(album)
                self.assertEqual((fila["origen"], fila["video_id"]), (origen, video_id))
        for album in ("Banda D - Cuatro (2018)", "Banda Z - Borrado (2017)", "Banda F - Seis (2016)"):
            with self.subTest(album=album):
                self.assertIsNone(registro.buscar(album))

    def test_sembrar_otra_vez_no_duplica_ni_repite_un_video_ya_anotado(self):
        # Defecto: cada corrida vuelve a agregar las mismas filas, o el video ya anotado por
        # Subir se anota de nuevo con el título del canal.
        rp.anotar(pa.REGISTRO_PUBLICADOS, [("Banda A - Uno (2020)", "subir", "vidA")])

        primera = self.sembrar(self.canal())
        segunda = self.sembrar(self.canal())

        self.assertEqual((primera["agregados"], segunda["agregados"]), (3, 0))
        self.assertEqual(len(rp.leer(pa.REGISTRO_PUBLICADOS).filas), 4)

    def test_no_vuelve_a_anotar_un_album_devuelto_con_deshacer(self):
        # Defecto: el log de `eliminar` seguía ahí y sembrar volvía a anotar el álbum que el
        # usuario devolvió; el próximo `buscar` lo apartaba a Ya publicados/.
        resultados = {
            "servicio_restaurar_20261102-102020_dddddd.out": {"ok": True, "album": "Banda C - Tres (2019)"},
            "servicio_eliminar_20261102-103030_eeeeee.out": {"ok": True, "album": "Banda G - Siete (2015)"},
            "servicio_restaurar_20261102-104040_ffffff.out": {"ok": True, "album": "Banda G - Siete (2015)"},
            # Devuelto y eliminado otra vez: lo último que pasó es el eliminar.
            "servicio_eliminar_20261102-105050_abcdef.out": {"ok": True, "album": "Banda G - Siete (2015)"},
        }
        for nombre, resultado in resultados.items():
            (pa.DIR_LOGS / nombre).write_text(json.dumps(resultado) + "\n", encoding="utf-8")

        self.sembrar(self.canal())

        registro = rp.leer(pa.REGISTRO_PUBLICADOS)
        self.assertIsNone(registro.buscar("Banda C - Tres (2019)"))
        self.assertEqual(registro.buscar("Banda G - Siete (2015)")["origen"], "eliminar")

    def test_un_error_de_la_api_se_informa_y_no_anota_nada(self):
        # Defecto: la corrida termina con un traceback sin JSON, o informa ok con medio canal.
        resultado = self.sembrar(self.canal(falla_en=1))

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "error_api"))
        self.assertFalse(pa.REGISTRO_PUBLICADOS.exists())


class TestProgramar(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.parches = [
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "pendientes.json"),
            mock.patch.object(pa, "PROGRAMADOS_JSONL", self.tmp / "programados.jsonl"),
            mock.patch.object(pa, "DIR_LOGS", self.tmp / "logs"),
            # Los tests no dependen del día de la veda de config.py.
            mock.patch.object(pa, "PUBLICAR_DESDE", None),
        ]
        for parche in self.parches:
            parche.start()

    def tearDown(self):
        for parche in self.parches:
            parche.stop()
        shutil.rmtree(self.tmp)

    def test_margen_de_una_hora_cuenta_desde_que_termina_el_procesado(self):
        subido = datetime.now().astimezone() - timedelta(hours=3)
        pa.registrar_pendiente("V1", "Banda - Album", "Banda - Album", subido)
        youtube = YouTubeFalso(["processing", "succeeded"])
        esperas = []
        with mock.patch.object(pa.time, "sleep", esperas.append):
            resultado = pa.programar(
                "V1",
                esperar=True,
                revisar=lambda video_id: {"estado": "sin_reclamo", "reclamantes": []},
                activar=monetizacion_activada,
                uploader=uploader_para_programar(youtube),
            )
        self.assertTrue(resultado["ok"], resultado)
        self.assertGreaterEqual(max(esperas), 59 * 60)
        self.assertEqual(len(youtube.videos_falsos.actualizaciones), 1)
        self.assertEqual(pa.leer_pendientes(), [])

    def test_dos_programar_a_la_vez_no_eligen_la_misma_hora(self):
        contexto = multiprocessing.get_context("fork")
        resultados = contexto.Queue()

        def correr(video_id):
            # La demora abre la ventana entre elegir la hora y registrarla.
            uploader = uploader_para_programar(YouTubeFalso(["succeeded"], demora_actualizacion=0.5))
            resultados.put(
                pa.programar(video_id, reclamo=False, activar=monetizacion_activada, uploader=uploader)["publica_en"]
            )

        procesos = [contexto.Process(target=correr, args=(v,)) for v in ("V1", "V2")]
        for proceso in procesos:
            proceso.start()
        for proceso in procesos:
            proceso.join(timeout=30)
        horas = {resultados.get(timeout=5), resultados.get(timeout=5)}
        self.assertEqual(len(horas), 2, horas)

    def uploader_con_fila(self, video, fila=()):
        """La API ve programados los de `fila` y la fecha que tenga `video` en ese momento."""
        uploader = uploader_para_programar(SimpleNamespace(videos=lambda: video, playlistItems=lambda: ListaDeSubidas([])))
        uploader.fetch_scheduled_publish_times = lambda cliente, max_items: ({*fila, *video.fechas()}, {})
        return uploader

    def test_un_video_liberado_dos_veces_conserva_la_fecha_que_ya_tenia(self):
        # Defecto (2026-11-14): mapear_canal y seguir_impugnaciones liberaron el mismo video; el
        # segundo `programar` contó su propia fecha como tomada y lo mandó al final de la fila.
        ahora = datetime.now().astimezone().replace(microsecond=0)
        video = VideoQueGuardaSuFecha(pa.sumar_dos_anios(ahora))
        fila = [ahora + timedelta(minutes=30, hours=hora) for hora in range(48)]
        uploader = self.uploader_con_fila(video, fila)
        fallida = {"estado": "fallo", "motivo": "error_navegador"}

        primero = pa.programar("V1", reclamo=False, activar=lambda video_id: fallida, uploader=uploader)
        segundo = pa.programar("V1", reclamo=False, activar=monetizacion_activada, uploader=uploader)

        self.assertTrue(primero["ok"], primero)
        self.assertLess(datetime.fromisoformat(primero["publica_en"]), ahora + timedelta(days=3))
        self.assertTrue(segundo["ok"], segundo)
        self.assertEqual(segundo["publica_en"], primero["publica_en"])
        self.assertEqual(len(video.actualizaciones), 1)
        self.assertIn("ya estaba programado", segundo["resumen"])
        # La pasada que puso la fecha pudo fallar en la monetización: la segunda la intenta igual.
        self.assertEqual(segundo["monetizacion"]["estado"], "activada")

    def test_la_fecha_que_otro_programar_puso_mientras_esperaba_el_candado_no_se_mueve(self):
        # Defecto: seguir_impugnaciones no mira si ya corre un `programar` del video; el segundo
        # leyó el video aparcado antes de esperar el candado y, al entrar, lo movía igual.
        ahora = datetime.now().astimezone().replace(microsecond=0)
        en_la_fila = ahora + timedelta(hours=5)
        video = VideoQueGuardaSuFecha(pa.sumar_dos_anios(ahora))
        bloqueo_real = pa.bloqueo
        esperas = []

        @contextlib.contextmanager
        def bloqueo_tras_otro_programar(nombre):
            with bloqueo_real(nombre):
                if nombre == "programar" and not esperas:
                    esperas.append(nombre)
                    # El otro `programar` del mismo video terminó mientras este esperaba.
                    video.status["publishAt"] = en_la_fila.isoformat()
                    pa.registrar_programado("V1", "Banda - Disco", en_la_fila, False)
                yield

        with mock.patch.object(pa, "bloqueo", bloqueo_tras_otro_programar):
            resultado = pa.programar(
                "V1", reclamo=False, activar=monetizacion_activada, uploader=self.uploader_con_fila(video)
            )

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(datetime.fromisoformat(resultado["publica_en"]), en_la_fila)
        self.assertEqual(video.actualizaciones, [])

    def test_un_video_aparcado_hace_mas_de_un_anio_que_se_libera_entra_a_la_fila(self):
        # Defecto: tras un año aparcado, la fecha del reclamo queda a menos de un año; tomarla por
        # una ya elegida lo dejaba meses sin publicar después de liberarse.
        ahora = datetime.now().astimezone().replace(microsecond=0)
        aparcado_hasta = ahora + timedelta(days=300)
        pa.registrar_programado("V1", "Banda - Disco", aparcado_hasta, True)
        video = VideoQueGuardaSuFecha(aparcado_hasta)

        resultado = pa.programar(
            "V1", reclamo=False, activar=monetizacion_activada, uploader=self.uploader_con_fila(video)
        )

        self.assertTrue(resultado["ok"], resultado)
        self.assertLess(datetime.fromisoformat(resultado["publica_en"]), ahora + timedelta(days=1))
        self.assertEqual(len(video.actualizaciones), 1)

    def programar_un_video_que_la_api_no_ve(self, retiro):
        """`programar` de un video que `videos.list` no devuelve; `retiro` es lo que lee Studio."""
        registro = self.tmp / "ya_publicados.tsv"
        pa.registrar_pendiente("V1", "🇩🇪 Banda - Disco (2025)", "Banda - Disco (2025)", datetime.now().astimezone())
        bloqueado_al_leer = []

        def leer_retiro(video_id):
            # El perfil de Studio se comparte: la lectura va dentro del candado de `programar`.
            with open(self.tmp / "programar.lock", "w", encoding="utf-8") as candado:
                try:
                    fcntl.flock(candado, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    bloqueado_al_leer.append(False)
                except BlockingIOError:
                    bloqueado_al_leer.append(True)
            return retiro

        youtube = SimpleNamespace(videos=lambda: SimpleNamespace(list=lambda part, id: Llamada({"items": []})))
        with mock.patch.object(pa, "REGISTRO_PUBLICADOS", registro):
            resultado = pa.programar(
                "V1", esperar=True, leer_retiro=leer_retiro, uploader=uploader_para_programar(youtube)
            )
        return resultado, registro, bloqueado_al_leer

    def test_una_copia_de_un_video_retirado_sale_de_pendientes_y_su_album_queda_registrado(self):
        # Defecto: dejarlo en pendientes (se relanza en cada reinicio y nunca se publica), no
        # anotar el álbum (se vuelve a renderizar y a subir) o perder lo que dijo Studio.
        retiro = {
            "estado": "copia_retirada",
            "detalle": ["De: Naked Whipper Official"],
            "captura_studio": "/tmp/retiro_V1.png",
        }
        resultado, registro, bloqueado = self.programar_un_video_que_la_api_no_ve(retiro)
        self.assertEqual(
            {k: resultado.get(k) for k in ("ok", "motivo", "video_id", "titulo", "detalle", "captura_studio")},
            {
                "ok": False,
                "motivo": "copia_retirada",
                "video_id": "V1",
                "titulo": "🇩🇪 Banda - Disco (2025)",
                "detalle": ["De: Naked Whipper Official"],
                "captura_studio": "/tmp/retiro_V1.png",
            },
        )
        self.assertEqual(bloqueado, [True])
        self.assertIs(resultado["album_registrado"], True)
        self.assertEqual(pa.leer_pendientes(), [])
        filas = pa.registro_publicados.leer(registro).filas
        self.assertEqual([(f["nombre"], f["origen"], f["video_id"]) for f in filas], [("Banda - Disco (2025)", "subir", "V1")])

    def test_una_copia_sin_entrada_en_pendientes_no_dice_que_anoto_el_album(self):
        # Defecto: sin entrada en pendientes (un video liberado de un reclamo se reprograma sin
        # estar ahí) no hay álbum que anotar, pero el aviso aseguraba que quedó en el registro.
        registro = self.tmp / "ya_publicados.tsv"
        retiro = {"estado": "copia_retirada", "detalle": [], "captura_studio": None}
        with mock.patch.object(pa, "REGISTRO_PUBLICADOS", registro):
            resultado = pa.apartar_copia_retirada("V9", "Banda - Disco", retiro, self.tmp / "programar.out")
        self.assertIs(resultado["album_registrado"], False)
        self.assertFalse(registro.exists())

    def test_una_copia_de_un_album_ya_registrado_no_repite_la_fila(self):
        # Defecto: una fila por cada vez que se mira el video (el subir ya lo había anotado).
        registro = self.tmp / "ya_publicados.tsv"
        pa.registro_publicados.anotar(registro, [("Banda - Disco (2025)", "subir", "V1")])
        resultado, registro, _ = self.programar_un_video_que_la_api_no_ve(
            {"estado": "copia_retirada", "detalle": [], "captura_studio": None}
        )
        self.assertEqual(resultado["motivo"], "copia_retirada")
        self.assertEqual(len(pa.registro_publicados.leer(registro).filas), 1)

    def test_un_video_que_ni_la_api_ni_studio_tienen_sale_de_pendientes_sin_anotar_el_album(self):
        # Defecto: quedaba en pendientes y el servicio lo relanzaba en cada reinicio, con el mismo
        # aviso cada vez. El álbum no se anota: el video no está en YouTube.
        pa.registrar_pendiente("V2", "Otra - Banda (2024)", "Otra - Banda (2024)", datetime.now().astimezone())
        resultado, registro, bloqueado = self.programar_un_video_que_la_api_no_ve({"estado": "inexistente"})
        self.assertEqual(
            {k: resultado.get(k) for k in ("ok", "motivo", "video_id", "titulo")},
            {"ok": False, "motivo": "inexistente", "video_id": "V1", "titulo": "🇩🇪 Banda - Disco (2025)"},
        )
        self.assertEqual(bloqueado, [True])
        self.assertEqual([p["video_id"] for p in pa.leer_pendientes()], ["V2"])
        self.assertFalse(registro.exists())

    def test_un_video_que_no_existe_y_no_es_una_copia_sigue_como_antes(self):
        # Comportamiento previo: `no_existe`, el video sigue en pendientes y no se anota nada.
        resultado, registro, _ = self.programar_un_video_que_la_api_no_ve({"estado": "otro"})
        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "no_existe"))
        self.assertEqual([p["video_id"] for p in pa.leer_pendientes()], ["V1"])
        self.assertFalse(registro.exists())

    def programar_con(self, youtube, reclamo, activar):
        return pa.programar(
            "V1", reclamo=reclamo, activar=activar, uploader=uploader_para_programar(youtube)
        )

    def test_sin_reclamo_activa_la_monetizacion_antes_de_publicar_y_lo_informa(self):
        youtube = YouTubeFalso(["succeeded"])
        llamadas = []

        def activar(video_id):
            # Todavía no se tocó la privacidad del video.
            llamadas.append((video_id, list(youtube.videos_falsos.actualizaciones)))
            return {"estado": "activada", "captura": "/tmp/m.png"}

        resultado = self.programar_con(youtube, False, activar)
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(llamadas, [("V1", [])])
        self.assertEqual(resultado["monetizacion"]["estado"], "activada")
        self.assertEqual(len(youtube.videos_falsos.actualizaciones), 1)

    def test_con_reclamo_no_intenta_monetizar_y_sigue_dos_anios_adelante(self):
        youtube = YouTubeFalso(["succeeded"])

        def activar(video_id):
            raise AssertionError("un video con reclamo no se monetiza")

        antes = datetime.now().astimezone()
        resultado = self.programar_con(youtube, True, activar)
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["monetizacion"]["estado"], "omitida")
        publica_en = datetime.fromisoformat(resultado["publica_en"])
        self.assertEqual(publica_en.year, antes.year + 2)
        status = youtube.videos_falsos.actualizaciones[0]["status"]
        self.assertEqual((status["privacyStatus"], status["publishAt"]), ("private", resultado["publica_en"]))

    def test_si_la_monetizacion_falla_el_video_se_programa_igual_y_el_fallo_viaja_en_el_resultado(self):
        youtube = YouTubeFalso(["succeeded"])
        fallo = {"estado": "fallo", "motivo": "cuestionario_de_idoneidad", "captura": "/tmp/m.png"}
        resultado = self.programar_con(youtube, False, lambda video_id: fallo)
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["monetizacion"], fallo)
        self.assertEqual(len(youtube.videos_falsos.actualizaciones), 1)

    def programar_sin_activar_propio(self, youtube, monetizar):
        """`programar` como lo corre el servicio: sin `activar`, decide ACTIVAR_MONETIZACION.

        Studio no se abre de verdad: cada apertura se anota y falla como sin navegador.
        """
        aperturas = []

        def pagina_de_studio(*args, **kwargs):
            aperturas.append(args)
            raise pa.NavegadorNoDisponible("prueba")

        with mock.patch.object(pa, "ACTIVAR_MONETIZACION", monetizar), mock.patch.object(
            pa, "pagina_de_studio", pagina_de_studio
        ):
            resultado = pa.programar("V1", reclamo=False, uploader=uploader_para_programar(youtube))
        return resultado, aperturas

    def test_con_la_monetizacion_apagada_no_abre_studio_y_publica_sin_avisar_un_fallo(self):
        youtube = YouTubeFalso(["succeeded"])
        resultado, aperturas = self.programar_sin_activar_propio(youtube, False)
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(aperturas, [])
        self.assertEqual(
            resultado["monetizacion"], {"estado": "omitida", "motivo": "canal_sin_monetizacion"}
        )
        self.assertEqual(len(youtube.videos_falsos.actualizaciones), 1)
        self.assertNotIn("Monetización", resultado["resumen"])

    def test_con_la_monetizacion_encendida_sigue_intentando_activarla_en_studio(self):
        youtube = YouTubeFalso(["succeeded"])
        resultado, aperturas = self.programar_sin_activar_propio(youtube, True)
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(len(aperturas), 1)
        self.assertEqual(resultado["monetizacion"], {"estado": "fallo", "motivo": "prueba"})
        self.assertEqual(len(youtube.videos_falsos.actualizaciones), 1)

    def test_un_fallo_inesperado_del_paso_de_studio_no_frena_la_publicacion(self):
        errores = [
            playwright_api.Error("Target closed"),
            playwright_api.TimeoutError("Timeout 30000ms"),
            OSError("sin espacio"),
            ImportError("playwright"),
            subprocess.SubprocessError("brave"),
            pa.NavegadorNoDisponible("sin_perfil_de_navegador"),
        ]
        for error in errores:
            with self.subTest(error=type(error).__name__):
                youtube = YouTubeFalso(["succeeded"])

                def activar(video_id, error=error):
                    raise error

                resultado = self.programar_con(youtube, False, activar)
                self.assertTrue(resultado["ok"], resultado)
                self.assertEqual(resultado["monetizacion"]["estado"], "fallo")
                self.assertEqual(len(youtube.videos_falsos.actualizaciones), 1)

    def test_la_fecha_se_elige_despues_del_paso_de_studio_que_tarda_minutos(self):
        # El paso de Studio tarda: una fecha calculada antes puede quedar en el pasado al enviarla.
        class RelojFalso(datetime):
            adelanto = timedelta(0)

            @classmethod
            def now(cls, tz=None):
                return super().now(tz) + cls.adelanto

        def activar_lento(video_id):
            RelojFalso.adelanto += timedelta(minutes=3)
            return {"estado": "activada", "captura": None}

        publicado = datetime.now().astimezone() - timedelta(minutes=59)
        youtube = YouTubeFalso(["succeeded"], subidas=[("P1", "public", publicado)])
        with mock.patch.object(pa, "datetime", RelojFalso):
            resultado = self.programar_con(youtube, False, activar_lento)
            ahora_al_enviar = RelojFalso.now().astimezone()
        self.assertTrue(resultado["ok"], resultado)
        status = youtube.videos_falsos.actualizaciones[0]["status"]
        # Con el reloj al día, el publicado de hace 59 min ya cumplió su hora: se publica en el acto.
        self.assertEqual(status["privacyStatus"], "public", status)
        self.assertLessEqual(datetime.fromisoformat(resultado["publica_en"]), ahora_al_enviar)

    def programar_con_reclamantes(self, reclamantes, lista_negra="umg\n"):
        """`programar` revisando Studio: el video tiene reclamo de `reclamantes`."""
        archivo = self.tmp / "lista_negra_reclamantes.txt"
        if lista_negra is not None:
            archivo.write_text(lista_negra, encoding="utf-8")
        subido = datetime.now().astimezone() - timedelta(hours=3)
        pa.registrar_pendiente("V1", "Banda - Album", "Banda - Album", subido)
        youtube = YouTubeFalso(["succeeded"])
        with (
            mock.patch.object(pa, "LISTA_NEGRA_RECLAMANTES", archivo),
            mock.patch.object(pa.time, "sleep"),
        ):
            resultado = pa.programar(
                "V1",
                esperar=True,
                revisar=lambda video_id: {
                    "estado": "con_reclamo",
                    "reclamantes": reclamantes,
                    "captura_studio": "/tmp/studio_V1.png",
                },
                activar=monetizacion_activada,
                uploader=uploader_para_programar(youtube),
            )
        self.assertTrue(resultado["ok"], resultado)
        return resultado, youtube

    def assertProgramadoDosAniosAdelante(self, resultado, youtube):
        publica_en = datetime.fromisoformat(resultado["publica_en"])
        self.assertEqual(publica_en.year, datetime.now().astimezone().year + 2)
        status = youtube.videos_falsos.actualizaciones[0]["status"]
        self.assertEqual((status["privacyStatus"], status["publishAt"]), ("private", resultado["publica_en"]))

    def test_un_reclamante_de_la_lista_negra_viaja_en_el_resultado_y_el_video_sigue_dos_anios_adelante(self):
        # Defecto: no cruzar a los reclamantes con la lista negra (el servicio no se enteraría),
        # o dejar que la coincidencia cambie la fecha: borrar el video es decisión del usuario.
        resultado, youtube = self.programar_con_reclamantes(
            ["Believe Music", "Believe Music, UMG", "en nombre de Church Road Records"]
        )
        self.assertEqual(resultado["reclamantes_en_lista_negra"], ["Believe Music, UMG"])
        # El aviso de Telegram lleva la captura de Studio: tiene que viajar en el resultado.
        self.assertEqual(resultado["captura_studio"], "/tmp/studio_V1.png")
        self.assertEqual(
            resultado["reclamantes"],
            ["Believe Music", "Believe Music, UMG", "en nombre de Church Road Records"],
        )
        self.assertProgramadoDosAniosAdelante(resultado, youtube)

    def test_reclamantes_fuera_de_la_lista_negra_no_se_marcan_y_el_video_sigue_dos_anios_adelante(self):
        # Comportamiento previo: un video con reclamo de un sello que no está en la lista
        # se programa igual que siempre y no genera ningún aviso nuevo.
        resultado, youtube = self.programar_con_reclamantes(["Believe Music"])
        self.assertEqual(resultado["reclamantes_en_lista_negra"], [])
        self.assertEqual(resultado["reclamantes"], ["Believe Music"])
        self.assertProgramadoDosAniosAdelante(resultado, youtube)

    def test_sin_el_archivo_de_la_lista_negra_el_video_se_programa_igual(self):
        # Defecto: que un archivo borrado o ilegible frene la programación del video.
        resultado, youtube = self.programar_con_reclamantes(["Believe Music, UMG"], lista_negra=None)
        self.assertEqual(resultado["reclamantes_en_lista_negra"], [])
        self.assertProgramadoDosAniosAdelante(resultado, youtube)

    def programar_sin_reclamo(self, youtube, programados=()):
        resultado = pa.programar(
            "V1",
            reclamo=False,
            activar=monetizacion_activada,
            uploader=uploader_para_programar(youtube, programados),
        )
        self.assertTrue(resultado["ok"], resultado)
        return resultado, youtube.videos_falsos.actualizaciones[-1]["status"]

    def test_sin_reclamo_ni_videos_cerca_se_publica_en_el_acto_sin_contarse_a_si_mismo(self):
        ahora = datetime.now().astimezone()
        subidas = [
            ("V1", "private", ahora - timedelta(minutes=5)),  # el propio video, recién subido
            ("P0", "public", ahora - timedelta(hours=3)),
        ]
        resultado, status = self.programar_sin_reclamo(YouTubeFalso(["succeeded"], subidas=subidas))
        self.assertEqual(status["privacyStatus"], "public")
        self.assertNotIn("publishAt", status)
        self.assertTrue(resultado["publicado_ahora"])
        self.assertIn("publicado ahora", resultado["resumen"])

    def test_publicado_hace_20_minutos_el_video_espera_hasta_cumplir_la_hora(self):
        publicado = (datetime.now().astimezone() - timedelta(minutes=20)).replace(microsecond=0)
        youtube = YouTubeFalso(["succeeded"], subidas=[("P1", "public", publicado)])
        resultado, status = self.programar_sin_reclamo(youtube)
        self.assertEqual(status["privacyStatus"], "private")
        self.assertEqual(status["publishAt"], (publicado + timedelta(hours=1)).isoformat())
        self.assertFalse(resultado["publicado_ahora"])
        self.assertIn("programado para", resultado["resumen"])

    def test_un_video_programado_a_menos_de_una_hora_empuja_la_fecha(self):
        programado = (datetime.now().astimezone() + timedelta(minutes=30)).replace(microsecond=0)
        resultado, status = self.programar_sin_reclamo(YouTubeFalso(["succeeded"]), [programado])
        self.assertEqual(status["publishAt"], (programado + timedelta(hours=1)).isoformat())

    def test_un_publicado_viejo_o_un_privado_no_frenan_la_publicacion(self):
        ahora = datetime.now().astimezone()
        subidas = [
            ("PRIV", "private", ahora - timedelta(minutes=10)),
            ("VIEJO", "public", ahora - timedelta(minutes=61)),
        ]
        resultado, status = self.programar_sin_reclamo(YouTubeFalso(["succeeded"], subidas=subidas))
        self.assertTrue(resultado["publicado_ahora"])

    def test_durante_la_veda_un_video_sin_reclamo_queda_programado_para_el_primer_dia_permitido(self):
        desde = (datetime.now().astimezone() + timedelta(days=51)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        with mock.patch.object(pa, "PUBLICAR_DESDE", desde):
            resultado, status = self.programar_sin_reclamo(YouTubeFalso(["succeeded"]))
        self.assertEqual((status["privacyStatus"], status["publishAt"]), ("private", desde.isoformat()))
        self.assertFalse(resultado["publicado_ahora"])
        self.assertIn(f"programado para {desde:%Y-%m-%d %H:%M}", resultado["resumen"])

    def test_durante_la_veda_el_segundo_video_sale_una_hora_despues_del_primero(self):
        # El primero queda solo en el registro local, semanas adelante: el segundo tiene que verlo.
        desde = (datetime.now().astimezone() + timedelta(days=51)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        with mock.patch.object(pa, "PUBLICAR_DESDE", desde):
            self.programar_sin_reclamo(YouTubeFalso(["succeeded"]))
            _, status = self.programar_sin_reclamo(YouTubeFalso(["succeeded"]))
        self.assertEqual(status["publishAt"], (desde + timedelta(hours=1)).isoformat())

    def test_el_segundo_video_espera_una_hora_al_primero_aunque_la_api_aun_no_lo_liste(self):
        primero, _ = self.programar_sin_reclamo(YouTubeFalso(["succeeded"]))
        segundo, status = self.programar_sin_reclamo(YouTubeFalso(["succeeded"]))
        self.assertTrue(primero["publicado_ahora"])
        publicado_el_primero = datetime.fromisoformat(primero["publica_en"])
        self.assertEqual(
            datetime.fromisoformat(status["publishAt"]), publicado_el_primero + timedelta(hours=1)
        )

    def test_un_video_que_ya_no_esta_en_pendientes_toma_el_titulo_de_su_ultima_programacion(self):
        # Defecto: un video que se vuelve a programar al liberarse su reclamo (ya no está en
        # pendientes) se anuncia con su id en lugar del título.
        pa.registrar_programado("V1", "Banda - Album", momento("2028-11-04 18:00"), True)
        resultado, _ = self.programar_sin_reclamo(YouTubeFalso(["succeeded"]))
        self.assertEqual(resultado["titulo"], "Banda - Album")
        self.assertTrue(resultado["resumen"].startswith("🎉✅ Banda - Album\n"), resultado["resumen"])

    def test_el_resumen_dice_publicado_ahora_o_programado_para(self):
        cuando = momento("2026-11-02 18:00")
        ahora = pa.armar_resumen_programado("T", cuando, False, [], publicado_ahora=True)
        self.assertEqual(ahora, "🎉✅ T\nSin reclamos: publicado ahora.")
        luego = pa.armar_resumen_programado("T", cuando, False, [], publicado_ahora=False)
        self.assertEqual(luego, "✓ T\nSin reclamos: programado para 2026-11-02 18:00.")

    def test_el_resumen_de_un_video_con_reclamo_no_promete_apelar(self):
        # Nada apela un reclamo: apelar una impugnación rechazada arriesga un strike.
        cuando = momento("2028-11-11 07:00")
        texto = pa.armar_resumen_programado("T", cuando, True, ["The Orchard Music"])
        self.assertEqual(
            texto,
            "⚠️ T\nTiene reclamo (The Orchard Music): programado para 2028-11-11 07:00, "
            "hasta que se resuelva el reclamo.",
        )


class ServidorKeepAliveQueMuere:
    """Servidor HTTPS/1.1 local que cierra la conexión keep-alive tras el primer pedido.

    Cierra con FIN y luego RST (SO_LINGER 0), como un servidor que descartó una
    conexión ociosa: el siguiente envío del cliente falla con EPIPE.
    """

    def __init__(self, directorio):
        self.certificado = directorio / "certificado.pem"
        clave = directorio / "clave.pem"
        subprocess.run(
            [
                "openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                "-nodes", "-keyout", str(clave), "-out", str(self.certificado), "-days", "2",
                "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1",
            ],
            check=True,
            capture_output=True,
        )
        self.pedidos = 0
        servidor = self

        class Manejador(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                servidor.pedidos += 1
                cuerpo = json.dumps({"items": [], "pedido": servidor.pedidos}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(cuerpo)))
                self.end_headers()
                self.wfile.write(cuerpo)
                if servidor.pedidos == 1:
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    self.close_connection = True

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Manejador)
        self.http.daemon_threads = True
        contexto = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        contexto.load_cert_chain(self.certificado, clave)
        self.http.socket = contexto.wrap_socket(self.http.socket, server_side=True)
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()

    def cerrar(self):
        self.http.shutdown()
        self.http.server_close()

    def cliente_youtube(self):
        """Mismo armado que en producción: googleapiclient + AuthorizedHttp + httplib2."""
        raiz = f"https://127.0.0.1:{self.http.server_address[1]}/"
        documento = {
            "kind": "discovery#restDescription",
            "name": "prueba",
            "version": "v1",
            "protocol": "rest",
            "rootUrl": raiz,
            "servicePath": "",
            "baseUrl": raiz,
            "basePath": "/",
            "parameters": {},
            "resources": {
                "videos": {
                    "methods": {
                        "list": {
                            "id": "prueba.videos.list",
                            "path": "videos",
                            "httpMethod": "GET",
                            "parameters": {},
                            "response": {"$ref": "Lista"},
                        }
                    }
                }
            },
            "schemas": {"Lista": {"id": "Lista", "type": "object", "properties": {}}},
        }
        http = AuthorizedHttp(Credentials(token="falso"), http=httplib2.Http(ca_certs=str(self.certificado)))
        return build_from_document(documento, http=http)


class ClienteQueFalla:
    """Cliente YouTube falso: lanza los errores indicados antes de responder."""

    def __init__(self, errores, respuesta=None):
        self.errores = list(errores)
        self.respuesta = respuesta if respuesta is not None else {"items": []}
        self.llamadas = 0
        self.cierres = 0

    def close(self):
        self.cierres += 1

    def videos(self):
        return self

    def playlistItems(self):
        return self

    def list(self, **kwargs):
        return self._ejecutable()

    def update(self, part, body):
        return self._ejecutable()

    def _ejecutable(self):
        cliente = self

        class Ejecutable:
            def execute(self):
                cliente.llamadas += 1
                if cliente.errores:
                    raise cliente.errores.pop(0)
                return cliente.respuesta

        return Ejecutable()


class LlamadaQueFalla:
    def __init__(self, error):
        self.error = error

    def execute(self):
        raise self.error


class VideosConConexionMuerta(VideosFalsos):
    """La 2.ª consulta y la 1.ª actualización fallan como en una conexión keep-alive cerrada."""

    def __init__(self, estados):
        super().__init__(estados, 0.0)
        self.consultas = 0
        self.intentos_de_actualizar = 0

    def list(self, part, id):
        self.consultas += 1
        llamada = super().list(part, id)
        return LlamadaQueFalla(BrokenPipeError(32, "Broken pipe")) if self.consultas == 2 else llamada

    def update(self, part, body):
        self.intentos_de_actualizar += 1
        if self.intentos_de_actualizar == 1:
            return LlamadaQueFalla(BrokenPipeError(32, "Broken pipe"))
        return super().update(part, body)


class YouTubeConConexionMuerta(YouTubeFalso):
    def __init__(self, estados):
        self.videos_falsos = VideosConConexionMuerta(estados)
        self.subidas = ListaDeSubidas([])
        self.cierres = 0

    def close(self):
        self.cierres += 1


class TestEjecutarApi(unittest.TestCase):
    def setUp(self):
        self.esperas = []
        parche = mock.patch.object(pa.time, "sleep", self.esperas.append)
        parche.start()
        self.addCleanup(parche.stop)

    def uploader(self, **cambios):
        return SimpleNamespace(**{**vars(uploader_para_programar(None)), **cambios})

    @unittest.skipUnless(shutil.which("openssl"), "falta openssl para el certificado de prueba")
    def test_conexion_keep_alive_muerta_se_reintenta_con_una_conexion_nueva(self):
        directorio = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directorio)
        servidor = ServidorKeepAliveQueMuere(directorio)
        self.addCleanup(servidor.cerrar)
        cliente = servidor.cliente_youtube()
        self.addCleanup(cliente.close)
        yt = {"cliente": cliente}
        listar = lambda c: c.videos().list().execute()
        # El socket del primer pedido, para saber cuándo le llegó el cierre del servidor.
        sockets = []
        enviar_real = http.client.HTTPConnection.send

        def enviar(conexion, datos):
            sockets.append(conexion.sock)
            return enviar_real(conexion, datos)

        with mock.patch.object(http.client.HTTPConnection, "send", enviar):
            self.assertEqual(pa.ejecutar_api(self.uploader(), yt, listar)["pedido"], 1)
            # Esperar a que el RST del servidor llegue al cliente, como tras 5 minutos de espera.
            vigilante = select.poll()
            vigilante.register(sockets[0], select.POLLERR)
            self.assertTrue(vigilante.poll(2000), "el servidor no cerró la conexión")
            respuesta = pa.ejecutar_api(self.uploader(), yt, listar)

        self.assertEqual(respuesta["pedido"], 2)
        # httplib2 no cierra el socket que falló con EPIPE: reintentar sobre él vuelve a fallar
        # (SSLError al leer) y recién el tercer intento abre otra conexión. Con las conexiones
        # descartadas, un solo reintento alcanza.
        self.assertEqual(len(self.esperas), 1)

    def test_errores_de_conexion_transitorios_se_reintentan(self):
        errores = [
            BrokenPipeError(32, "Broken pipe"),
            ConnectionResetError(104, "Connection reset by peer"),
            TimeoutError("timed out"),
            ssl.SSLError("EOF occurred in violation of protocol"),
            httplib2.ServerNotFoundError("Unable to find the server"),
            TransportError("no hay conexion"),
        ]
        for error in errores:
            with self.subTest(error=type(error).__name__):
                cliente = ClienteQueFalla([error], respuesta={"items": ["ok"]})
                respuesta = pa.ejecutar_api(
                    self.uploader(), {"cliente": cliente}, lambda c: c.videos().list().execute()
                )
                self.assertEqual(respuesta, {"items": ["ok"]})
                self.assertEqual((cliente.llamadas, cliente.cierres), (2, 1))

    def test_red_inalcanzable_se_reintenta_como_un_error_de_conexion(self):
        # Defecto: «Network is unreachable» llega como un OSError simple, no como ConnectionError:
        # ejecutar_api lo lanzaba al primer intento y el paso moría en un corte de red.
        for codigo, texto in (
            (errno.ENETUNREACH, "Network is unreachable"),
            (errno.EHOSTUNREACH, "No route to host"),
            (errno.ENETDOWN, "Network is down"),
        ):
            with self.subTest(errno=errno.errorcode[codigo]):
                self.esperas.clear()
                cliente = ClienteQueFalla([OSError(codigo, texto)], respuesta={"items": ["ok"]})
                respuesta = pa.ejecutar_api(
                    self.uploader(), {"cliente": cliente}, lambda c: c.videos().list().execute()
                )
                self.assertEqual(respuesta, {"items": ["ok"]})
                self.assertEqual((cliente.llamadas, cliente.cierres), (2, 1))
                self.assertEqual(self.esperas, [pa.ESPERA_CONEXION_S])

    def test_los_oserror_que_no_son_de_red_se_lanzan_sin_reintentar(self):
        # Defecto: tratar todo OSError como fallo de conexión reintentaría (y luego daría
        # sin_conexion a) un archivo ausente, un permiso denegado o un error de disco.
        errores = [
            FileNotFoundError(errno.ENOENT, "No such file or directory"),
            PermissionError(errno.EACCES, "Permission denied"),
            OSError(errno.EIO, "Input/output error"),
        ]
        for error in errores:
            with self.subTest(error=repr(error)):
                cliente = ClienteQueFalla([error], respuesta={"items": ["ok"]})
                with self.assertRaises(OSError) as contexto:
                    pa.ejecutar_api(self.uploader(), {"cliente": cliente}, lambda c: c.videos().list().execute())
                self.assertIs(contexto.exception, error)
                self.assertEqual((cliente.llamadas, cliente.cierres, self.esperas), (1, 0, []))

    def test_agotados_los_reintentos_vuelve_a_lanzar_el_error_original(self):
        cliente = ClienteQueFalla([BrokenPipeError(32, "Broken pipe")] * 10)
        with self.assertRaises(BrokenPipeError):
            pa.ejecutar_api(self.uploader(), {"cliente": cliente}, lambda c: c.videos().list().execute())
        self.assertEqual(cliente.llamadas, 1 + pa.REINTENTOS_CONEXION)
        self.assertEqual(len(self.esperas), pa.REINTENTOS_CONEXION)

    def test_error_de_cuota_sigue_rotando_la_credencial(self):
        cuota = HttpError(httplib2.Response({"status": 403}), b"{}")
        agotado = ClienteQueFalla([cuota])
        siguiente = ClienteQueFalla([], respuesta={"items": ["otra credencial"]})
        uploader = self.uploader(is_quota_error=lambda exc: True, authenticate_next=lambda prefix: siguiente)
        yt = {"cliente": agotado}
        respuesta = pa.ejecutar_api(uploader, yt, lambda c: c.videos().list().execute())
        self.assertEqual(respuesta, {"items": ["otra credencial"]})
        self.assertIs(yt["cliente"], siguiente)
        self.assertEqual(self.esperas, [])

    def test_token_revocado_sigue_rotando_la_credencial(self):
        revocado = ClienteQueFalla([RefreshError("invalid_grant")])
        siguiente = ClienteQueFalla([], respuesta={"items": ["otra credencial"]})
        uploader = self.uploader(is_invalid_grant_error=lambda exc: True, authenticate_next=lambda prefix: siguiente)
        yt = {"cliente": revocado}
        respuesta = pa.ejecutar_api(uploader, yt, lambda c: c.videos().list().execute())
        self.assertEqual(respuesta, {"items": ["otra credencial"]})
        self.assertIs(yt["cliente"], siguiente)

    def test_error_http_que_no_es_de_cuota_se_lanza_sin_reintentar(self):
        cliente = ClienteQueFalla([HttpError(httplib2.Response({"status": 500}), b"{}")])
        with self.assertRaises(HttpError):
            pa.ejecutar_api(self.uploader(), {"cliente": cliente}, lambda c: c.videos().list().execute())
        self.assertEqual((cliente.llamadas, cliente.cierres, self.esperas), (1, 0, []))


class VideosParaBorrar:
    """`videos()` de un canal: lo que `eliminar_video` consulta y borra."""

    def __init__(self, titulos, errores_al_borrar=()):
        self.titulos = titulos  # id -> título
        self.errores_al_borrar = list(errores_al_borrar)
        self.borrados = []

    def list(self, part, id):
        items = [{"id": id, "snippet": {"title": self.titulos[id]}}] if id in self.titulos else []
        return Llamada({"items": items})

    def delete(self, id):
        videos = self

        class Borrado:
            def execute(self):
                if videos.errores_al_borrar:
                    raise videos.errores_al_borrar.pop(0)
                videos.borrados.append(id)

        return Borrado()


class CanalParaBorrar:
    def __init__(self, titulos, errores_al_borrar=()):
        self.videos_falsos = VideosParaBorrar(titulos, errores_al_borrar)

    def videos(self):
        return self.videos_falsos


class TestEliminarVideo(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        parche = mock.patch.object(pa, "DIR_LOGS", self.tmp / "logs")
        parche.start()
        self.addCleanup(parche.stop)

    def test_borra_el_video_pedido_y_devuelve_su_titulo(self):
        # Defecto: borrar otro id, o no borrar y responder ok.
        canal = CanalParaBorrar({"V1": "Banda - Disco", "V2": "Otra - Cosa"})
        resultado = pa.eliminar_video("V1", uploader=uploader_para_programar(canal))
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((resultado["video_id"], resultado["titulo"]), ("V1", "Banda - Disco"))
        self.assertEqual(canal.videos_falsos.borrados, ["V1"])

    def test_un_video_que_no_existe_no_se_borra_a_ciegas(self):
        # Defecto: dar por borrado, o llamar a delete, con un id que el canal no tiene.
        canal = CanalParaBorrar({"V2": "Otra - Cosa"})
        resultado = pa.eliminar_video("V1", uploader=uploader_para_programar(canal))
        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "no_existe"))
        self.assertEqual(canal.videos_falsos.borrados, [])

    def test_un_video_retirado_se_borra_aunque_la_api_no_lo_liste(self):
        # Defecto: la API no lista un video retirado por copia ni a su dueño; con la comprobación
        # de siempre, "Eliminar" respondería "ya estaba borrado" sin borrar nada.
        canal = CanalParaBorrar({})
        resultado = pa.eliminar_video("V1", retirado=True, uploader=uploader_para_programar(canal))
        self.assertEqual((resultado["ok"], resultado["video_id"]), (True, "V1"), resultado)
        self.assertEqual(canal.videos_falsos.borrados, ["V1"])

    def test_con_la_cuota_agotada_borra_con_la_credencial_siguiente(self):
        # Defecto: llamar a la API sin pasar por ejecutar_api y quedar sin borrar por cuota.
        cuota = HttpError(httplib2.Response({"status": 403}), b"{}")
        agotada = CanalParaBorrar({"V1": "Banda - Disco"}, errores_al_borrar=[cuota])
        siguiente = CanalParaBorrar({"V1": "Banda - Disco"})
        uploader = uploader_para_programar(agotada)
        uploader.is_quota_error = lambda exc: True
        uploader.authenticate_next = lambda prefix: siguiente
        resultado = pa.eliminar_video("V1", uploader=uploader)
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual((agotada.videos_falsos.borrados, siguiente.videos_falsos.borrados), ([], ["V1"]))

    def test_un_404_al_borrar_se_distingue_de_otro_error_de_la_api(self):
        # Defecto: todo HttpError salía como `error_api` y el servicio decía «Sigue en YouTube»
        # aunque un 404 puede significar que el video ya no existía (sobre todo con --retirado,
        # que no lo consulta antes).
        no_encontrado = HttpError(httplib2.Response({"status": 404}), b"{}")
        canal = CanalParaBorrar({}, errores_al_borrar=[no_encontrado])
        resultado = pa.eliminar_video("V1", retirado=True, uploader=uploader_para_programar(canal))
        self.assertEqual((resultado["ok"], resultado["motivo"], resultado["video_id"]), (False, "no_encontrado", "V1"))
        self.assertTrue(Path(resultado["log"]).is_file())

    def test_un_error_de_la_api_se_responde_como_json_sin_lanzar(self):
        # Defecto: dejar escapar la excepción; el servicio solo ve «sin_respuesta» y no sabe si se borró.
        prohibido = HttpError(httplib2.Response({"status": 403}), b"{}")
        canal = CanalParaBorrar({"V1": "Banda - Disco"}, errores_al_borrar=[prohibido])
        resultado = pa.eliminar_video("V1", uploader=uploader_para_programar(canal))
        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "error_api"))
        self.assertEqual(canal.videos_falsos.borrados, [])

    def test_el_subcomando_corre_eliminar_video_y_no_otro_paso(self):
        # Defecto: main manda cualquier subcomando desconocido a `estado`; sin su rama,
        # el servicio recibiría el estado de los pendientes en vez de borrar el video.
        for extra, retirado in (([], False), (["--retirado"], True)):
            with self.subTest(extra=extra):
                salida = io.StringIO()
                with (
                    mock.patch.object(pa, "eliminar_video", return_value={"ok": True, "video_id": "V1"}) as borrar,
                    mock.patch.object(pa, "estado", side_effect=AssertionError("corrió estado")),
                    contextlib.redirect_stdout(salida),
                ):
                    codigo = pa.main(["eliminar_video", "--video-id", "V1", *extra])
                borrar.assert_called_once_with("V1", retirado=retirado)
                self.assertEqual(codigo, 0)
                self.assertEqual(json.loads(salida.getvalue()), {"ok": True, "video_id": "V1"})


class TestImpugnarSubcomando(unittest.TestCase):
    """`impugnar` es una declaración legal a nombre del usuario: el CLI y el candado importan."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.eventos = []
        parches = [
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "pendientes.json"),
            mock.patch.object(pa, "PROGRAMADOS_JSONL", self.tmp / "programados.jsonl"),
            mock.patch.object(pa, "DIR_CAPTURAS", self.tmp / "capturas"),
            mock.patch.object(pa, "DIR_LOGS", self.tmp / "logs"),
        ]
        for parche in parches:
            parche.start()
            self.addCleanup(parche.stop)

    def test_el_subcomando_corre_impugnar_con_su_opcion_y_no_otro_paso(self):
        # Defecto: main manda cualquier subcomando sin rama a `estado` (el servicio recibiría
        # los pendientes en vez de impugnar), o pierde --sin-enviar y la prueba en seco envía
        # una impugnación real.
        for argumentos, sin_enviar in ((["--video-id", "V1"], False), (["--video-id", "V1", "--sin-enviar"], True)):
            with self.subTest(argumentos=argumentos):
                salida = io.StringIO()
                with (
                    mock.patch.object(pa, "impugnar", return_value={"ok": True, "video_id": "V1"}) as impugnar,
                    mock.patch.object(pa, "estado", side_effect=AssertionError("corrió estado")),
                    contextlib.redirect_stdout(salida),
                ):
                    codigo = pa.main(["impugnar", *argumentos])
                impugnar.assert_called_once_with("V1", sin_enviar=sin_enviar)
                self.assertEqual(codigo, 0)
                self.assertEqual(json.loads(salida.getvalue()), {"ok": True, "video_id": "V1"})

    def test_trabaja_en_studio_con_el_candado_de_programar_tomado(self):
        # Defecto: abrir Brave sobre la copia del perfil mientras `programar` la usa; dos
        # navegadores a la vez sobre el mismo perfil se pisan.
        @contextlib.contextmanager
        def candado(nombre):
            self.eventos.append(f"candado {nombre}")
            yield
            self.eventos.append(f"suelta {nombre}")

        @contextlib.contextmanager
        def abrir_studio():
            self.eventos.append("abre studio")
            yield SimpleNamespace(screenshot=lambda path: None)
            self.eventos.append("cierra studio")

        def impugnar_reclamos(pagina, video_id, sin_enviar, modulo):
            self.eventos.append("impugna")
            return {"reclamos": 1, "impugnados": 1, "fallos": []}

        with (
            mock.patch.object(pa, "bloqueo", candado),
            mock.patch.object(pa, "impugnar_reclamos", impugnar_reclamos),
        ):
            resultado = pa.impugnar("V1", abrir_studio=abrir_studio, modulo=object())
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(
            self.eventos,
            ["candado programar", "abre studio", "impugna", "cierra studio", "suelta programar"],
        )

    def test_sin_navegador_devuelve_el_motivo_en_vez_de_lanzar(self):
        # Defecto: un traceback sin JSON; el servicio vería «sin_respuesta» y no sabría que
        # faltaba la sesión de Studio. Sin título registrado, el título es el id.
        @contextlib.contextmanager
        def abrir_studio():
            raise pa.NavegadorNoDisponible("sin_perfil_de_navegador")
            yield

        resultado = pa.impugnar("V1", abrir_studio=abrir_studio, modulo=object())
        self.assertEqual(
            (resultado["ok"], resultado["motivo"], resultado["video_id"], resultado["titulo"]),
            (False, "sin_perfil_de_navegador", "V1", "V1"),
        )


class TestProgramarSinConexion(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.parches = [
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "pendientes.json"),
            mock.patch.object(pa, "PROGRAMADOS_JSONL", self.tmp / "programados.jsonl"),
            mock.patch.object(pa, "DIR_LOGS", self.tmp / "logs"),
            mock.patch.object(pa.time, "sleep"),
        ]
        for parche in self.parches:
            parche.start()

    def tearDown(self):
        for parche in self.parches:
            parche.stop()
        shutil.rmtree(self.tmp)

    def test_se_agotan_los_reintentos_y_programar_responde_sin_conexion(self):
        cliente = ClienteQueFalla([BrokenPipeError(32, "Broken pipe")] * 10)
        resultado = pa.programar(
            "V1", reclamo=False, activar=monetizacion_activada, uploader=uploader_para_programar(cliente)
        )
        self.assertFalse(resultado["ok"])
        self.assertEqual(resultado["motivo"], "sin_conexion")
        self.assertEqual(resultado["video_id"], "V1")
        self.assertIn("Broken pipe", resultado["detalle"])
        self.assertEqual(cliente.llamadas, 1 + pa.REINTENTOS_CONEXION)

    def test_red_inalcanzable_agota_los_reintentos_y_programar_responde_sin_conexion(self):
        # Caso real (2026-11-10, 11:44): un corte de red lanzó `OSError: [Errno 101] Network is
        # unreachable` desde consultar_video; el paso salió con un traceback, sin su línea JSON.
        cliente = ClienteQueFalla([OSError(errno.ENETUNREACH, "Network is unreachable")] * 10)
        resultado = pa.programar(
            "V1", reclamo=False, activar=monetizacion_activada, uploader=uploader_para_programar(cliente)
        )
        self.assertFalse(resultado["ok"])
        self.assertEqual(resultado["motivo"], "sin_conexion")
        self.assertEqual(resultado["video_id"], "V1")
        self.assertIn("Network is unreachable", resultado["detalle"])
        self.assertEqual((cliente.llamadas, cliente.cierres), (1 + pa.REINTENTOS_CONEXION, pa.REINTENTOS_CONEXION))

    def test_los_demas_pasos_con_la_api_tambien_responden_sin_conexion_ante_red_inalcanzable(self):
        # Defecto: un paso que atrapa los errores de conexión por su cuenta y se queda sin la red
        # inalcanzable: esa fuga vuelve a ser un traceback sin JSON en ese paso.
        pasos = {
            "eliminar_video": lambda youtube: pa.eliminar_video("V1", uploader=uploader_para_programar(youtube)),
            "mapear_canal": lambda youtube: pa.mapear_canal(uploader=uploader_para_programar(youtube)),
            "sembrar_publicados": lambda youtube: pa.sembrar_publicados(uploader=uploader_para_programar(youtube)),
        }
        for nombre, paso in pasos.items():
            with self.subTest(paso=nombre):
                cliente = ClienteQueFalla([OSError(errno.EHOSTUNREACH, "No route to host")] * 10)
                resultado = paso(cliente)
                self.assertFalse(resultado["ok"])
                self.assertEqual(resultado["motivo"], "sin_conexion")
                self.assertIn("No route to host", resultado["detalle"])
                self.assertEqual(cliente.llamadas, 1 + pa.REINTENTOS_CONEXION)

    def test_un_oserror_que_no_es_de_red_no_se_convierte_en_sin_conexion(self):
        # Defecto: atrapar OSError entero en el paso esconde un archivo ausente o un permiso
        # denegado detrás de «sin conexión», y el servicio reintentaría por una causa que no es la red.
        cliente = ClienteQueFalla([FileNotFoundError(errno.ENOENT, "No such file or directory")] * 10)
        with self.assertRaises(FileNotFoundError):
            pa.programar(
                "V1", reclamo=False, activar=monetizacion_activada, uploader=uploader_para_programar(cliente)
            )
        self.assertEqual((cliente.llamadas, cliente.cierres), (1, 0))

    def test_conexion_muerta_tras_la_espera_no_aborta_la_programacion(self):
        # Caso real: la consulta tras la espera de 5 min usa una conexión keep-alive ya cerrada.
        youtube = YouTubeConConexionMuerta(["processing", "succeeded"])
        resultado = pa.programar(
            "V1",
            esperar=True,
            reclamo=False,
            activar=monetizacion_activada,
            uploader=uploader_para_programar(youtube),
        )
        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(youtube.cierres, 2)
        self.assertEqual(len(youtube.videos_falsos.actualizaciones), 1)



# ---------------------------------------------------------------------------
# metal-tracker: el tercer turno y la descarga
# ---------------------------------------------------------------------------

FICHA_METAL_TRACKER = (
    Path(__file__).parent / "fixtures" / "metal_tracker" / "lanzamiento_370492.html"
).read_text(encoding="utf-8")
NOMBRE_METAL_TRACKER = "Eleine - The Water Taste Of Blood (2026)"


def candidato_metal_tracker(**cambios):
    """Lo que devuelve `siguiente_candidato`: un lanzamiento reciente que ya pasó todos los filtros."""
    datos = {
        "id": 370492, "banda": "Eleine", "album": "The Water Taste Of Blood", "anio": 2026,
        "estilo": "Sympho Metal", "estilos_extra": [], "pais": "Sweden", "formato": "320 mp3",
        "tamano": "136.31 MB", "descargas": 159, "agregado": "2026-12-03T17:33:57+03:00",
        "url": "https://en.metal-tracker.com/torrents/370492.html",
        "portada_url": "https://en.metal-tracker.com/torrents/images/3704920.jpg",
    }
    return {**datos, **cambios}


class TestTercerTurnoMetalTracker(unittest.TestCase):
    """La rotación de `buscar` es popular, nuevo y metal-tracker (decisión del usuario, 2026-12-04:
    «Un turno más»): el tercer turno ofrece un estreno de metal-tracker en vez de un álbum de la cola.
    """

    popularidad = TestColaAlternada.popularidad
    poner_turno = TestColaAlternada.poner_turno
    turno_guardado = TestColaAlternada.turno_guardado
    filas_de_turnos = TestColaAlternada.filas_de_turnos
    cola_con_una_banda_popular = TestColaAlternada.cola_con_una_banda_popular

    def setUp(self):
        TestPreguntarAntesDeRenderizar.setUp(self)
        self.turno_json = pa.DIR_AGENTE / "turno_cola.json"
        self.turnos_tsv = pa.DIR_AGENTE / "turnos_cola.tsv"
        self.ofrecidos = self.tmp / "metal_tracker_ofrecidos.json"
        self.captura = self.tmp / "busqueda.png"
        for parche in (
            # Nunca el registro de ofrecidos real ni los candados del servicio real.
            mock.patch.object(config, "METAL_TRACKER_OFRECIDOS", self.ofrecidos),
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "bloqueos" / "pendientes.json"),
        ):
            parche.start()
            self.addCleanup(parche.stop)
        # Ni la red, ni el navegador: lo que `buscar` pide afuera es siempre un falso.
        self.candidato = self.parchar(fuente_mt, "siguiente_candidato", return_value=candidato_metal_tracker())
        self.portada = self.parchar(fuente_mt, "bajar_portada", side_effect=TestTercerTurnoMetalTracker.bajar_portada_falsa)
        self.busqueda = self.parchar(pa, "capturar_busqueda", return_value=(self.captura, "titulo de la busqueda", []))

    def parchar(self, objeto, nombre, **kwargs):
        parche = mock.patch.object(objeto, nombre, **kwargs)
        falso = parche.start()
        self.addCleanup(parche.stop)
        return falso

    @staticmethod
    def bajar_portada_falsa(url, destino, pedir=None):
        destino = Path(destino)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(b"portada")
        return destino

    def estados_ofrecidos(self):
        try:
            datos = json.loads(self.ofrecidos.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        return {clave: valor["estado"] for clave, valor in datos.items()}

    def buscar(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return pa.buscar(**kwargs)

    # --- la rotación -------------------------------------------------------------------------------

    def test_la_rotacion_es_popular_nuevo_metal_tracker_popular(self):
        # Defecto: un turno que solo voltea entre dos valores nunca llega a metal-tracker, o salta el
        # turno nuevo, o deja el turno de metal-tracker pegado y lo repite sin pasar a popular.
        self.cola_con_una_banda_popular()
        excluidos, ofrecidos, guardados = [], [], []

        for _ in range(5):
            resultado = self.buscar(excluir=excluidos)
            ofrecidos.append((resultado["turno"], resultado["album"]))
            guardados.append(self.turno_guardado())
            excluidos.append(resultado["album"])

        self.assertEqual(
            ofrecidos,
            [
                ("popular", "Banda G - Grande (2010) [EP]"),
                ("nuevo", "Banda N - Nueva (2025)"),
                ("metal_tracker", NOMBRE_METAL_TRACKER),
                ("popular", "Banda P - Chica (2018)"),
                ("nuevo", "Banda M - Media (2012)"),
            ],
        )
        self.assertEqual(guardados, ["nuevo", "metal_tracker", "popular", "nuevo", "metal_tracker"])
        self.assertEqual(self.candidato.call_count, 1)

    def test_un_archivo_de_turno_de_antes_del_tercer_turno_sigue_valiendo(self):
        # Defecto: el servicio queda con un `turno_cola.json` escrito por el código anterior (solo
        # "popular" o "nuevo", como objeto o como texto suelto); si el código nuevo no lo entiende
        # arranca otra vez en popular y repite el turno que ya tocó.
        self.cola_con_una_banda_popular()
        casos = (
            (b'{"turno": "popular"}', "popular", "nuevo"),
            (b'{"turno": "nuevo"}', "nuevo", "metal_tracker"),
            (b'"nuevo"', "nuevo", "metal_tracker"),
        )
        for contenido, toca, sigue in casos:
            with self.subTest(contenido=contenido):
                self.turno_json.parent.mkdir(parents=True, exist_ok=True)
                self.turno_json.write_bytes(contenido)

                resultado = self.buscar()

                self.assertEqual(resultado["turno"], toca)
                self.assertEqual(self.turno_guardado(), sigue)
        self.candidato.assert_not_called()

    def test_el_turno_de_metal_tracker_se_lee_del_archivo(self):
        # Defecto: la lista de turnos válidos de `leer_turno_cola` no conoce el tercero y lo trata
        # como un archivo ilegible: vuelve a popular y metal-tracker nunca se ofrece.
        self.poner_turno("metal_tracker")

        self.assertEqual(pa.leer_turno_cola(), "metal_tracker")

    # --- la oferta ---------------------------------------------------------------------------------

    def test_la_oferta_de_metal_tracker_lleva_todo_lo_que_el_servicio_necesita(self):
        # Defecto: una clave que falta o con otro nombre rompe la pregunta de Telegram (foto, datos,
        # búsqueda, botones); una portada fuera de DIR_CAPTURAS no se limpia nunca; un id sin
        # anotar vuelve a salir en la próxima oferta.
        self.poner_turno("metal_tracker")

        resultado = self.buscar()

        portada = pa.DIR_CAPTURAS / "metal_tracker_370492.jpg"
        self.assertEqual(
            resultado,
            {
                "ok": True,
                "fuente": "metal_tracker",
                "id_metal_tracker": 370492,
                "album": NOMBRE_METAL_TRACKER,
                "carpeta": None,
                "portada": str(portada),
                "captura_busqueda": str(self.captura),
                "busqueda": "titulo de la busqueda",
                "turno": "metal_tracker",
                "descargas_metal_tracker": 159,
                "ya_publicados": [],
                "lista_negra_bandas": [],
                "ya_en_youtube": [],
                "lanzamiento": {
                    "banda": "Eleine", "album": "The Water Taste Of Blood", "anio": 2026,
                    "estilo": "Sympho Metal", "pais": "Sweden", "formato": "320 mp3",
                    "tamano": "136.31 MB", "descargas": 159,
                    "url": "https://en.metal-tracker.com/torrents/370492.html",
                },
            },
        )
        self.assertEqual(portada.read_bytes(), b"portada")
        self.assertEqual(
            self.portada.call_args.args, ("https://en.metal-tracker.com/torrents/images/3704920.jpg", portada)
        )
        self.assertEqual(self.estados_ofrecidos(), {"370492": "ofrecido"})

    def test_la_busqueda_en_youtube_usa_el_nombre_banda_album_anio_de_una_carpeta_que_no_existe(self):
        # Defecto: buscar con el título crudo del sitio, o exigir una carpeta que todavía no existe,
        # da una búsqueda distinta a la de la cola y no sirve para ver si el álbum ya está publicado.
        self.poner_turno("metal_tracker")
        uploader = SimpleNamespace()

        with contextlib.redirect_stdout(io.StringIO()):
            pa.buscar(uploader=uploader)

        (llamada,) = self.busqueda.call_args_list
        carpeta = llamada.args[0]
        self.assertIsInstance(carpeta, Path)
        self.assertEqual(carpeta.name, NOMBRE_METAL_TRACKER)
        self.assertFalse(carpeta.exists())
        self.assertIs(llamada.args[1] if len(llamada.args) > 1 else llamada.kwargs.get("uploader"), uploader)

    def test_la_busqueda_se_nombra_sin_la_etiqueta_de_pais_ni_el_lossless(self):
        # Defecto: la búsqueda y la carpeta que se bajará no coinciden con el nombre con que la
        # cola, el registro de publicados y la lista negra conocen el álbum.
        self.poner_turno("metal_tracker")
        self.candidato.return_value = candidato_metal_tracker(banda="Suppuration(UKR)", album="Pyrozän (Lossless)")

        resultado = self.buscar()

        self.assertEqual(self.busqueda.call_args.args[0].name, "Suppuration - Pyrozän (2026)")
        self.assertEqual(resultado["album"], "Suppuration - Pyrozän (2026)")

    def test_ofrecer_metal_tracker_deja_el_turno_en_popular_y_lo_anota_en_el_registro_de_turnos(self):
        # Defecto: sin voltear el turno, metal-tracker se ofrece una y otra vez; sin anotar la fila,
        # no se puede comparar después cuánto rinde cada lado.
        self.poner_turno("metal_tracker")

        self.buscar()

        self.assertEqual(self.turno_guardado(), "popular")
        (fila,) = self.filas_de_turnos()
        self.assertEqual(fila[1:], ["metal_tracker", "159", NOMBRE_METAL_TRACKER])

    def test_el_turno_de_metal_tracker_ofrece_aunque_la_cola_este_vacia(self):
        # Defecto: depender de que haya un álbum en la cola deja sin pregunta a un servicio cuya
        # cola se acabó, justo cuando metal-tracker tiene algo.
        self.poner_turno("metal_tracker")

        resultado = self.buscar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["fuente"], "metal_tracker")

    def resultados_de_youtube(self, resultados):
        """La búsqueda falsa devuelve `resultados` solo para el estreno; para los de la cola, nada."""
        def capturar(carpeta, uploader=None):
            return self.captura, "titulo de la busqueda", resultados if Path(carpeta).name == NOMBRE_METAL_TRACKER else []

        self.busqueda.side_effect = capturar

    def test_un_estreno_que_ya_esta_en_youtube_se_marca_y_el_turno_cae_a_la_cola(self):
        # Defecto: ofrecer por Telegram un estreno que ya está completo en YouTube, o dejarlo sin
        # marcar (se volvería a ofrecer) o con su portada en capturas/ para siempre.
        self.poner_turno("metal_tracker")
        (self.album / "Banda X - Disco X (2020)").mkdir()
        video = {"titulo": "Eleine - The Water Taste Of Blood (FULL ALBUM)", "duracion": "47:10", "canal": "Canal"}
        self.resultados_de_youtube([{"titulo": "Eleine - Otra cosa (Official Video)", "duracion": "4:00", "canal": "x"}, video])

        resultado = self.buscar()

        self.assertEqual(resultado["album"], "Banda X - Disco X (2020)")
        self.assertNotIn("fuente", resultado)
        self.assertEqual(resultado["ya_en_youtube"], [{
            "album": NOMBRE_METAL_TRACKER, "video": video["titulo"], "duracion": "47:10", "id_metal_tracker": 370492,
        }])
        # El estado propio, no el "saltado" del usuario: así se distingue un descarte automático de un ⏭️ Saltar.
        self.assertEqual(pa.ESTADO_YA_EN_YOUTUBE, "ya_en_youtube")
        self.assertEqual(self.estados_ofrecidos().get("370492"), pa.ESTADO_YA_EN_YOUTUBE)
        self.assertFalse((pa.DIR_CAPTURAS / "metal_tracker_370492.jpg").exists())
        self.assertEqual(self.candidato.call_count, 1)
        # El turno cae a la cola como cuando metal-tracker no tiene nada: una fila "nuevo" y a popular.
        self.assertEqual(self.turno_guardado(), "popular")
        (fila,) = self.filas_de_turnos()
        self.assertEqual(fila[1:], ["nuevo", "0", "Banda X - Disco X (2020)"])

    def test_un_estreno_que_ya_esta_en_youtube_se_anota_en_el_registro_antes_de_la_siguiente_visita(self):
        # Defecto: el estreno marcado "ya_en_youtube" (sin carpeta que rescatar) solo aparecía en el resultado
        # final de `buscar`; si el proceso moría a mitad, nadie se enteraba de que se había descartado.
        self.poner_turno("metal_tracker")
        (self.album / "Banda X - Disco X (2020)").mkdir()
        video = {"titulo": NOMBRE_METAL_TRACKER.replace("(2026)", "(FULL ALBUM)"), "duracion": "47:10", "canal": "Canal"}
        filas_al_visitar_la_cola = []

        def capturar(carpeta, uploader=None):
            if Path(carpeta).name == NOMBRE_METAL_TRACKER:
                return self.captura, "titulo de la busqueda", [video]
            filas_al_visitar_la_cola.append(pa.leer_ya_en_youtube())
            return self.captura, "titulo de la busqueda", []

        self.busqueda.side_effect = capturar

        self.buscar()

        (fila,) = filas_al_visitar_la_cola[0]
        self.assertEqual(
            (fila["album"], fila["video"], fila["duracion"], fila["destino"]),
            (NOMBRE_METAL_TRACKER, video["titulo"], "47:10", "metal_tracker:370492"),
        )
        self.assertEqual(len(pa.leer_ya_en_youtube()), 1)

    def test_un_estreno_con_solo_una_cancion_en_youtube_se_ofrece(self):
        # Defecto: descartar un estreno sin carpeta por una duración o por un título sin marca (no hay
        # con qué comparar); el usuario perdería un álbum que YouTube no tiene.
        self.poner_turno("metal_tracker")
        self.resultados_de_youtube([
            {"titulo": "Eleine - The Water Taste Of Blood (Official Audio)", "duracion": "54:03", "canal": "Canal"},
        ])

        resultado = self.buscar()

        self.assertEqual(resultado["fuente"], "metal_tracker")
        self.assertEqual(resultado["ya_en_youtube"], [])
        self.assertEqual(self.estados_ofrecidos(), {"370492": "ofrecido"})

    def test_una_oferta_sin_portada_sigue_adelante_con_portada_none(self):
        # Defecto: una portada que no baja (o una ficha sin portada) frena la oferta entera, y
        # el estreno nunca se pregunta.
        casos = {
            "la ficha no trae portada": ({"portada_url": None}, 0),
            "la descarga de la portada falla": ({}, 1),
        }
        for descripcion, (cambios, intentos) in casos.items():
            with self.subTest(descripcion):
                self.poner_turno("metal_tracker")
                self.candidato.return_value = candidato_metal_tracker(**cambios)
                self.portada.side_effect = lambda url, destino, pedir=None: None
                self.portada.reset_mock()

                resultado = self.buscar()

                self.assertTrue(resultado["ok"], resultado)
                self.assertIsNone(resultado["portada"])
                self.assertEqual(resultado["fuente"], "metal_tracker")
                self.assertEqual(self.portada.call_count, intentos)
                self.assertEqual(self.estados_ofrecidos(), {"370492": "ofrecido"})

    def test_si_la_busqueda_revienta_no_se_anota_ni_se_gasta_el_turno(self):
        # Defecto: anotar el id antes de la búsqueda pierde el estreno para siempre si el
        # navegador se cae, sin que nadie lo haya visto.
        self.poner_turno("metal_tracker")
        self.busqueda.side_effect = RuntimeError("el navegador murió")

        with self.assertRaises(RuntimeError):
            self.buscar()

        self.assertEqual(self.estados_ofrecidos(), {})
        self.assertEqual(self.turno_guardado(), "metal_tracker")
        self.assertEqual(self.filas_de_turnos(), [])

    def test_un_nombre_con_barra_no_corta_la_busqueda_en_dos(self):
        # Defecto: `Path("AC/DC - Album (2026)").name` es "DC - Album (2026)": la búsqueda en YouTube
        # saldría sin la mitad de la banda, y la carpeta que se baja (sin la barra) no se llamaría
        # como lo que se aprobó.
        self.poner_turno("metal_tracker")
        self.candidato.return_value = candidato_metal_tracker(banda="AC/DC", album="Back/In Black")

        resultado = self.buscar()

        nombre = self.busqueda.call_args.args[0].name
        self.assertEqual(nombre, "ACDC - BackIn Black (2026)")
        self.assertEqual(resultado["album"], nombre)
        self.assertEqual(
            nombre, fuente_torrent.nombre_carpeta({"album": nombre}), "la carpeta que se baja tiene otro nombre"
        )

    def test_si_el_registro_de_ofrecidos_no_se_puede_escribir_la_oferta_sale_igual(self):
        # Defecto: un disco lleno o un permiso en el registro de ofrecidos deja a la cola sin
        # pregunta en cada vuelta, con el turno de metal-tracker pegado.
        self.poner_turno("metal_tracker")
        self.ofrecidos.mkdir()  # un directorio donde iba el archivo: no se puede escribir

        with contextlib.redirect_stdout(io.StringIO()) as salida:
            resultado = pa.buscar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["fuente"], "metal_tracker")
        self.assertEqual(self.turno_guardado(), "popular")
        self.assertIn("como ofrecido", salida.getvalue())

    def test_la_consulta_a_metal_tracker_no_retiene_el_candado_de_los_origenes(self):
        # Defecto: preguntar a metal-tracker (minutos, por la espera entre peticiones) con el
        # candado de `origenes` frena `renderizar`, `restaurar` y el resto de la cola; sin el candado
        # de metal-tracker, dos `buscar` a la vez leen el mismo turno.
        self.poner_turno("metal_tracker")
        tomados, durante = [], []
        real = pa.bloqueo

        @contextlib.contextmanager
        def espia(nombre):
            with real(nombre):
                tomados.append(nombre)
                yield
                tomados.remove(nombre)

        def candidato(*args, **kwargs):
            durante.append(list(tomados))
            return candidato_metal_tracker()

        self.candidato.side_effect = candidato
        with mock.patch.object(pa, "bloqueo", espia):
            self.buscar()

        self.assertEqual(durante, [["metal_tracker"]])

    # --- sin nada que ofrecer: la cola ----------------------------------------------------------------

    def test_sin_candidato_o_con_el_sitio_caido_se_ofrece_un_album_de_la_cola_y_el_turno_pasa_a_popular(self):
        # Defecto: devolver "sin_albumes" (o fallar) cuando metal-tracker no tiene nada deja al
        # usuario sin pregunta; no avanzar el turno repite el intento fallido en cada vuelta.
        casos = {
            "sin candidato": dict(return_value=None),
            "el sitio corta": dict(side_effect=senal_mt.ErrorSitio("HTTP 503 saturado")),
            "sin red": dict(side_effect=ConnectionError("sin red")),
            "red inalcanzable": dict(side_effect=OSError(errno.ENETUNREACH, "Network is unreachable")),
        }
        self.cola_con_una_banda_popular()
        for descripcion, configuracion in casos.items():
            with self.subTest(descripcion):
                self.poner_turno("metal_tracker")
                self.candidato.reset_mock(return_value=True, side_effect=True)
                self.candidato.configure_mock(**configuracion)
                filas_antes = len(self.filas_de_turnos())

                with contextlib.redirect_stdout(io.StringIO()) as salida:
                    resultado = pa.buscar()

                self.assertTrue(resultado["ok"], resultado)
                self.assertEqual(resultado["turno"], "nuevo")
                self.assertEqual(resultado["album"], "Banda N - Nueva (2025)")
                self.assertNotIn("fuente", resultado)
                self.assertEqual(self.turno_guardado(), "popular")
                filas = self.filas_de_turnos()
                self.assertEqual(filas[-1][1:], ["nuevo", "0", "Banda N - Nueva (2025)"])
                self.assertEqual(len(filas), filas_antes + 1)
                self.assertIn("metal-tracker", salida.getvalue())
                self.assertEqual(self.estados_ofrecidos(), {})
                self.portada.assert_not_called()

    def test_el_motivo_del_fallo_de_metal_tracker_se_dice_en_espanol(self):
        # Defecto: tragarse el error deja al usuario sin saber por qué hoy no hubo estreno.
        self.cola_con_una_banda_popular()
        self.poner_turno("metal_tracker")
        self.candidato.side_effect = senal_mt.ErrorSitio("HTTP 503 saturado")

        with contextlib.redirect_stdout(io.StringIO()) as salida:
            pa.buscar()

        self.assertIn("HTTP 503 saturado", salida.getvalue())

    def test_sin_candidato_y_sin_cola_responde_sin_albumes_y_no_gasta_el_turno(self):
        # Defecto: gastar el turno de metal-tracker cuando no se ofreció nada lo salta sin que
        # nadie lo haya visto.
        self.poner_turno("metal_tracker")
        self.candidato.return_value = None

        resultado = self.buscar()

        self.assertEqual(resultado["motivo"], "sin_albumes")
        self.assertEqual(self.turno_guardado(), "metal_tracker")
        self.assertEqual(self.filas_de_turnos(), [])

    def test_un_error_que_no_es_de_red_no_se_traga(self):
        # Defecto: atrapar todo OSError esconde un permiso o un disco lleno como si fuera la red.
        self.poner_turno("metal_tracker")
        self.candidato.side_effect = PermissionError(errno.EACCES, "denegado")

        with self.assertRaises(PermissionError):
            self.buscar()

        self.assertEqual(self.turno_guardado(), "metal_tracker")

    # --- lo que no cambia ---------------------------------------------------------------------------

    def test_el_modo_aleatorio_nunca_usa_metal_tracker_ni_gasta_su_turno(self):
        # Defecto: el /aleatorio del servicio bajaría estrenos de metal-tracker y se comería el turno.
        (self.album / "Banda A - Uno (2024)").mkdir()
        self.poner_turno("metal_tracker")
        self.candidato.side_effect = AssertionError("pidió metal-tracker")

        resultado = self.buscar(aleatorio=True)

        self.assertEqual(resultado["album"], "Banda A - Uno (2024)")
        self.assertNotIn("fuente", resultado)
        self.assertNotIn("turno", resultado)
        self.assertEqual(self.turno_guardado(), "metal_tracker")
        self.assertEqual(self.estados_ofrecidos(), {})
        self.assertEqual(self.filas_de_turnos(), [])

    def test_los_turnos_de_la_cola_no_piden_nada_a_metal_tracker(self):
        # Defecto: consultar metal-tracker en cada `buscar` (no solo en su turno) gasta peticiones
        # del sitio y minutos de espera por una oferta que no se usa.
        self.cola_con_una_banda_popular()
        self.candidato.side_effect = AssertionError("pidió metal-tracker")

        for turno in ("popular", "nuevo"):
            self.poner_turno(turno)
            self.assertEqual(self.buscar()["turno"], turno)


class TestDescargarMetalTracker(unittest.TestCase):
    """`descargar_metal_tracker` baja el álbum aprobado y lo deja donde `renderizar` lo encuentra;
    `saltar_metal_tracker` anota que no se quiso."""

    estados_ofrecidos = TestTercerTurnoMetalTracker.estados_ofrecidos
    parchar = TestTercerTurnoMetalTracker.parchar
    renderizar = TestOrigenes.renderizar

    def setUp(self):
        TestTercerTurnoMetalTracker.setUp(self)
        self.mt_dir = self.tmp / "metal-tracker"
        self.eventos = []
        self.uploader = SimpleNamespace(cargar_env=lambda: self.eventos.append("cargar_env"))
        self.cliente = ClienteDeFichas(FICHA_METAL_TRACKER)
        self.descarga = self.parchar(fuente_torrent, "descargar", side_effect=self.descarga_falsa)
        fuente_mt.anotar(370492, "ofrecido")  # lo que dejó `buscar` al ofrecerlo

    def descarga_falsa(self, lanzamiento, **kwargs):
        self.eventos.append("descargar")
        print("[metal-tracker 370492] progreso de la descarga")
        carpeta = self.mt_dir / fuente_torrent.nombre_carpeta(lanzamiento)
        carpeta.mkdir(parents=True)
        (carpeta / "01 pista.mp3").write_bytes(b"audio")
        return {"ok": True, "carpeta": str(carpeta), "id": lanzamiento["id"]}

    def descargar(self, id_lanzamiento=370492):
        with contextlib.redirect_stdout(io.StringIO()) as salida:
            resultado = pa.descargar_metal_tracker(id_lanzamiento, uploader=self.uploader, cliente=self.cliente)
        self.salida = salida.getvalue()
        return resultado

    def test_una_descarga_terminada_queda_en_una_raiz_que_renderizar_acepta(self):
        # Defecto: dejar el álbum en metal-tracker/ (que no es un origen de render) hace que
        # `renderizar --carpeta` conteste album_no_encontrado y el álbum aprobado nunca se publique.
        resultado = self.descargar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(resultado["id"], 370492)
        self.assertEqual(resultado["album"], NOMBRE_METAL_TRACKER)
        self.assertEqual(resultado["carpeta"], str(self.cola / NOMBRE_METAL_TRACKER))
        self.assertTrue((self.cola / NOMBRE_METAL_TRACKER / "01 pista.mp3").is_file())
        self.assertFalse((self.mt_dir / NOMBRE_METAL_TRACKER).exists())
        render, renderizados = self.renderizar(NOMBRE_METAL_TRACKER)
        self.assertTrue(render["ok"], render)
        self.assertEqual([r.name for r in renderizados], [NOMBRE_METAL_TRACKER])

    def test_el_exito_anota_descargado_y_deja_el_log_del_paso(self):
        # Defecto: sin anotar "descargado" el registro dice que sigue pendiente; sin log, un
        # álbum que no llegó no se puede investigar; los mensajes de la descarga ensuciarían la
        # línea JSON que lee el servicio.
        resultado = self.descargar()

        self.assertEqual(self.estados_ofrecidos(), {"370492": "descargado"})
        log = Path(resultado["log"])
        self.assertEqual(log.parent, pa.DIR_LOGS)
        self.assertIn("progreso de la descarga", log.read_text(encoding="utf-8"))
        self.assertNotIn("progreso de la descarga", self.salida)

    def test_las_credenciales_se_cargan_antes_de_bajar(self):
        # Defecto: sin cargar el .env del proyecto, el paso corre sin METAL_TRACKER_USUARIO y
        # METAL_TRACKER_CLAVE y contesta sin_credenciales_metal_tracker con la clave bien puesta.
        self.descargar()

        self.assertEqual(self.eventos, ["cargar_env", "descargar"])

    def test_se_baja_la_ficha_por_id_y_se_le_pasa_a_descargar_con_el_nombre_de_la_cola(self):
        # Defecto: pasarle a `descargar` la banda con la etiqueta de país o el álbum con "(Lossless)"
        # crea una carpeta con otro nombre que el que se ofreció, se buscó y se aprobó.
        html = FICHA_METAL_TRACKER.replace(
            "Eleine - The Water Taste Of Blood", "Suppuration(UKR) - Pyrozän (Lossless)"
        )
        self.cliente = ClienteDeFichas(html)

        resultado = self.descargar()

        self.assertEqual(self.cliente.pedidas, ["https://en.metal-tracker.com/torrents/370492.html"])
        (llamada,) = self.descarga.call_args_list
        self.assertEqual(llamada.args[0]["id"], 370492)
        self.assertEqual(resultado["album"], "Suppuration - Pyrozän (2026)")
        self.assertTrue((self.cola / "Suppuration - Pyrozän (2026)").is_dir())

    def test_un_fallo_de_la_descarga_devuelve_su_motivo_con_el_id_y_no_anota_nada_nuevo(self):
        # Defecto: tragarse el motivo deja al usuario sin saber por qué no llegó el álbum; anotar
        # "descargado" cuando falló lo da por bajado; mover una descarga a medias la manda al render.
        fallos = (
            {"ok": False, "motivo": "sin_credenciales_metal_tracker"},
            {"ok": False, "motivo": "login_fallido", "id": 370492, "detalle": "clave rechazada"},
            {"ok": False, "motivo": "sin_semillas", "id": 370492, "detalle": "sin semillas"},
            {"ok": False, "motivo": "qbittorrent_caido", "id": 370492, "preservado_en": "/mnt/x/.descargando/1"},
            {"ok": False, "motivo": "ya_existe", "id": 370492, "detalle": "ya existe"},
        )
        for fallo in fallos:
            with self.subTest(motivo=fallo["motivo"]):
                self.descarga.side_effect = None
                self.descarga.return_value = dict(fallo)

                resultado = self.descargar()

                self.assertEqual(resultado["ok"], False)
                self.assertEqual(resultado["id"], 370492)
                for clave, valor in fallo.items():
                    self.assertEqual(resultado[clave], valor)
                self.assertEqual(resultado["album"], NOMBRE_METAL_TRACKER)
                self.assertTrue(Path(resultado["log"]).is_file())
                self.assertEqual(self.estados_ofrecidos(), {"370492": "ofrecido"})
                self.assertEqual(pa.listar_carpetas(self.cola), [])

    def test_no_se_mueve_sobre_una_carpeta_con_ese_nombre(self):
        # Defecto: `rename` sobre una carpeta vacía la reemplaza sin avisar, y sobre una con
        # contenido falla a medias; en cualquier origen, `renderizar --carpeta` tomaría la primera
        # de las dos y renderizaría la equivocada.
        for origen in (self.cola, self.album, self.ep):
            with self.subTest(origen=origen.name):
                existente = origen / NOMBRE_METAL_TRACKER
                existente.mkdir()
                self.descarga.side_effect = self.descarga_falsa

                resultado = self.descargar()

                self.assertEqual(resultado["ok"], False)
                self.assertEqual(resultado["motivo"], "ya_existe")
                self.assertEqual(resultado["id"], 370492)
                self.assertEqual(resultado["album"], NOMBRE_METAL_TRACKER)
                bajada = self.mt_dir / NOMBRE_METAL_TRACKER
                self.assertEqual(resultado["preservado_en"], str(bajada))
                self.assertEqual(list(existente.iterdir()), [])
                self.assertTrue((bajada / "01 pista.mp3").is_file())
                self.assertEqual(self.estados_ofrecidos(), {"370492": "ofrecido"})
                existente.rmdir()
                shutil.rmtree(bajada)

    def test_el_movimiento_se_hace_con_el_candado_de_los_origenes(self):
        # Defecto: mover el álbum sin el candado deja que `buscar` o `restaurar` listen los
        # orígenes a mitad de la mudanza y ofrezcan o aparten un álbum a medias.
        al_soltar = []
        real = pa.bloqueo

        @contextlib.contextmanager
        def espia(nombre):
            with real(nombre):
                yield
                if nombre == "origenes":
                    al_soltar.append((self.cola / NOMBRE_METAL_TRACKER).is_dir())

        with mock.patch.object(pa, "bloqueo", espia):
            resultado = self.descargar()

        self.assertTrue(resultado["ok"], resultado)
        self.assertEqual(al_soltar, [True])

    def test_si_no_se_puede_mover_se_dice_y_lo_descargado_se_queda(self):
        # Defecto: perder (o borrar) lo que costó horas bajar porque el movimiento falló, y dar
        # el álbum por listo.
        with mock.patch.object(Path, "rename", side_effect=OSError(errno.EXDEV, "Invalid cross-device link")):
            resultado = self.descargar()

        self.assertEqual(resultado["ok"], False)
        self.assertEqual(resultado["motivo"], "no_se_pudo_mover")
        self.assertEqual(resultado["id"], 370492)
        self.assertEqual(resultado["preservado_en"], str(self.mt_dir / NOMBRE_METAL_TRACKER))
        self.assertTrue((self.mt_dir / NOMBRE_METAL_TRACKER / "01 pista.mp3").is_file())
        self.assertEqual(self.estados_ofrecidos(), {"370492": "ofrecido"})

    def test_si_no_se_puede_leer_la_ficha_no_se_baja_nada(self):
        # Defecto: bajar un torrent sin saber qué álbum es (nombre de carpeta inventado), o caerse
        # con un traceback en vez de decir el motivo.
        casos = {
            "sin_conexion": ClienteDeFichas(error=senal_mt.ErrorSitio("HTTP 503")),
            "lanzamiento_no_existe": ClienteDeFichas(estado=404),
            "pagina_ilegible": ClienteDeFichas("<html>otra cosa</html>"),
        }
        for motivo, cliente in casos.items():
            with self.subTest(motivo):
                self.cliente = cliente

                resultado = self.descargar()

                self.assertEqual(resultado["ok"], False)
                self.assertEqual(resultado["motivo"], motivo)
                self.assertEqual(resultado["id"], 370492)
                self.assertTrue(Path(resultado["log"]).is_file())
                self.descarga.assert_not_called()
                self.assertEqual(self.estados_ofrecidos(), {"370492": "ofrecido"})

    def test_una_ficha_sin_banda_no_se_baja(self):
        # Defecto: sin banda no hay "Banda - Álbum (año)": la carpeta saldría con otro nombre, o
        # el paso se caería con un TypeError en vez de decir el motivo.
        self.cliente = ClienteDeFichas(FICHA_METAL_TRACKER.replace("Eleine - The Water", "The Water"))

        resultado = self.descargar()

        self.assertEqual((resultado["ok"], resultado["motivo"]), (False, "pagina_ilegible"))
        self.descarga.assert_not_called()

    def test_anotar_usa_el_candado_entre_procesos(self):
        # Defecto: un Saltar y el `buscar` siguiente (dos procesos) reescriben el registro a la vez
        # y uno pierde su id, que se vuelve a ofrecer.
        retenidos, durante = [], []
        real = pa.bloqueo

        @contextlib.contextmanager
        def espia(nombre):
            with real(nombre):
                retenidos.append(nombre)
                yield
                retenidos.remove(nombre)

        anotar_real = fuente_mt.anotar

        def anotar(id_lanzamiento, estado):
            durante.append((estado, list(retenidos)))
            anotar_real(id_lanzamiento, estado)

        with mock.patch.object(pa, "bloqueo", espia), mock.patch.object(fuente_mt, "anotar", anotar):
            self.descargar()
            pa.saltar_metal_tracker(5)

        self.assertEqual(
            durante,
            [("descargado", ["metal_tracker_ofrecidos"]), ("saltado", ["metal_tracker_ofrecidos"])],
        )

    def test_saltar_dice_si_no_pudo_anotar(self):
        # Defecto: responder ok sin haber anotado deja creer que el estreno quedó saltado.
        self.ofrecidos.unlink()
        self.ofrecidos.mkdir()  # un directorio donde iba el archivo: no se puede escribir

        resultado = pa.saltar_metal_tracker(370492)

        self.assertEqual((resultado["ok"], resultado["motivo"], resultado["id"]), (False, "no_se_pudo_anotar", 370492))

    def test_el_exito_borra_la_portada_de_la_oferta_y_el_fallo_no(self):
        # Defecto: la portada de cada estreno ofrecido se queda para siempre en capturas/; y
        # borrarla en un fallo deja sin foto un reintento.
        portada = pa.DIR_CAPTURAS / "metal_tracker_370492.jpg"
        portada.parent.mkdir(parents=True, exist_ok=True)
        portada.write_bytes(b"portada")
        self.descarga.side_effect = None
        self.descarga.return_value = {"ok": False, "motivo": "sin_semillas", "id": 370492}

        self.descargar()
        self.assertTrue(portada.exists())

        self.descarga.side_effect = self.descarga_falsa
        self.descargar()
        self.assertFalse(portada.exists())

    def test_saltar_anota_saltado_y_borra_la_portada(self):
        # Defecto: un "saltado" sin anotar vuelve a ofrecerse; una portada sin borrar se acumula.
        portada = pa.DIR_CAPTURAS / "metal_tracker_370492.jpg"
        portada.parent.mkdir(parents=True, exist_ok=True)
        portada.write_bytes(b"portada")

        resultado = pa.saltar_metal_tracker(370492)

        self.assertEqual(resultado, {"ok": True, "id": 370492})
        self.assertEqual(self.estados_ofrecidos(), {"370492": "saltado"})
        self.assertFalse(portada.exists())

    def test_saltar_sin_portada_ni_registro_previo_tambien_funciona(self):
        # Defecto: tropezar con una portada que ya no está (reinicio, limpieza a mano) y no anotar.
        resultado = pa.saltar_metal_tracker(111)

        self.assertEqual(resultado, {"ok": True, "id": 111})
        self.assertEqual(self.estados_ofrecidos(), {"370492": "ofrecido", "111": "saltado"})

    def test_anotar_un_estado_no_pisa_los_demas_ids(self):
        # Defecto: reescribir el registro de ofrecidos entero con un solo id pierde los demás y los
        # vuelve a ofrecer.
        fuente_mt.anotar(1, "ofrecido")
        fuente_mt.anotar(2, "saltado")

        self.descargar()
        pa.saltar_metal_tracker(3)

        self.assertEqual(
            self.estados_ofrecidos(), {"1": "ofrecido", "2": "saltado", "3": "saltado", "370492": "descargado"}
        )

    def test_los_subcomandos_reciben_el_id_y_responden_una_linea_json(self):
        # Defecto: un subcomando sin registrar en `main` o con el id como texto rompe el servicio
        # al primer toque de botón.
        with mock.patch.object(pa, "descargar_metal_tracker", return_value={"ok": True, "id": 7}) as descargar, \
                mock.patch.object(pa, "saltar_metal_tracker", return_value={"ok": False, "motivo": "x"}) as saltar, \
                mock.patch.object(pa.os, "chdir"), contextlib.redirect_stdout(io.StringIO()) as salida:
            codigos = [
                pa.main(["descargar_metal_tracker", "--id", "7"]),
                pa.main(["saltar_metal_tracker", "--id", "8"]),
            ]

        descargar.assert_called_once_with(7)
        saltar.assert_called_once_with(8)
        self.assertEqual(codigos, [0, 1])
        self.assertEqual(
            [json.loads(linea) for linea in salida.getvalue().splitlines()],
            [{"ok": True, "id": 7}, {"ok": False, "motivo": "x"}],
        )

    def test_el_id_es_obligatorio_y_numerico(self):
        # Defecto: un id vacío o con letras llegaría a la URL de descarga.
        for subcomando in ("descargar_metal_tracker", "saltar_metal_tracker"):
            self.assertEqual(pa.parse_args([subcomando, "--id", "370492"]).id, 370492)
        for argumentos in (["descargar_metal_tracker"], ["saltar_metal_tracker"],
                           ["descargar_metal_tracker", "--id", "abc"], ["saltar_metal_tracker", "--id", "1;2"]):
            with self.subTest(argumentos), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    pa.parse_args(argumentos)


class ClienteDeFichas:
    """Un `senales.metal_tracker.Cliente` falso: devuelve la ficha, un 404 o levanta un error."""

    def __init__(self, html="", estado=200, error=None):
        self.html, self.estado, self.error = html, estado, error
        self.pedidas = []

    def obtener(self, url, datos=None, permitir_404=False):
        self.pedidas.append(url)
        if self.error:
            raise self.error
        if self.estado == 404 and permitir_404:
            return 404, ""
        return self.estado, self.html


if __name__ == "__main__":
    unittest.main()
