"""Tests del servicio que publica álbumes con aprobación por Telegram.

Telegram y los pasos de pipeline_agente.py son falsos; las carpetas y el
estado del servicio son reales (en un directorio temporal).
"""
import logging
import os
import shutil
import signal
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import requests

import pipeline_agente as pa
import servicio_publicar as sp

USUARIO = 42


class TelegramFalso:
    chat_id = str(USUARIO)

    def __init__(self):
        self.mensajes = []
        self.sin_botones = []
        self.respuestas = []
        self.updates = []
        self.siguiente_update = 1
        self.falla = None
        self.esperas = []

    def actualizaciones(self, offset, espera):
        self.esperas.append(espera)
        if self.falla:
            raise self.falla
        pendientes = [u for u in self.updates if u["update_id"] >= offset]
        self.updates = []
        return pendientes

    def mandar(self, texto, botones=None, foto=None):
        filas = botones or []
        self.mensajes.append(
            {"texto": texto, "botones": [b for fila in filas for b in fila], "foto": foto}
        )
        return len(self.mensajes)

    def quitar_botones(self, message_id):
        self.sin_botones.append(message_id)

    def responder_boton(self, consulta_id, texto):
        self.respuestas.append(texto)

    def apretar(self, mensaje, etiqueta, de=USUARIO):
        datos = dict(mensaje["botones"])[etiqueta]
        self.updates.append(
            {
                "update_id": self.siguiente_update,
                "callback_query": {"id": "c", "from": {"id": de}, "data": datos},
            }
        )
        self.siguiente_update += 1


def escribir_en(telegram, texto, de=USUARIO):
    telegram.updates.append(
        {
            "update_id": telegram.siguiente_update,
            "message": {"message_id": 900, "from": {"id": de}, "chat": {"id": de}, "text": texto},
        }
    )
    telegram.siguiente_update += 1


class ProcesoFalso:
    def __init__(self, argumentos):
        self.argumentos = argumentos
        self.salida = None

    def resultado(self):
        return self.salida


class LanzadorFalso:
    def __init__(self):
        self.procesos = []

    def __call__(self, argumentos):
        proceso = ProcesoFalso(list(argumentos))
        self.procesos.append(proceso)
        return proceso

    def lanzados(self, comando=None):
        return [p.argumentos for p in self.procesos if comando in (None, p.argumentos[0])]

    def terminar(self, comando, resultado):
        proceso = next(
            p for p in self.procesos if p.argumentos[0] == comando and p.salida is None
        )
        if comando == "buscar" and isinstance(resultado, dict):
            # Como el paso real: cada álbum que apartó quedó anotado en ya_en_youtube.tsv al moverlo.
            for entrada in resultado.get("ya_en_youtube") or []:
                if "error" not in entrada and not entrada.get("sin_anotar"):
                    pa.anotar_ya_en_youtube(entrada)
        proceso.salida = resultado


class BaseServicio(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cola = self.tmp / "cola"
        self.renderizando = self.tmp / "Renderizando"
        self.cola.mkdir()
        self.renderizando.mkdir()
        parches = [
            mock.patch.object(pa, "DIRS_ORIGEN_RENDER", (self.cola,)),
            mock.patch.object(pa, "DIR_RENDERIZANDO", self.renderizando),
            mock.patch.object(pa, "PENDIENTES_JSON", self.tmp / "pendientes.json"),
            mock.patch.object(pa, "REGISTRO_PUBLICADOS", self.tmp / "ya_publicados.tsv"),
            mock.patch.object(pa, "PROGRAMADOS_JSONL", self.tmp / "programados.jsonl"),
            mock.patch.object(pa, "ORIGINALES_JSON", self.tmp / "originales_subidos.json"),
            mock.patch.object(pa, "DIR_AGENTE", self.tmp / "agente"),
            # Sin la carpeta creada no hay de dónde ofrecer videos propios: la prueba que los quiere la crea.
            mock.patch.object(pa, "DIR_LYRIC_VIDEOS", self.tmp / "songs"),
            mock.patch.object(pa, "DIR_LETRAS_VIEJAS", self.tmp / "Daniel Banariba"),
            mock.patch.object(pa, "render_en_curso", return_value=False),
            mock.patch.object(pa, "analisis_en_curso", return_value=False),
            mock.patch.object(pa, "narracion_en_curso", return_value=False),
        ]
        for parche in parches:
            parche.start()
            self.addCleanup(parche.stop)
        self.addCleanup(shutil.rmtree, self.tmp)
        self.telegram = TelegramFalso()
        self.lanzador = LanzadorFalso()
        # Hora de pared: en 0 la corrida diaria de `apelar` no toca (otro test la mueve).
        self.ahora = 0.0
        self.servicio = self.nuevo_servicio()

    def nuevo_servicio(self):
        servicio = sp.Servicio(
            self.telegram, self.lanzador, estado_json=self.tmp / "servicio.json", ahora=lambda: self.ahora
        )
        servicio.pausa_error_s = 0
        servicio.iniciar()
        return servicio

    def ultima_pregunta(self):
        return [m for m in self.telegram.mensajes if m["botones"]][-1]

    def album_en_cola(self, nombre):
        (self.cola / nombre).mkdir()

    def album_renderizado(self, nombre):
        carpeta = self.renderizando / nombre
        carpeta.mkdir()
        (carpeta / f"{nombre}.mp4").write_bytes(b"video")
        return str(carpeta)

    def buscado(self, nombre, **extra):
        """Lo que devuelve `buscar` con un álbum de la cola."""
        return {
            "ok": True, "album": nombre, "carpeta": str(self.cola / nombre),
            "portada": str(self.tmp / "cover.jpg"), "captura_busqueda": str(self.tmp / "busqueda.png"),
            "busqueda": f"{nombre} (Full Album)", "ya_publicados": [], "lista_negra_bandas": [],
            "ya_en_youtube": [], **extra,
        }

    def verificado(self, nombre, ok=True):
        return {
            "ok": ok,
            "album": nombre,
            "captura": str(self.tmp / "captura.jpg"),
            "captura_busqueda": str(self.tmp / "busqueda.png"),
            "busqueda": f"{nombre} (Full Album)",
            "resumen": f"{nombre} · 45:00\n✓ tiene sonido: sí",
        }

    def pedir_aprobacion(self, nombre="Banda - Disco"):
        """Lleva un álbum renderizado sin aceptar antes hasta el mensaje con Subir."""
        carpeta = self.album_renderizado(nombre)
        self.servicio.paso()
        self.lanzador.terminar("verificar", self.verificado(nombre))
        self.servicio.paso()
        return carpeta, self.telegram.mensajes[-1]

    def preguntar_antes_de_renderizar(
        self, nombre="Banda - Disco", apartados=(), lista_negra=(), dejar_adelantada=False, **extra
    ):
        """Lleva un álbum de la cola hasta la pregunta de antes del render.

        `extra` suma campos al resultado de `buscar` (por ejemplo, el turno y las descargas).
        Con la pregunta en pantalla el servicio lanza solo la búsqueda de la siguiente oferta
        (`adelantar_busqueda`): salvo con `dejar_adelantada`, aquí termina sin traer nada, como un
        `buscar` que ya acabó, para que los tests que no la usan sigan como antes. Los de
        TestOfertaAdelantada la dejan corriendo.
        """
        if not (self.cola / nombre).is_dir():
            self.album_en_cola(nombre)
        self.servicio.paso()
        self.lanzador.terminar(
            "buscar",
            {
                "ok": True,
                "album": nombre,
                "carpeta": str(self.cola / nombre),
                "portada": str(self.tmp / "cover.jpg"),
                "captura_busqueda": str(self.tmp / "busqueda.png"),
                "busqueda": f"{nombre} (Full Album)",
                "ya_publicados": list(apartados),
                "lista_negra_bandas": list(lista_negra),
                **extra,
            },
        )
        self.servicio.paso()
        if not dejar_adelantada:
            self.cerrar_adelantada()
        return str(self.cola / nombre), self.ultima_pregunta()

    def cerrar_adelantada(self):
        """Termina sin traer nada la búsqueda adelantada que corre detrás de una oferta, como un `buscar` ya acabado."""
        if any(argumentos[0] == "buscar" for argumentos, _ in self.servicio.tareas):
            self.lanzador.terminar("buscar", {"ok": False, "motivo": "sin_albumes", "ya_publicados": []})
            self.servicio.paso()

    def aceptar(self, nombre="Banda - Disco"):
        """Acepta el álbum antes del render; devuelve su carpeta en la cola."""
        carpeta, pregunta = self.preguntar_antes_de_renderizar(nombre)
        self.telegram.apretar(pregunta, "✅ Renderizar y subir")
        self.servicio.paso()
        return carpeta

    def renderizar_aceptado(self, nombre="Banda - Disco"):
        """Acepta el álbum y simula su render: queda en Renderizando/ y se lanza verificar."""
        self.aceptar(nombre)
        carpeta = self.album_renderizado(nombre)
        shutil.rmtree(self.cola / nombre)
        self.lanzador.terminar("renderizar", {"ok": True, "album": nombre, "carpeta": carpeta})
        self.servicio.paso()
        return carpeta


class TestEsperaDeTelegram(BaseServicio):
    def test_una_tarea_sin_hora_de_inicio_no_corta_el_ciclo_del_servicio(self):
        # Defecto: indexar self.inicios sin respaldo; una tarea sin hora (un camino futuro, un reinicio a medias)
        # lanza KeyError dentro de atender_telegram, que solo atrapa errores de Telegram, y el ciclo se cae.
        self.servicio.tareas.append((["buscar"], object()))

        self.assertEqual(self.servicio.espera_de_telegram(), sp.ESPERA_TELEGRAM_S)

    def test_con_un_paso_corriendo_no_espera_20_s_para_ver_su_resultado(self):
        # Defecto (2026-12-05): el servicio esperaba mensajes hasta 20 s y recién después miraba los pasos.
        # Un ⏭️ Saltar (0 s de trabajo) y la búsqueda siguiente (4 s) tardaban unos 40 s en traer la oferta.
        self.album_en_cola("Banda - Disco")
        self.servicio.paso()  # lanza la búsqueda

        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])
        self.assertEqual(self.telegram.esperas[-1], sp.ESPERA_TELEGRAM_CON_PASOS_S)
        self.assertLessEqual(sp.ESPERA_TELEGRAM_CON_PASOS_S, 2)

    def test_sin_pasos_corriendo_espera_los_mensajes_como_siempre(self):
        # Defecto que atrapa: preguntarle a Telegram cada segundo aunque nada esté corriendo.
        self.preguntar_antes_de_renderizar()
        self.assertEqual(self.servicio.tareas, [])

        self.servicio.paso()

        self.assertEqual(self.telegram.esperas[-1], sp.ESPERA_TELEGRAM_S)

    def test_un_paso_largo_deja_de_acortar_la_espera_pasado_su_primer_rato(self):
        # Defecto (revisión 2026-12-05): con 1 s mientras corra cualquier paso, un render o una subida de horas
        # hacía preguntarle a Telegram 20 veces más y repetir el ciclo entero cada segundo.
        self.servicio.reloj = lambda: self.reloj
        self.reloj = 1000.0
        self.servicio.lanzar_paso("renderizar", "--carpeta", "Banda - Disco")

        self.servicio.paso()
        self.assertEqual(self.telegram.esperas[-1], sp.ESPERA_TELEGRAM_CON_PASOS_S)

        self.reloj += sp.ESPERA_CORTA_DURANTE_S - 1
        self.servicio.paso()
        self.assertEqual(self.telegram.esperas[-1], sp.ESPERA_TELEGRAM_CON_PASOS_S)

        self.reloj += 2
        self.servicio.paso()
        self.assertEqual(self.telegram.esperas[-1], sp.ESPERA_TELEGRAM_S)
        self.assertEqual(len(self.servicio.tareas), 1)

    def test_un_paso_corto_lanzado_junto_a_uno_largo_vuelve_a_acortar_la_espera(self):
        # Defecto: decidir la espera por el paso más viejo (o por el hecho de haber alguno) y no por el más
        # reciente: un ⏭️ Saltar con una subida de horas en marcha volvería a tardar los 20 s.
        self.servicio.reloj = lambda: self.reloj
        self.reloj = 1000.0
        self.servicio.lanzar_paso("renderizar", "--carpeta", "Banda - Disco")
        self.reloj += sp.ESPERA_CORTA_DURANTE_S + 500
        self.servicio.paso()
        self.assertEqual(self.telegram.esperas[-1], sp.ESPERA_TELEGRAM_S)

        self.servicio.lanzar_paso("eliminar", "--carpeta", "Banda - Otro")
        self.servicio.paso()

        self.assertEqual(self.telegram.esperas[-1], sp.ESPERA_TELEGRAM_CON_PASOS_S)


class TestAprobacion(BaseServicio):
    def test_album_renderizado_llega_en_un_solo_mensaje_con_foto_y_botones(self):
        carpeta, mensaje = self.pedir_aprobacion()

        self.assertEqual(self.lanzador.lanzados("verificar"), [["verificar", "--carpeta", carpeta]])
        busqueda, pregunta = self.telegram.mensajes
        self.assertEqual(busqueda["foto"], str(self.tmp / "busqueda.png"))
        self.assertIn("Banda - Disco (Full Album)", busqueda["texto"])
        self.assertEqual(busqueda["botones"], [])
        self.assertIs(pregunta, mensaje)
        self.assertEqual(mensaje["foto"], str(self.tmp / "captura.jpg"))
        self.assertIn("Banda - Disco · 45:00", mensaje["texto"])
        self.assertEqual(
            [etiqueta for etiqueta, _ in mensaje["botones"]],
            ["✅ Subir", "❌ Rechazar", "🗑 Eliminar (ya está publicado)"],
        )

    def test_no_sube_ni_renderiza_otro_mientras_no_haya_respuesta(self):
        self.album_en_cola("Banda - Otro")
        self.pedir_aprobacion()
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("subir"), [])
        self.assertEqual(self.lanzador.lanzados("buscar"), [])

    def test_boton_de_otro_usuario_no_sube_nada(self):
        _, mensaje = self.pedir_aprobacion()

        self.telegram.apretar(mensaje, "✅ Subir", de=99)
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("subir"), [])

    def test_doble_toque_en_subir_sube_una_sola_vez(self):
        carpeta, mensaje = self.pedir_aprobacion()

        self.telegram.apretar(mensaje, "✅ Subir")
        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("subir"), [["subir", "--carpeta", carpeta]])

    def test_subir_programa_el_video_y_sigue_con_el_proximo_album(self):
        carpeta, mensaje = self.pedir_aprobacion()
        self.album_en_cola("Banda - Siguiente")

        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        shutil.rmtree(carpeta)
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "VID1", "titulo": "Banda - Disco", "carpeta_borrada": True}
        )
        self.servicio.paso()

        self.assertEqual(
            self.lanzador.lanzados("programar"), [["programar", "--video-id", "VID1", "--esperar"]]
        )
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])
        self.assertIn("Banda - Disco", self.telegram.mensajes[-1]["texto"])

    def test_si_falla_la_subida_vuelve_a_preguntar(self):
        # Solo el límite del canal espera solo (TestLimiteDelCanal); lo demás pregunta.
        carpeta, mensaje = self.pedir_aprobacion()

        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        self.lanzador.terminar("subir", {"ok": False, "motivo": "sin_credenciales"})
        self.servicio.paso()
        self.telegram.apretar(self.ultima_pregunta(), "✅ Subir")
        self.servicio.paso()

        self.assertEqual(
            self.lanzador.lanzados("subir"),
            [["subir", "--carpeta", carpeta], ["subir", "--carpeta", carpeta]],
        )

    def test_album_subido_sin_poder_borrar_la_carpeta_no_se_vuelve_a_ofrecer(self):
        _, mensaje = self.pedir_aprobacion()

        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "VID1", "titulo": "T", "carpeta_borrada": False}
        )
        self.servicio.paso()
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertEqual(len([m for m in self.telegram.mensajes if m["botones"]]), 1)

    def test_miniatura_que_no_se_pudo_poner_se_avisa_con_el_enlace_de_studio(self):
        _, mensaje = self.pedir_aprobacion()

        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        self.lanzador.terminar(
            "subir",
            {
                "ok": True, "video_id": "VID1", "titulo": "T", "carpeta_borrada": True,
                "miniatura": False, "miniatura_error": "HttpError 403",
            },
        )
        self.servicio.paso()

        aviso = next(m["texto"] for m in self.telegram.mensajes if "Subido como privado" in m["texto"])
        self.assertIn("miniatura", aviso)
        self.assertIn("HttpError 403", aviso)
        self.assertIn("https://studio.youtube.com/video/VID1/edit", aviso)

    def test_subida_que_registro_el_video_y_murio_no_pregunta_otra_vez(self):
        _, mensaje = self.pedir_aprobacion()

        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        pa.guardar_pendientes([{"video_id": "VID1", "titulo": "T", "album": "Banda - Disco"}])
        self.lanzador.terminar("subir", {"ok": False, "motivo": "sin_respuesta"})
        self.servicio.paso()
        self.servicio.paso()

        self.assertEqual(len([m for m in self.telegram.mensajes if m["botones"]]), 1)
        self.assertEqual(self.lanzador.lanzados("verificar"), [self.lanzador.lanzados("verificar")[0]])
        self.assertIn(["programar", "--video-id", "VID1", "--esperar"], self.lanzador.lanzados())

    def test_eliminar_borra_el_album_sin_subirlo_y_sigue(self):
        carpeta, mensaje = self.pedir_aprobacion()
        self.album_en_cola("Banda - Siguiente")

        self.telegram.apretar(mensaje, "🗑 Eliminar (ya está publicado)")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("buscar"), [])
        shutil.rmtree(carpeta)
        self.lanzador.terminar("eliminar", {"ok": True, "album": "Banda - Disco", "papelera": "/Papelera/x"})
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("eliminar"), [["eliminar", "--carpeta", carpeta]])
        self.assertEqual(self.lanzador.lanzados("subir"), [])
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])

    def test_si_no_se_puede_eliminar_no_se_vuelve_a_ofrecer(self):
        _, mensaje = self.pedir_aprobacion()

        self.telegram.apretar(mensaje, "🗑 Eliminar (ya está publicado)")
        self.servicio.paso()
        self.lanzador.terminar("eliminar", {"ok": False, "motivo": "no_se_pudo_borrar"})
        self.servicio.paso()
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertTrue(any("No pude borrar" in m["texto"] for m in self.telegram.mensajes))

    def test_rechazar_no_sube_no_vuelve_a_preguntar_y_sigue(self):
        _, mensaje = self.pedir_aprobacion()
        self.album_en_cola("Banda - Siguiente")

        self.telegram.apretar(mensaje, "❌ Rechazar")
        self.servicio.paso()
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("subir"), [])
        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])


class TestAntesDeRenderizar(BaseServicio):
    """El álbum se pregunta con la búsqueda y la portada antes de gastar el render."""

    def test_manda_la_busqueda_y_pregunta_con_la_portada_sin_renderizar(self):
        _, pregunta = self.preguntar_antes_de_renderizar()
        for _ in range(3):
            self.servicio.paso()

        busqueda, mensaje = self.telegram.mensajes
        self.assertEqual(busqueda["foto"], str(self.tmp / "busqueda.png"))
        self.assertIn("Banda - Disco (Full Album)", busqueda["texto"])
        self.assertEqual(busqueda["botones"], [])
        self.assertIs(mensaje, pregunta)
        self.assertEqual(mensaje["foto"], str(self.tmp / "cover.jpg"))
        self.assertIn("Banda - Disco", mensaje["texto"])
        self.assertEqual(
            [etiqueta for etiqueta, _ in mensaje["botones"]],
            ["✅ Renderizar y subir", "🔞 Censurar", "🗑 Eliminar (ya está publicado)"],
        )
        # La segunda es la búsqueda adelantada de la siguiente oferta, que no repite el álbum en pantalla.
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"], ["buscar", "--excluir=Banda - Disco"]])
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])

    PAPELERA = "/Papelera/20261111-180000-abc123"

    def eliminar_desde_la_pregunta(self):
        """Aprieta Eliminar en la pregunta de antes del render; devuelve la carpeta y el aviso."""
        carpeta, pregunta = self.preguntar_antes_de_renderizar()
        self.telegram.apretar(pregunta, "🗑 Eliminar (ya está publicado)")
        self.servicio.paso()
        shutil.rmtree(carpeta)
        self.lanzador.terminar("eliminar", {"ok": True, "album": "Banda - Disco", "papelera": self.PAPELERA})
        self.servicio.paso()
        return carpeta, self.ultima_pregunta()

    def test_eliminar_aparta_el_album_de_la_cola_sin_renderizar_y_pregunta_por_el_siguiente(self):
        # Defecto: la pregunta de Deshacer frenaba al próximo álbum hasta apretarla.
        self.album_en_cola("Banda - Siguiente")

        carpeta, aviso = self.eliminar_desde_la_pregunta()

        self.assertEqual(self.lanzador.lanzados("eliminar"), [["eliminar", "--carpeta", carpeta]])
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])
        # La búsqueda adelantada no trajo nada (la helper la termina vacía): la normal sigue al borrar.
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"], ["buscar", "--excluir=Banda - Disco"], ["buscar"]])
        self.assertIn("Borré Banda - Disco", aviso["texto"])
        self.assertEqual([etiqueta for etiqueta, _ in aviso["botones"]], ["↩️ Deshacer"])

    def test_deshacer_devuelve_el_album_y_avisa_donde_quedo(self):
        # Defecto: un toque de más en Eliminar no tenía vuelta atrás.
        carpeta, aviso = self.eliminar_desde_la_pregunta()

        self.telegram.apretar(aviso, "↩️ Deshacer")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("restaurar"), [["restaurar", "--papelera", self.PAPELERA]])
        self.lanzador.terminar("restaurar", {"ok": True, "album": "Banda - Disco", "carpeta": carpeta})
        self.servicio.paso()

        self.assertIn("↩️ Volvió Banda - Disco a cola/", self.telegram.mensajes[-1]["texto"])

    def test_deshacer_lo_que_ya_se_vacio_avisa_que_no_se_puede(self):
        # Defecto: el aviso de un deshacer que no pudo no decía por qué.
        _, aviso = self.eliminar_desde_la_pregunta()

        self.telegram.apretar(aviso, "↩️ Deshacer")
        self.servicio.paso()
        self.lanzador.terminar("restaurar", {"ok": False, "motivo": "ya_no_esta", "album": "Banda - Disco"})
        self.servicio.paso()

        texto = self.telegram.mensajes[-1]["texto"]
        self.assertIn("No pude devolver Banda - Disco", texto)
        self.assertIn("ya no está en la papelera", texto)

    def test_deshacer_un_album_con_otra_carpeta_en_su_lugar_habla_de_una_carpeta(self):
        # Defecto: el aviso de los videos propios ("ya hay algo", "un archivo") reemplazó al de los
        # álbumes, que siempre son carpetas.
        _, aviso = self.eliminar_desde_la_pregunta()

        self.telegram.apretar(aviso, "↩️ Deshacer")
        self.servicio.paso()
        self.lanzador.terminar("restaurar", {"ok": False, "motivo": "ya_existe", "album": "Banda - Disco"})
        self.servicio.paso()

        self.assertIn("ya hay una carpeta con ese nombre en su lugar", self.telegram.mensajes[-1]["texto"])

    def test_si_no_se_puede_eliminar_avisa_que_quedo_en_la_cola(self):
        _, pregunta = self.preguntar_antes_de_renderizar()

        self.telegram.apretar(pregunta, "🗑 Eliminar (ya está publicado)")
        self.servicio.paso()
        self.lanzador.terminar("eliminar", {"ok": False, "motivo": "no_se_pudo_borrar"})
        self.servicio.paso()

        aviso = self.telegram.mensajes[-1]["texto"]
        self.assertIn("No pude borrar Banda - Disco", aviso)
        self.assertIn(f"Quedó en {self.cola.name}/", aviso)

    def test_aceptar_renderiza_verifica_y_sube_sin_volver_a_preguntar(self):
        carpeta_cola = self.aceptar()
        self.assertEqual(
            self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", Path(carpeta_cola).name]]
        )
        carpeta = self.album_renderizado("Banda - Disco")
        shutil.rmtree(carpeta_cola)
        self.lanzador.terminar("renderizar", {"ok": True, "album": "Banda - Disco", "carpeta": carpeta})
        self.servicio.paso()
        self.lanzador.terminar("verificar", self.verificado("Banda - Disco"))
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("subir"), [["subir", "--carpeta", carpeta]])
        self.assertEqual(len([m for m in self.telegram.mensajes if m["botones"]]), 1)

    def test_si_un_chequeo_falla_no_sube_y_pregunta_con_la_captura_del_video(self):
        self.renderizar_aceptado()
        self.lanzador.terminar("verificar", self.verificado("Banda - Disco", ok=False))
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("subir"), [])
        pregunta = self.ultima_pregunta()
        self.assertEqual(pregunta["foto"], str(self.tmp / "captura.jpg"))
        self.assertIn("Hay tests fallidos", pregunta["texto"])
        self.assertIn("✅ Subir", dict(pregunta["botones"]))

    def test_la_pregunta_del_siguiente_sale_cuando_termina_la_subida(self):
        carpeta = self.renderizar_aceptado()
        self.album_en_cola("Banda - Siguiente")
        self.lanzador.terminar("verificar", self.verificado("Banda - Disco"))
        self.servicio.paso()
        self.servicio.paso()
        # Solo la normal y la adelantada de cuando salió la pregunta: nada más mientras sube.
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"], ["buscar", "--excluir=Banda - Disco"]])

        shutil.rmtree(carpeta)
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "VID1", "titulo": "Banda - Disco", "carpeta_borrada": True}
        )
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"], ["buscar", "--excluir=Banda - Disco"], ["buscar"]])

    def test_un_reinicio_a_mitad_del_render_aceptado_lo_renderiza_sin_volver_a_preguntar(self):
        carpeta_cola = self.aceptar()

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados(), [["renderizar", "--carpeta", Path(carpeta_cola).name]])
        self.assertEqual(len([m for m in self.telegram.mensajes if m["botones"]]), 1)

    def test_un_album_aceptado_que_ya_no_esta_en_la_cola_no_se_vuelve_a_renderizar(self):
        carpeta_cola = self.aceptar()
        shutil.rmtree(carpeta_cola)
        self.lanzador.terminar(
            "renderizar", {"ok": False, "motivo": "render_fallido", "album": "Banda - Disco",
                           "movido_a_error404": True, "log_final": ""}
        )
        self.album_en_cola("Banda - Siguiente")
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("renderizar")), 1)
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"], ["buscar", "--excluir=Banda - Disco"], ["buscar"]])


class TestCensurar(BaseServicio):
    """El botón «🔞 Censurar»: aparta el álbum, analiza su portada sin frenar las preguntas y pide aprobación."""

    CENSURAR = "🔞 Censurar"
    ACEPTAR = "✅ Aceptar"
    VOLVER = "🔁 Volver a analizar"
    ELIMINAR = "🗑 Eliminar"
    PAPELERA = "/Papelera/20261113-120000-abc123"

    def etiquetas(self, mensaje):
        return [etiqueta for etiqueta, _ in mensaje["botones"]]

    def preguntas(self):
        return [m for m in self.telegram.mensajes if m["botones"]]

    def en_censura(self, nombre="Banda - Disco"):
        return str(self.tmp / "Censura" / nombre)

    def mandar_a_censura(self, nombre="Banda - Disco"):
        """Aprieta 🔞 Censurar en la pregunta del álbum y deja `a_censura` terminada."""
        carpeta, pregunta = self.preguntar_antes_de_renderizar(nombre)
        self.telegram.apretar(pregunta, self.CENSURAR)
        self.servicio.paso()
        (self.tmp / "Censura").mkdir(exist_ok=True)
        shutil.move(carpeta, self.en_censura(nombre))
        self.lanzador.terminar(
            "a_censura", {"ok": True, "album": nombre, "carpeta": self.en_censura(nombre)}
        )
        self.servicio.paso()
        return carpeta

    def resultado_del_analisis(self, nombre="Banda - Disco", intento=1, **cambios):
        resultado = {
            "ok": True, "album": nombre, "intento": intento, "encontradas": ["pene"], "nuevas": 1,
            "zonas": 1, "original": str(self.tmp / "vista_original.jpg"),
            "censurada": str(self.tmp / "vista_censurada.jpg"), "descargado": True,
        }
        resultado.update(cambios)
        return resultado

    def analizado(self, nombre="Banda - Disco", intento=1, **cambios):
        """Termina el análisis en curso y devuelve la pregunta que llega."""
        self.lanzador.terminar("censurar", self.resultado_del_analisis(nombre, intento, **cambios))
        self.servicio.paso()
        return self.ultima_pregunta()

    def censurado(self, nombre="Banda - Disco"):
        self.mandar_a_censura(nombre)
        return self.analizado(nombre)

    def aceptado_de_vuelta(self, nombre="Banda - Disco"):
        """Termina `aceptar_censura`: el álbum vuelve a la cola con su portada censurada."""
        shutil.move(self.en_censura(nombre), self.cola / nombre)
        self.lanzador.terminar(
            "aceptar_censura", {"ok": True, "album": nombre, "carpeta": str(self.cola / nombre)}
        )
        self.servicio.paso()

    # -- S1: apartar y seguir ----------------------------------------------------

    def test_censurar_aparta_el_album_y_la_pregunta_siguiente_no_espera_al_analisis(self):
        # Defecto: la pregunta siguiente esperaba a que terminara el análisis, que tarda minutos.
        self.album_en_cola("Banda - Siguiente")
        carpeta, pregunta = self.preguntar_antes_de_renderizar(dejar_adelantada=True)

        self.telegram.apretar(pregunta, self.CENSURAR)
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("a_censura"), [["a_censura", "--carpeta", carpeta]])
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])
        self.assertEqual(self.lanzador.lanzados("eliminar"), [])
        # Mientras el álbum no se haya movido, nada se pregunta aunque la búsqueda adelantada ya trajo el
        # siguiente (con el álbum en su sitio, `buscar` volvería a elegirlo).
        self.lanzador.terminar("buscar", self.buscado("Banda - Siguiente"))
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 2)
        self.assertEqual(len(self.preguntas()), 1)

        shutil.move(carpeta, self.tmp / "Banda - Disco")
        self.lanzador.terminar("a_censura", {"ok": True, "album": "Banda - Disco", "carpeta": self.en_censura()})
        self.servicio.paso()

        self.assertEqual(
            self.lanzador.lanzados("censurar"),
            [["censurar", "--carpeta", self.en_censura(), "--intento", "1"]],
        )
        # El análisis sigue corriendo y el próximo álbum ya está en pantalla; con la GPU ocupada por el
        # análisis no se busca otro por adelantado.
        self.assertIn("Banda - Siguiente", self.ultima_pregunta()["texto"])
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 2)

    def test_censurar_en_modo_lista_tampoco_suma_el_album_a_la_lista(self):
        # Defecto: tratar Censurar como ➕ dejaba el álbum en la lista sin censura y lo renderizaba.
        escribir_en(self.telegram, "/crear_lista")
        self.mandar_a_censura()
        self.album_en_cola("Banda - Siguiente")
        self.servicio.paso()

        self.assertEqual(self.servicio.estado["lista"], [])
        self.assertEqual(self.lanzador.lanzados("buscar")[-1], ["buscar"])

    def test_si_a_censura_falla_avisa_y_no_analiza(self):
        # Defecto: lanzar el análisis sobre un álbum que no se pudo apartar.
        carpeta, pregunta = self.preguntar_antes_de_renderizar()
        self.telegram.apretar(pregunta, self.CENSURAR)
        self.servicio.paso()
        self.lanzador.terminar("a_censura", {"ok": False, "motivo": "ya_existe"})
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("censurar"), [])
        aviso = self.telegram.mensajes[-1]["texto"]
        self.assertIn("No pude apartar Banda - Disco", aviso)
        self.assertEqual(self.servicio.estado["censura"], {})

    # -- S2 y S8: el resultado ---------------------------------------------------

    def test_al_terminar_manda_primero_la_original_y_despues_la_censurada_con_los_botones(self):
        # Defecto: Telegram no admite botones en un grupo de fotos; sin dos mensajes no se podría
        # comparar ni contestar.
        self.mandar_a_censura()

        self.analizado()

        original, censurada = self.telegram.mensajes[-2:]
        self.assertEqual(original["foto"], str(self.tmp / "vista_original.jpg"))
        self.assertEqual(original["botones"], [])
        self.assertIn("Banda - Disco", original["texto"])
        self.assertEqual(censurada["foto"], str(self.tmp / "vista_censurada.jpg"))
        self.assertEqual(self.etiquetas(censurada), [self.ACEPTAR, self.VOLVER, self.ELIMINAR])
        self.assertIn("Banda - Disco", censurada["texto"])
        self.assertIn("intento 1", censurada["texto"])
        self.assertIn("pene", censurada["texto"])

    def test_la_pregunta_del_resultado_sobrevive_un_reinicio(self):
        # Defecto: perder la pregunta (y con ella el álbum en Censura/) en un reinicio.
        self.mandar_a_censura()
        pregunta = self.analizado()

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.assertEqual(len(self.preguntas()), 2)
        self.assertEqual(self.lanzador.lanzados("censurar"), [])
        self.telegram.apretar(pregunta, self.ACEPTAR)
        self.servicio.paso()

        self.assertEqual(
            self.lanzador.lanzados("aceptar_censura"), [["aceptar_censura", "--carpeta", self.en_censura()]]
        )

    def test_la_pregunta_del_resultado_no_frena_al_siguiente_album(self):
        # Defecto: dejar la aprobación de la censura sin contestar frenaba toda la cola.
        self.mandar_a_censura()
        self.album_en_cola("Banda - Siguiente")
        self.analizado()
        self.servicio.paso()

        # La normal del primer álbum, la adelantada (vacía) detrás de su pregunta y la que sigue a Censurar.
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 3)

    def test_volver_a_analizar_cierra_la_pregunta_y_pone_en_cola_el_intento_siguiente(self):
        # Defecto: repetir el mismo intento mira igual que antes y no encuentra nada nuevo.
        self.mandar_a_censura()
        pregunta = self.analizado()

        self.telegram.apretar(pregunta, self.VOLVER)
        self.servicio.paso()

        self.assertEqual(self.telegram.sin_botones[-1], self.telegram.mensajes.index(pregunta) + 1)
        self.assertEqual(
            self.lanzador.lanzados("censurar")[-1], ["censurar", "--carpeta", self.en_censura(), "--intento", "2"]
        )

    def test_sin_nada_que_tapar_lo_dice_con_el_intento_y_aceptar_deja_la_portada_como_esta(self):
        # Defecto: mandar la misma imagen dos veces sin decir que no se encontró nada.
        self.mandar_a_censura()

        pregunta = self.analizado(encontradas=[], nuevas=0, zonas=0, censurada=None)

        self.assertEqual(self.telegram.mensajes[-1], pregunta)
        self.assertEqual(self.etiquetas(pregunta), [self.ACEPTAR, self.VOLVER, self.ELIMINAR])
        self.assertIn("intento 1", pregunta["texto"])
        self.assertIn("no se encontró nada", pregunta["texto"])
        self.assertEqual(pregunta["foto"], str(self.tmp / "vista_original.jpg"))

    def test_con_pedazos_sin_leer_avisa_que_puede_quedar_algo_sin_tapar(self):
        # Defecto: con un pedazo que el modelo no contestó, la pregunta decía «no se encontró nada
        # que tapar» y el usuario aceptaba una portada que nadie había mirado entera.
        self.mandar_a_censura()

        vacia = self.analizado(intento=2, encontradas=[], nuevas=0, zonas=0, censurada=None, pedazos=4, sin_leer=1)
        self.assertIn("1 de 4 pedazos no se pudieron leer", vacia["texto"])
        self.assertNotIn("no se encontró nada que tapar", vacia["texto"])

        self.telegram.apretar(vacia, self.VOLVER)
        self.servicio.paso()
        tapada = self.analizado(intento=3, pedazos=10, sin_leer=3)
        self.assertIn("3 de 10 pedazos no se pudieron leer", tapada["texto"])

    def test_un_intento_sin_cajas_nuevas_dice_que_sigue_la_censura_de_los_anteriores(self):
        self.mandar_a_censura()
        pregunta = self.analizado(intento=2, encontradas=[], nuevas=0, zonas=2)

        self.assertIn("intento 2", pregunta["texto"])
        self.assertIn("anteriores", pregunta["texto"])

    def test_si_el_analisis_falla_dice_por_que_y_deja_volver_a_analizar_o_eliminar(self):
        # Defecto: un fallo silencioso deja el álbum en Censura/ sin que nadie sepa que hay que actuar.
        self.mandar_a_censura()
        self.lanzador.terminar(
            "censurar", {"ok": False, "motivo": "ollama_caido", "detalle": "Ollama no responde", "intento": 1,
                         "descargado": True}
        )
        self.servicio.paso()

        pregunta = self.ultima_pregunta()
        self.assertEqual(self.etiquetas(pregunta), [self.VOLVER, self.ELIMINAR])
        self.assertIn("Banda - Disco", pregunta["texto"])
        self.assertIn("Ollama no responde", pregunta["texto"])
        self.assertEqual(self.lanzador.lanzados("eliminar"), [])

        self.telegram.apretar(pregunta, self.VOLVER)
        self.servicio.paso()
        # Un intento que falló no cuenta: se repite el mismo, no se salta al siguiente.
        self.assertEqual(
            self.lanzador.lanzados("censurar")[-1], ["censurar", "--carpeta", self.en_censura(), "--intento", "1"]
        )

    def test_un_paso_cortado_por_tiempo_tambien_pregunta_en_vez_de_quedarse_callado(self):
        self.mandar_a_censura()
        self.lanzador.terminar("censurar", {"ok": False, "motivo": "tiempo_agotado", "log": "/x.log"})
        self.servicio.paso()

        self.assertEqual(self.etiquetas(self.ultima_pregunta()), [self.VOLVER, self.ELIMINAR])
        self.assertIn("tardó demasiado", self.ultima_pregunta()["texto"])

    def test_si_el_modelo_sigue_en_la_gpu_lo_avisa(self):
        # Defecto: callar que Qwen sigue ocupando 17 GB; el render siguiente falla por memoria.
        self.mandar_a_censura()

        self.analizado(descargado=False)

        aviso = next(m for m in self.telegram.mensajes if "GPU" in m["texto"])
        self.assertIn("Banda - Disco", aviso["texto"])

    # -- S6: Aceptar -------------------------------------------------------------

    def test_aceptar_aplica_la_censura_y_despues_renderiza_como_renderizar_y_subir(self):
        # Defecto: renderizar con la portada sin censurar (antes de que el paso la cambie).
        self.mandar_a_censura()
        pregunta = self.analizado()

        self.telegram.apretar(pregunta, self.ACEPTAR)
        self.servicio.paso()

        self.assertEqual(
            self.lanzador.lanzados("aceptar_censura"), [["aceptar_censura", "--carpeta", self.en_censura()]]
        )
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])

        self.aceptado_de_vuelta()

        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", "Banda - Disco"]])
        self.assertEqual(self.servicio.estado["aceptados"], ["Banda - Disco"])
        self.assertEqual(self.servicio.estado["censura"], {})

    def test_aceptar_en_modo_lista_suma_el_album_a_la_lista_sin_renderizar(self):
        # Defecto: renderizar enseguida en modo lista rompe lo que el usuario pidió: juntar y renderizar todo junto.
        escribir_en(self.telegram, "/crear_lista")
        self.mandar_a_censura()
        pregunta = self.analizado()
        self.telegram.apretar(pregunta, self.ACEPTAR)
        self.servicio.paso()

        self.aceptado_de_vuelta()

        self.assertEqual(self.servicio.estado["lista"], ["Banda - Disco"])
        self.assertEqual(self.servicio.estado["aceptados"], [])
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])

    def test_si_aceptar_no_puede_devolver_el_album_lo_dice_y_deja_reintentar_aceptar(self):
        # Defecto: el álbum quedaba en Censura/ sin pregunta abierta y nadie se enteraba; y sin
        # Aceptar en la pregunta del fallo, despejar la carpeta que estorbaba no alcanzaba: había
        # que volver a gastar la GPU o borrar el álbum.
        self.mandar_a_censura()
        pregunta = self.analizado()
        self.telegram.apretar(pregunta, self.ACEPTAR)
        self.servicio.paso()

        self.lanzador.terminar("aceptar_censura", {"ok": False, "motivo": "ya_existe", "album": "Banda - Disco"})
        self.servicio.paso()

        fallo = self.ultima_pregunta()
        self.assertEqual(self.etiquetas(fallo), [self.ACEPTAR, self.VOLVER, self.ELIMINAR])
        self.assertIn("ya hay una carpeta", fallo["texto"])
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])

        self.telegram.apretar(fallo, self.ACEPTAR)
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("aceptar_censura"), [["aceptar_censura", "--carpeta", self.en_censura()]] * 2
        )

    def test_si_falla_un_intento_despues_de_uno_que_salio_bien_deja_aceptar_ese(self):
        # Defecto: si el intento 2 fallaba, la censura del intento 1 seguía en disco pero ya no se
        # podía aceptar: quedaba borrar el álbum o volver a gastar la GPU.
        self.mandar_a_censura()
        self.telegram.apretar(self.analizado(), self.VOLVER)
        self.servicio.paso()
        self.lanzador.terminar(
            "censurar", {"ok": False, "motivo": "respuesta_invalida", "intento": 2, "descargado": True}
        )
        self.servicio.paso()

        fallo = self.ultima_pregunta()
        self.assertEqual(self.etiquetas(fallo), [self.ACEPTAR, self.VOLVER, self.ELIMINAR])
        self.telegram.apretar(fallo, self.VOLVER)
        self.servicio.paso()
        # Un intento que falló no cuenta: se repite el mismo.
        self.assertEqual(
            self.lanzador.lanzados("censurar")[-1], ["censurar", "--carpeta", self.en_censura(), "--intento", "2"]
        )

    # -- S7: Eliminar y Deshacer -------------------------------------------------

    def test_eliminar_manda_el_album_a_la_papelera_y_deshacer_lo_devuelve_a_su_origen(self):
        # Defecto: sin Deshacer, un toque de más pierde el álbum; y avisar «ya estaba publicado»
        # cuando fue por no poder censurarlo.
        self.mandar_a_censura()
        pregunta = self.analizado()

        self.telegram.apretar(pregunta, self.ELIMINAR)
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("eliminar"), [["eliminar", "--carpeta", self.en_censura()]])
        self.lanzador.terminar("eliminar", {"ok": True, "album": "Banda - Disco", "papelera": self.PAPELERA})
        self.servicio.paso()

        aviso = self.ultima_pregunta()
        self.assertIn("Borré Banda - Disco", aviso["texto"])
        self.assertNotIn("ya estaba publicado", aviso["texto"])
        self.assertEqual(self.etiquetas(aviso), ["↩️ Deshacer"])
        self.assertEqual(self.servicio.estado["censura"], {})

        self.telegram.apretar(aviso, "↩️ Deshacer")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("restaurar"), [["restaurar", "--papelera", self.PAPELERA]])

    def test_eliminar_desde_un_fallo_tambien_lleva_el_album_a_la_papelera(self):
        self.mandar_a_censura()
        self.lanzador.terminar("censurar", {"ok": False, "motivo": "respuesta_invalida", "intento": 1})
        self.servicio.paso()

        self.telegram.apretar(self.ultima_pregunta(), self.ELIMINAR)
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("eliminar"), [["eliminar", "--carpeta", self.en_censura()]])

    # -- S5: la GPU --------------------------------------------------------------

    def test_un_analisis_no_arranca_mientras_corre_un_render_de_otra_sesion(self):
        # Defecto: Qwen (17 GB) y el render pidiendo la GPU a la vez; el render falló así el 2026-11-03.
        _, pregunta = self.preguntar_antes_de_renderizar()
        self.telegram.apretar(pregunta, self.CENSURAR)
        self.servicio.paso()
        pa.render_en_curso.return_value = True
        self.lanzador.terminar("a_censura", {"ok": True, "album": "Banda - Disco", "carpeta": self.en_censura()})
        self.servicio.paso()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("censurar"), [])

        pa.render_en_curso.return_value = False
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("censurar")), 1)

    def test_un_analisis_espera_al_render_del_servicio_y_no_a_que_termine_la_lista(self):
        # Defecto: esperar a que termine toda la lista (horas) o arrancar en medio de un render.
        self.mandar_a_censura("Banda X - Censurado")
        pregunta = self.analizado("Banda X - Censurado")
        escribir_en(self.telegram, "/crear_lista")
        for nombre in ("Banda A - Uno", "Banda B - Dos"):
            _, p = self.preguntar_antes_de_renderizar(nombre)
            self.telegram.apretar(p, "➕ A la lista")
            self.servicio.paso()
        _, ultima = self.preguntar_antes_de_renderizar("Banda C - Tres")
        self.telegram.apretar(ultima, "▶️ Renderizar la lista (2)")
        self.servicio.paso()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", "Banda A - Uno"]])

        # «Volver a analizar» con el render de la lista corriendo: el análisis queda en cola.
        self.telegram.apretar(pregunta, self.VOLVER)
        self.servicio.paso()
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("censurar")), 1)

        # Cuando termina ESE render, el análisis entra antes que el render siguiente de la lista.
        carpeta = self.album_renderizado("Banda A - Uno")
        shutil.rmtree(self.cola / "Banda A - Uno")
        self.lanzador.terminar("renderizar", {"ok": True, "album": "Banda A - Uno", "carpeta": carpeta})
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("censurar")), 2)
        self.lanzador.terminar("verificar", self.verificado("Banda A - Uno"))
        self.servicio.paso()
        shutil.rmtree(carpeta)
        self.lanzador.terminar("subir", {"ok": True, "video_id": "V1", "titulo": "A", "carpeta_borrada": True})
        self.servicio.paso()
        # ...y el render siguiente espera a que el análisis termine.
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("renderizar")), 1)

        self.lanzador.terminar("censurar", self.resultado_del_analisis("Banda X - Censurado", 2))
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("renderizar"),
            [["renderizar", "--carpeta", "Banda A - Uno"], ["renderizar", "--carpeta", "Banda B - Dos"]],
        )

    def test_un_render_no_arranca_mientras_corre_un_analisis(self):
        # Defecto: apretar «Renderizar y subir» con el análisis en marcha lanzaba el render encima.
        self.mandar_a_censura()
        self.album_en_cola("Banda - Siguiente")
        self.servicio.paso()
        self.lanzador.terminar(
            "buscar",
            {"ok": True, "album": "Banda - Siguiente", "carpeta": str(self.cola / "Banda - Siguiente"),
             "portada": None, "captura_busqueda": None, "busqueda": None, "ya_publicados": []},
        )
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("censurar")), 1)

        self.telegram.apretar(self.ultima_pregunta(), "✅ Renderizar y subir")
        self.servicio.paso()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])

        self.analizado()
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", "Banda - Siguiente"]])

    def test_un_analisis_de_otra_sesion_tambien_frena_el_render(self):
        # Defecto: el servicio solo conocía sus propios análisis.
        _, pregunta = self.preguntar_antes_de_renderizar()
        pa.analisis_en_curso.return_value = True

        self.telegram.apretar(pregunta, "✅ Renderizar y subir")
        self.servicio.paso()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])

        pa.analisis_en_curso.return_value = False
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", "Banda - Disco"]])

    def test_un_analisis_de_otra_sesion_frena_el_analisis_en_cola(self):
        # Defecto: con un `censurar` de otra sesión corriendo, el servicio lanzaba otro sobre el
        # mismo modelo, y el primero en terminar lo descargaba de la GPU con el otro a mitad.
        pa.analisis_en_curso.return_value = True
        self.mandar_a_censura()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("censurar"), [])

        pa.analisis_en_curso.return_value = False
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("censurar"), [["censurar", "--carpeta", self.en_censura(), "--intento", "1"]]
        )

    def test_una_narracion_frena_el_render_hasta_que_termina(self):
        # Defecto: el servicio no sabía del modelo de voz de los videos por país (~8 GB) y
        # lanzaba el render encima.
        _, pregunta = self.preguntar_antes_de_renderizar()
        pa.narracion_en_curso.return_value = True

        self.telegram.apretar(pregunta, "✅ Renderizar y subir")
        self.servicio.paso()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])

        pa.narracion_en_curso.return_value = False
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", "Banda - Disco"]])

    def test_una_narracion_frena_el_analisis_en_cola(self):
        # Defecto: Qwen (~17 GB) cargado con el modelo de voz en la GPU.
        pa.narracion_en_curso.return_value = True
        self.mandar_a_censura()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("censurar"), [])

        pa.narracion_en_curso.return_value = False
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("censurar"), [["censurar", "--carpeta", self.en_censura(), "--intento", "1"]]
        )

    def test_si_el_render_se_topa_con_una_narracion_no_avisa_y_lo_relanza_al_terminar(self):
        # Defecto: avisar «No pude renderizar… reintento cada 30 min» por algo que se resuelve solo
        # cuando termina la narración.
        _, pregunta = self.preguntar_antes_de_renderizar()
        self.telegram.apretar(pregunta, "✅ Renderizar y subir")
        self.servicio.paso()
        avisos = len(self.telegram.mensajes)

        pa.narracion_en_curso.return_value = True
        self.lanzador.terminar("renderizar", {"ok": False, "motivo": "narracion_en_curso"})
        self.servicio.paso()
        self.assertEqual(len(self.telegram.mensajes), avisos)
        self.assertEqual(len(self.lanzador.lanzados("renderizar")), 1)

        pa.narracion_en_curso.return_value = False
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("renderizar")), 2)

    def test_si_el_analisis_se_topa_con_una_narracion_queda_en_cola_sin_avisar(self):
        # Defecto: preguntar «¿reintento?» por algo que se resuelve solo cuando termina la narración.
        self.mandar_a_censura()
        avisos = len(self.telegram.mensajes)

        self.lanzador.terminar("censurar", {"ok": False, "motivo": "narracion_en_curso"})
        self.servicio.paso()
        self.assertEqual(len(self.telegram.mensajes), avisos)
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("censurar")), 2)

    def test_si_el_paso_se_topa_con_un_render_el_analisis_queda_en_cola_sin_avisar(self):
        # Defecto: preguntar «¿reintento?» por algo que se resuelve solo cuando termine el render.
        self.mandar_a_censura()
        avisos = len(self.telegram.mensajes)

        self.lanzador.terminar("censurar", {"ok": False, "motivo": "render_en_curso"})
        self.servicio.paso()
        self.assertEqual(len(self.telegram.mensajes), avisos)
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("censurar")), 2)

    def test_sin_vram_para_el_modelo_el_analisis_espera_en_cola_y_avisa_una_sola_vez(self):
        # Defecto (2026-12-05): con otro programa en la GPU el modelo corría a medias en la CPU y
        # trababa la computadora; volver a lanzarlo en cada vuelta lo cargaría y descargaría sin parar.
        self.mandar_a_censura()
        avisos = len(self.telegram.mensajes)
        ocupada = {"ok": False, "motivo": "gpu_ocupada", "detalle": "15797 MiB libres", "album": "Banda - Disco"}

        self.lanzador.terminar("censurar", ocupada)
        self.servicio.paso()
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("censurar")), 1)
        self.assertEqual(len(self.telegram.mensajes), avisos + 1)
        self.assertIn("GPU", self.telegram.mensajes[-1]["texto"])

        self.ahora += sp.ESPERA_GPU_CENSURA_S
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("censurar")), 2)
        self.lanzador.terminar("censurar", ocupada)
        self.servicio.paso()
        self.assertEqual(len(self.telegram.mensajes), avisos + 1)

    def test_un_modelo_que_quedo_cargado_se_avisa_aunque_el_analisis_espere_la_gpu(self):
        # Defecto (revisión del 2026-12-05): el aviso de «sigue cargado» venía después de la salida
        # de gpu_ocupada, y el modelo quedaba en la GPU sin que nadie se enterara.
        self.mandar_a_censura()

        cargado = {"ok": False, "motivo": "gpu_ocupada", "detalle": "entró 84 %", "descargado": False}
        self.lanzador.terminar("censurar", cargado)
        self.servicio.paso()

        def avisos():
            return sum("sigue cargado en la GPU" in m["texto"] for m in self.telegram.mensajes)

        self.assertEqual(avisos(), 1)

        def reintento():
            self.ahora += sp.ESPERA_GPU_CENSURA_S
            self.servicio.paso()
            self.lanzador.terminar("censurar", cargado)
            self.servicio.paso()

        # Si la descarga sigue fallando en cada reintento, no avisa cada 5 minutos...
        reintento()
        self.assertEqual(avisos(), 1)
        # ...pero pasada la hora vuelve a avisar: el modelo sigue ahí.
        self.ahora += sp.AVISO_MODELO_CARGADO_S
        reintento()
        self.assertEqual(avisos(), 2)
        # Una descarga que sale bien cierra la racha: la falla siguiente avisa sin esperar la hora.
        self.ahora += sp.ESPERA_GPU_CENSURA_S
        self.servicio.paso()
        self.lanzador.terminar("censurar", {**cargado, "descargado": True})
        self.servicio.paso()
        reintento()
        self.assertEqual(avisos(), 3)

    def test_un_reinicio_a_mitad_del_analisis_lo_vuelve_a_lanzar(self):
        # Defecto: perder el análisis y dejar el álbum en Censura/ sin que nadie lo vuelva a mirar.
        self.mandar_a_censura()

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()

        self.assertEqual(
            self.lanzador.lanzados("censurar"), [["censurar", "--carpeta", self.en_censura(), "--intento", "1"]]
        )

    def test_un_reinicio_antes_de_apartar_o_de_aceptar_retoma_ese_paso(self):
        # Defecto: un reinicio entre el botón y el paso dejaba el álbum a medio camino, sin pregunta.
        carpeta, pregunta = self.preguntar_antes_de_renderizar()
        self.telegram.apretar(pregunta, self.CENSURAR)
        self.servicio.paso()
        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("a_censura"), [["a_censura", "--carpeta", carpeta]])
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("a_censura")), 1)

        self.lanzador.terminar("a_censura", {"ok": True, "album": "Banda - Disco", "carpeta": self.en_censura()})
        self.servicio.paso()
        pregunta = self.analizado()
        self.telegram.apretar(pregunta, self.ACEPTAR)
        self.servicio.paso()
        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("aceptar_censura"), [["aceptar_censura", "--carpeta", self.en_censura()]]
        )

    def test_un_reinicio_con_el_album_ya_en_la_papelera_manda_igual_el_aviso_con_deshacer(self):
        # Defecto: si el servicio se reiniciaba después de que `eliminar` movió el álbum y antes
        # de leer su resultado, el álbum quedaba 24 h en la papelera sin aviso ni ↩️ Deshacer.
        self.mandar_a_censura()
        self.telegram.apretar(self.analizado(), self.ELIMINAR)
        self.servicio.paso()
        entrada = self.tmp / "Papelera" / "20261113-120000-abc123"
        entrada.mkdir(parents=True)
        shutil.move(self.en_censura(), entrada / "Banda - Disco")

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()

        aviso = self.ultima_pregunta()
        self.assertIn("Borré Banda - Disco", aviso["texto"])
        self.assertEqual(self.etiquetas(aviso), ["↩️ Deshacer"])
        self.assertEqual(self.servicio.estado["censura"], {})
        self.assertEqual(self.lanzador.lanzados("eliminar"), [])
        self.telegram.apretar(aviso, "↩️ Deshacer")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("restaurar"), [["restaurar", "--papelera", str(entrada.resolve())]])


class TestAleatorio(BaseServicio):
    """/aleatorio prende y apaga la elección al azar del próximo álbum."""

    def test_aleatorio_se_prende_y_se_apaga_contesta_y_sobrevive_un_reinicio(self):
        escribir_en(self.telegram, "/aleatorio")
        self.servicio.paso()
        self.assertEqual(self.telegram.mensajes[-1]["texto"], "🔀 Aleatorio activado")

        self.servicio = self.nuevo_servicio()
        self.album_en_cola("Banda - Disco")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar", "--aleatorio"]])

        escribir_en(self.telegram, "/aleatorio@PublicarBot")
        self.servicio.paso()
        self.assertEqual(self.telegram.mensajes[-1]["texto"], "Aleatorio desactivado")
        self.lanzador.terminar("buscar", {"ok": False, "motivo": "sin_albumes", "ya_publicados": []})
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar", "--aleatorio"], ["buscar"]])

    def test_aleatorio_de_otro_usuario_u_otro_texto_no_cambia_nada(self):
        escribir_en(self.telegram, "/aleatorio", de=999)
        escribir_en(self.telegram, "hola")
        self.album_en_cola("Banda - Disco")
        self.servicio.paso()
        self.servicio.paso()

        self.assertEqual(self.telegram.mensajes, [])
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])


class TestCrearLista(BaseServicio):
    """/crear_lista: lo aprobado se guarda en una lista y ▶️ la renderiza y la sube entera."""

    def etiquetas(self, mensaje):
        return [etiqueta for etiqueta, _ in mensaje["botones"]]

    def en_lista(self, *nombres):
        """Prende el modo lista y suma cada álbum con ➕; no deja ninguna pregunta abierta."""
        escribir_en(self.telegram, "/crear_lista")
        for nombre in nombres:
            _, pregunta = self.preguntar_antes_de_renderizar(nombre)
            self.telegram.apretar(pregunta, "➕ A la lista")
            self.servicio.paso()

    def renderizar_y_subir(self, nombre, video_id, ok=True):
        """Simula render, chequeos y subida del álbum de la lista que se está renderizando."""
        carpeta = self.album_renderizado(nombre)
        shutil.rmtree(self.cola / nombre)
        self.lanzador.terminar("renderizar", {"ok": True, "album": nombre, "carpeta": carpeta})
        self.servicio.paso()
        self.lanzador.terminar("verificar", self.verificado(nombre, ok=ok))
        self.servicio.paso()
        if ok:
            shutil.rmtree(carpeta)
            self.lanzador.terminar(
                "subir", {"ok": True, "video_id": video_id, "titulo": nombre, "carpeta_borrada": True}
            )
            self.servicio.paso()

    def empezar_la_lista(self, *nombres):
        """Suma los álbumes a la lista y aprieta ▶️: se lanza el render del primero."""
        self.en_lista(*nombres)
        _, pregunta = self.preguntar_antes_de_renderizar("Banda Z - En pantalla")
        self.telegram.apretar(pregunta, f"▶️ Renderizar la lista ({len(nombres)})")
        self.servicio.paso()
        self.servicio.paso()

    def subiendo(self, nombre):
        """Render y chequeos del álbum que se está renderizando; deja su subida corriendo."""
        carpeta = self.album_renderizado(nombre)
        shutil.rmtree(self.cola / nombre)
        self.lanzador.terminar("renderizar", {"ok": True, "album": nombre, "carpeta": carpeta})
        self.servicio.paso()
        self.lanzador.terminar("verificar", self.verificado(nombre))
        self.servicio.paso()
        return carpeta

    def renderizado_por_adelantado(self, nombre):
        carpeta = self.album_renderizado(nombre)
        shutil.rmtree(self.cola / nombre)
        self.lanzador.terminar("renderizar", {"ok": True, "album": nombre, "carpeta": carpeta})
        self.servicio.paso()
        self.servicio.paso()
        return carpeta

    def test_mientras_sube_un_album_se_renderiza_el_siguiente_de_la_lista(self):
        # Defecto: la GPU quedaba quieta durante cada subida (de 2 a 10 min el 2026-11-12) y el
        # render siguiente arrancaba recién cuando la subida terminaba.
        self.empezar_la_lista("Banda A - Uno", "Banda B - Dos")

        carpeta = self.subiendo("Banda A - Uno")

        self.assertEqual(self.lanzador.lanzados("subir"), [["subir", "--carpeta", carpeta]])
        self.assertEqual(self.lanzador.lanzados("renderizar")[-1], ["renderizar", "--carpeta", "Banda B - Dos"])

    def test_el_adelantado_se_verifica_y_se_sube_recien_cuando_termina_la_subida(self):
        # Defecto: dos subidas a la vez se reparten la conexión y la cuota, y renderizar toda la
        # lista por adelantado llenaría el SSD de videos que esperan: se adelanta uno solo.
        self.empezar_la_lista("Banda A - Uno", "Banda B - Dos", "Banda C - Tres")
        carpeta_a = self.subiendo("Banda A - Uno")
        carpeta_b = self.renderizado_por_adelantado("Banda B - Dos")

        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertEqual(len(self.lanzador.lanzados("renderizar")), 2)

        shutil.rmtree(carpeta_a)
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "VID1", "titulo": "Banda A - Uno", "carpeta_borrada": True}
        )
        self.servicio.paso()
        self.lanzador.terminar("verificar", self.verificado("Banda B - Dos"))
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("verificar")[-1], ["verificar", "--carpeta", carpeta_b])
        # Sigue aceptado: se sube sin preguntar, y durante esa subida se adelanta el siguiente.
        self.assertEqual(self.lanzador.lanzados("subir")[-1], ["subir", "--carpeta", carpeta_b])
        self.assertEqual(self.lanzador.lanzados("renderizar")[-1], ["renderizar", "--carpeta", "Banda C - Tres"])

    def test_un_analisis_de_portada_frena_el_render_adelantado(self):
        # Defecto: render y Qwen juntos en la GPU; el 2026-11-03 un modelo de ollama hizo fallar
        # un render por falta de memoria.
        self.empezar_la_lista("Banda A - Uno", "Banda B - Dos")
        pa.analisis_en_curso.return_value = True

        self.subiendo("Banda A - Uno")
        self.servicio.paso()

        # La subida sigue corriendo: es el momento en que se adelantaría el render.
        self.assertEqual(len(self.lanzador.lanzados("subir")), 1)
        self.assertEqual(len(self.lanzador.lanzados("renderizar")), 1)
        pa.analisis_en_curso.return_value = False
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar")[-1], ["renderizar", "--carpeta", "Banda B - Dos"])

    def test_una_narracion_frena_el_render_adelantado(self):
        # Defecto: el render adelantado arrancaba encima del modelo de voz de los videos por país.
        self.empezar_la_lista("Banda A - Uno", "Banda B - Dos")
        pa.narracion_en_curso.return_value = True

        self.subiendo("Banda A - Uno")
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("subir")), 1)
        self.assertEqual(len(self.lanzador.lanzados("renderizar")), 1)
        pa.narracion_en_curso.return_value = False
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar")[-1], ["renderizar", "--carpeta", "Banda B - Dos"])

    def test_si_la_subida_termina_antes_el_adelantado_se_verifica_al_terminar_su_render(self):
        # Defecto: si el render adelantado terminaba después de la subida, nadie lo verificaba.
        self.empezar_la_lista("Banda A - Uno", "Banda B - Dos")
        carpeta_a = self.subiendo("Banda A - Uno")
        shutil.rmtree(carpeta_a)
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "VID1", "titulo": "Banda A - Uno", "carpeta_borrada": True}
        )
        self.servicio.paso()

        carpeta_b = self.album_renderizado("Banda B - Dos")
        shutil.rmtree(self.cola / "Banda B - Dos")
        self.lanzador.terminar("renderizar", {"ok": True, "album": "Banda B - Dos", "carpeta": carpeta_b})
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("verificar")[-1], ["verificar", "--carpeta", carpeta_b])
        self.lanzador.terminar("verificar", self.verificado("Banda B - Dos"))
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("subir")[-1], ["subir", "--carpeta", carpeta_b])

    def test_a_la_lista_guarda_el_album_sin_renderizar_y_pregunta_el_siguiente(self):
        # Defecto: sin esto, aprobar un álbum lo renderiza enseguida y el teléfono suena cada vez.
        self.en_lista("Banda A - Uno", "Banda B - Dos")
        _, pregunta = self.preguntar_antes_de_renderizar("Banda C - Tres")

        self.assertEqual(self.lanzador.lanzados("renderizar"), [])
        # La búsqueda normal salta la lista; la adelantada que sale con la pregunta, además, el álbum en pantalla.
        self.assertEqual(
            self.lanzador.lanzados("buscar")[-2:],
            [
                ["buscar", "--excluir=Banda A - Uno", "--excluir=Banda B - Dos"],
                ["buscar", "--excluir=Banda A - Uno", "--excluir=Banda B - Dos", "--excluir=Banda C - Tres"],
            ],
        )
        self.assertEqual(
            self.etiquetas(pregunta),
            ["➕ A la lista", "🔞 Censurar", "🗑 Eliminar (ya está publicado)", "▶️ Renderizar la lista (2)"],
        )

    def test_renderizar_la_lista_sube_todo_sin_preguntar_y_despues_vuelve_al_de_la_pantalla(self):
        self.en_lista("Banda A - Uno", "Banda B - Dos")
        _, pregunta = self.preguntar_antes_de_renderizar("Banda C - Tres")
        preguntas_antes = len([m for m in self.telegram.mensajes if m["botones"]])

        self.telegram.apretar(pregunta, "▶️ Renderizar la lista (2)")
        self.servicio.paso()
        self.servicio.paso()
        self.renderizar_y_subir("Banda A - Uno", "VID1")
        self.renderizar_y_subir("Banda B - Dos", "VID2")
        self.servicio.paso()

        self.assertEqual(
            self.lanzador.lanzados("renderizar"),
            [["renderizar", "--carpeta", "Banda A - Uno"], ["renderizar", "--carpeta", "Banda B - Dos"]],
        )
        self.assertEqual(len(self.lanzador.lanzados("subir")), 2)
        con_botones = [m for m in self.telegram.mensajes if m["botones"]]
        # Una sola pregunta después de ▶️: la del álbum que estaba en pantalla, ya sin la lista.
        self.assertEqual(len(con_botones), preguntas_antes + 1)
        self.assertIn("Banda C - Tres", con_botones[-1]["texto"])
        self.assertEqual(
            self.etiquetas(con_botones[-1]),
            ["✅ Renderizar y subir", "🔞 Censurar", "🗑 Eliminar (ya está publicado)"],
        )
        # Pasaron horas: la búsqueda vuelve a llegar antes de la pregunta.
        self.assertEqual(self.telegram.mensajes[-2]["foto"], str(self.tmp / "busqueda.png"))

    def test_un_chequeo_que_falla_pregunta_y_la_lista_sigue(self):
        # Defecto: la pregunta de un chequeo fallido frenaba el resto de la lista hasta contestarla.
        self.en_lista("Banda A - Uno", "Banda B - Dos")
        _, pregunta = self.preguntar_antes_de_renderizar("Banda C - Tres")
        self.telegram.apretar(pregunta, "▶️ Renderizar la lista (2)")
        self.servicio.paso()
        self.servicio.paso()

        self.renderizar_y_subir("Banda A - Uno", "VID1", ok=False)
        self.servicio.paso()

        self.assertIn("✅ Subir", self.etiquetas(self.ultima_pregunta()))
        self.assertEqual(
            self.lanzador.lanzados("renderizar")[-1], ["renderizar", "--carpeta", "Banda B - Dos"]
        )
        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertEqual(self.lanzador.lanzados("subir"), [])

    def test_al_terminar_la_lista_la_pregunta_del_chequeo_fallido_frena_lo_nuevo(self):
        # Defecto: con un aceptado ya movido a Error404, se preguntaba por el álbum siguiente
        # mientras la pregunta del chequeo fallido seguía abierta.
        self.en_lista("Banda A - Uno", "Banda B - Dos")
        _, pregunta = self.preguntar_antes_de_renderizar("Banda C - Tres")
        self.telegram.apretar(pregunta, "▶️ Renderizar la lista (2)")
        self.servicio.paso()
        self.servicio.paso()
        self.renderizar_y_subir("Banda A - Uno", "VID1", ok=False)
        fallida = self.ultima_pregunta()
        shutil.rmtree(self.cola / "Banda B - Dos")
        self.lanzador.terminar(
            "renderizar",
            {"ok": False, "motivo": "render_fallido", "album": "Banda B - Dos", "movido_a_error404": True},
        )
        self.servicio.paso()
        self.servicio.paso()

        self.assertIs(self.ultima_pregunta(), fallida)
        self.telegram.apretar(fallida, "❌ Rechazar")
        self.servicio.paso()
        self.servicio.paso()
        self.assertIn("Banda C - Tres", self.ultima_pregunta()["texto"])

    def test_una_subida_que_falla_por_otra_causa_frena_el_resto_de_la_lista(self):
        # Defecto: un fallo de subida que no es el límite dejaba seguir la lista (o la esperaba
        # como el límite), y cada álbum restante se renderizaba y subía sin que nadie decidiera.
        self.empezar_la_lista("Banda A - Uno", "Banda B - Dos", "Banda C - Tres")
        self.subiendo("Banda A - Uno")

        self.lanzador.terminar("subir", {"ok": False, "motivo": "sin_credenciales"})
        self.servicio.paso()
        self.renderizado_por_adelantado("Banda B - Dos")
        self.ahora += 2 * 3600
        self.servicio.paso()

        self.assertIn("¿Reintento?", self.ultima_pregunta()["texto"])
        self.assertEqual(
            self.lanzador.lanzados("renderizar"),
            [["renderizar", "--carpeta", "Banda A - Uno"], ["renderizar", "--carpeta", "Banda B - Dos"]],
        )
        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertEqual(len(self.lanzador.lanzados("subir")), 1)

    def test_un_album_bloqueado_por_su_genero_no_frena_el_resto_de_la_lista(self):
        # Defecto: sin tratarlo aparte, un álbum que sigue en Renderizando/ (no se pudo apartar)
        # caía en «¿Reintento?» y frenaba la lista hasta contestar, y reintentar no cambia el género.
        self.empezar_la_lista("Banda A - Uno", "Banda B - Dos")
        carpeta_a = self.subiendo("Banda A - Uno")
        carpeta_b = self.renderizado_por_adelantado("Banda B - Dos")
        preguntas = len([m for m in self.telegram.mensajes if m["botones"]])

        self.lanzador.terminar(
            "subir",
            {"ok": False, "motivo": "genero_bloqueado", "album": "Banda A - Uno", "genero": "Porngrind",
             "error": "[Errno 13] Permission denied"},
        )
        self.servicio.paso()
        self.lanzador.terminar("verificar", self.verificado("Banda B - Dos"))
        self.servicio.paso()

        self.assertEqual(len([m for m in self.telegram.mensajes if m["botones"]]), preguntas)
        self.assertEqual(
            self.lanzador.lanzados("subir"),
            [["subir", "--carpeta", carpeta_a], ["subir", "--carpeta", carpeta_b]],
        )

    def test_con_el_limite_del_canal_la_lista_espera_y_sigue_cuando_la_subida_entra(self):
        # Defecto: con el límite del canal, cada álbum restante se renderizaría y fallaría igual.
        # Solo queda el que se adelantó durante la subida: espera en Renderizando/ sin verificarse.
        # Defecto: la lista quedaba frenada hasta que alguien tocara «¿Reintento?».
        self.empezar_la_lista("Banda A - Uno", "Banda B - Dos", "Banda C - Tres")
        carpeta_a = self.subiendo("Banda A - Uno")

        self.lanzador.terminar("subir", {"ok": False, "motivo": "limite_canal"})
        self.servicio.paso()
        carpeta_b = self.renderizado_por_adelantado("Banda B - Dos")

        self.assertEqual(
            self.lanzador.lanzados("renderizar"),
            [["renderizar", "--carpeta", "Banda A - Uno"], ["renderizar", "--carpeta", "Banda B - Dos"]],
        )
        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertEqual(len(self.lanzador.lanzados("subir")), 1)
        # Sin subidas en el registro, el primer reintento es a la hora.
        self.ahora += 3600
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("subir")[-1], ["subir", "--carpeta", carpeta_a])
        shutil.rmtree(carpeta_a)
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "VID1", "titulo": "Banda A - Uno", "carpeta_borrada": True}
        )
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("verificar")[-1], ["verificar", "--carpeta", carpeta_b])

    def test_otro_album_que_choca_con_el_limite_no_reemplaza_la_espera(self):
        # Defecto: el «✅ Subir» de un chequeo fallido, tocado durante la espera, la pisaba y el
        # álbum que esperaba ya no se reintentaba.
        self.empezar_la_lista("Banda A - Uno", "Banda B - Dos")
        self.renderizar_y_subir("Banda A - Uno", "VID1", ok=False)
        fallida = self.ultima_pregunta()
        carpeta_b = self.subiendo("Banda B - Dos")
        self.lanzador.terminar("subir", {"ok": False, "motivo": "limite_canal"})
        self.servicio.paso()

        self.telegram.apretar(fallida, "✅ Subir")
        self.servicio.paso()
        carpeta_a = self.lanzador.lanzados("subir")[-1][2]
        self.lanzador.terminar("subir", {"ok": False, "motivo": "limite_canal"})
        self.servicio.paso()

        self.assertIn("Banda A - Uno", self.telegram.mensajes[-1]["texto"])
        self.ahora += 3600
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("subir")[-1], ["subir", "--carpeta", carpeta_b])
        # Cuando B entra, A se vuelve a ofrecer.
        shutil.rmtree(carpeta_b)
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "VID2", "titulo": "Banda B - Dos", "carpeta_borrada": True}
        )
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("verificar")[-1], ["verificar", "--carpeta", carpeta_a])

    def test_sin_mas_albumes_llega_solo_el_boton_de_renderizar(self):
        # Defecto: sin álbumes nuevos no había pregunta con ▶️ y buscar se relanzaba en cada vuelta.
        self.en_lista("Banda A - Uno")
        self.servicio.paso()
        self.lanzador.terminar("buscar", {"ok": False, "motivo": "sin_albumes", "ya_publicados": []})
        self.servicio.paso()
        self.servicio.paso()

        final = self.ultima_pregunta()
        self.assertEqual(self.etiquetas(final), ["▶️ Renderizar la lista (1)"])
        # La normal del inicio, la adelantada (vacía) detrás de Uno y la que busca tras el ➕: sin repetirse.
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 3)
        self.telegram.apretar(final, "▶️ Renderizar la lista (1)")
        self.servicio.paso()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", "Banda A - Uno"]])

    def test_crear_lista_otra_vez_no_borra_la_lista_y_dice_cuantos_hay(self):
        # Defecto: si funcionara como /aleatorio, volver a escribirlo tiraría lo ya elegido.
        self.en_lista("Banda A - Uno")
        self.preguntar_antes_de_renderizar("Banda C - Tres")
        escribir_en(self.telegram, "/crear-lista")
        self.servicio.paso()

        self.assertIn("1 álbum", [m for m in self.telegram.mensajes if not m["botones"]][-1]["texto"])
        self.assertIn("▶️ Renderizar la lista (1)", self.etiquetas(self.ultima_pregunta()))

    def test_la_pregunta_abierta_al_prender_el_modo_vuelve_con_los_botones_de_la_lista(self):
        # Defecto: la pregunta vieja seguía con "Renderizar y subir" y renderizaba al tocarla.
        _, vieja = self.preguntar_antes_de_renderizar("Banda A - Uno")
        escribir_en(self.telegram, "/crear_lista")
        self.servicio.paso()

        self.assertIn(self.telegram.mensajes.index(vieja) + 1, self.telegram.sin_botones)
        nueva = self.ultima_pregunta()
        self.assertIn("Banda A - Uno", nueva["texto"])
        self.assertEqual(self.etiquetas(nueva)[0], "➕ A la lista")

    def test_la_lista_y_el_modo_sobreviven_un_reinicio(self):
        self.en_lista("Banda A - Uno")
        self.servicio = self.nuevo_servicio()
        self.album_en_cola("Banda C - Tres")
        _, pregunta = self.preguntar_antes_de_renderizar("Banda C - Tres")

        self.assertIn(["buscar", "--excluir=Banda A - Uno"], self.lanzador.lanzados("buscar"))
        self.assertEqual(self.etiquetas(pregunta)[0], "➕ A la lista")


class TestPreguntaPopular(BaseServicio):
    """Un álbum de la banda más bajada en metal-tracker lo dice en la pregunta (alternancia de `buscar`)."""

    POPULAR = {"turno": "popular", "descargas_metal_tracker": 1234}
    LINEA = "🔥 Popular en metal-tracker: 1.234 descargas"
    # La pregunta de siempre, con la captura de la búsqueda aparte (sin enlace en el texto).
    DE_SIEMPRE = "Banda - Disco\n\n¿Ya está publicado? Si no, lo renderizo y lo subo."
    CLAVES_DE_SIEMPRE = {"tipo", "texto", "foto", "message_id", "carpeta", "previas", "album", "enlace"}

    def etiquetas(self, mensaje):
        return [etiqueta for etiqueta, _ in mensaje["botones"]]

    def pregunta_de_un_servicio_nuevo(self, numero, **extra):
        """La pregunta guardada de un servicio aparte cuyo `buscar` devolvió el álbum con `extra`."""
        telegram, lanzador = TelegramFalso(), LanzadorFalso()
        servicio = sp.Servicio(
            telegram, lanzador, estado_json=self.tmp / f"servicio{numero}.json", ahora=lambda: self.ahora
        )
        servicio.pausa_error_s = 0
        servicio.iniciar()
        if not (self.cola / "Banda - Disco").is_dir():
            self.album_en_cola("Banda - Disco")
        servicio.paso()
        lanzador.terminar(
            "buscar",
            {
                "ok": True,
                "album": "Banda - Disco",
                "carpeta": str(self.cola / "Banda - Disco"),
                "portada": str(self.tmp / "cover.jpg"),
                "captura_busqueda": str(self.tmp / "busqueda.png"),
                "busqueda": "Banda - Disco (Full Album)",
                "ya_publicados": [],
                "lista_negra_bandas": [],
                **extra,
            },
        )
        servicio.paso()
        (pregunta,) = servicio.estado["preguntas"].values()
        return pregunta

    def test_un_album_popular_muestra_una_linea_con_las_descargas(self):
        # Defecto: sin la línea, el usuario no sabe cuál de los dos turnos le tocó ni cuánto pesa la banda.
        _, pregunta = self.preguntar_antes_de_renderizar(**self.POPULAR)

        self.assertIn(self.LINEA, pregunta["texto"].split("\n"))
        self.assertEqual(pregunta["texto"].replace(f"\n{self.LINEA}", ""), self.DE_SIEMPRE)
        self.assertEqual(
            self.etiquetas(pregunta), ["✅ Renderizar y subir", "🔞 Censurar", "🗑 Eliminar (ya está publicado)"]
        )

    def test_las_descargas_llevan_punto_de_miles_y_singular_con_una(self):
        for descargas, texto in ((987, "987 descargas"), (1234567, "1.234.567 descargas"), (1, "1 descarga")):
            with self.subTest(descargas=descargas):
                pregunta = self.pregunta_de_un_servicio_nuevo(
                    descargas, turno="popular", descargas_metal_tracker=descargas
                )
                self.assertIn(f"🔥 Popular en metal-tracker: {texto}", pregunta["texto"].split("\n"))

    def test_las_demas_preguntas_quedan_como_siempre(self):
        # Defecto: la línea también sale en el turno del orden de hoy, en el modo aleatorio o sin
        # descargas, y el usuario ya no distingue qué turno le tocó.
        casos = {
            "modo aleatorio: sin turno": {"descargas_metal_tracker": None},
            "resultado de antes: sin los campos": {},
            "turno del orden de hoy": {"turno": "nuevo", "descargas_metal_tracker": None},
            "turno del orden de hoy con banda conocida": {"turno": "nuevo", "descargas_metal_tracker": 1234},
            "popular sin descargas": {"turno": "popular", "descargas_metal_tracker": None},
            "popular con cero descargas": {"turno": "popular", "descargas_metal_tracker": 0},
            "popular con descargas en texto": {"turno": "popular", "descargas_metal_tracker": "1234"},
        }
        for numero, (descripcion, extra) in enumerate(casos.items()):
            with self.subTest(descripcion):
                pregunta = self.pregunta_de_un_servicio_nuevo(numero, **extra)
                self.assertEqual(pregunta["texto"], self.DE_SIEMPRE)
                self.assertEqual(set(pregunta), self.CLAVES_DE_SIEMPRE)

    def test_la_linea_sigue_al_reenviar_la_pregunta_con_crear_lista_aun_tras_un_reinicio(self):
        # Defecto: `/crear_lista` rearma la pregunta con los campos guardados; si las descargas no se
        # guardaron, la pregunta vuelve sin la línea.
        self.preguntar_antes_de_renderizar(**self.POPULAR)
        self.servicio = self.nuevo_servicio()
        escribir_en(self.telegram, "/crear_lista")
        self.servicio.paso()

        nueva = self.ultima_pregunta()
        self.assertEqual(self.etiquetas(nueva)[0], "➕ A la lista")
        self.assertIn(self.LINEA, nueva["texto"].split("\n"))
        self.assertEqual(nueva["foto"], str(self.tmp / "cover.jpg"))

    def test_el_reenvio_de_una_pregunta_comun_no_agrega_la_linea(self):
        self.preguntar_antes_de_renderizar(turno="nuevo", descargas_metal_tracker=1234)
        escribir_en(self.telegram, "/crear_lista")
        self.servicio.paso()

        self.assertNotIn("Popular en metal-tracker", self.ultima_pregunta()["texto"])

    def test_la_linea_vuelve_con_el_album_que_estaba_en_pantalla_al_terminar_la_lista(self):
        # Defecto: al tocar ▶️ la pregunta del álbum en pantalla se guarda aparte y se rearma al
        # terminar la lista; sin las descargas en ese estado, vuelve sin la línea.
        escribir_en(self.telegram, "/crear_lista")
        for nombre in ("Banda A - Uno", "Banda B - Dos"):
            _, pregunta = self.preguntar_antes_de_renderizar(nombre)
            self.telegram.apretar(pregunta, "➕ A la lista")
            self.servicio.paso()
        _, pregunta = self.preguntar_antes_de_renderizar("Banda C - Tres", **self.POPULAR)
        self.assertIn(self.LINEA, pregunta["texto"].split("\n"))

        self.telegram.apretar(pregunta, "▶️ Renderizar la lista (2)")
        self.servicio.paso()
        self.servicio.paso()
        for nombre, video in (("Banda A - Uno", "VID1"), ("Banda B - Dos", "VID2")):
            carpeta = self.album_renderizado(nombre)
            shutil.rmtree(self.cola / nombre)
            self.lanzador.terminar("renderizar", {"ok": True, "album": nombre, "carpeta": carpeta})
            self.servicio.paso()
            self.lanzador.terminar("verificar", self.verificado(nombre))
            self.servicio.paso()
            shutil.rmtree(carpeta)
            self.lanzador.terminar(
                "subir", {"ok": True, "video_id": video, "titulo": nombre, "carpeta_borrada": True}
            )
            self.servicio.paso()
        self.servicio.paso()

        vuelta = self.ultima_pregunta()
        self.assertIn("Banda C - Tres", vuelta["texto"])
        self.assertEqual(self.etiquetas(vuelta)[0], "✅ Renderizar y subir")
        self.assertIn(self.LINEA, vuelta["texto"].split("\n"))


class TestLimiteDelCanal(BaseServicio):
    """YouTube deja subir una cantidad de videos por día: el servicio avisa una vez y reintenta solo.

    El 2026-11-14 el límite llegó a las 12:51, después de 102 subidas desde las 18:12 del día
    anterior. El servicio preguntaba «¿Reintento?», cada toque fallaba en 20 s (siete entre las
    13:28 y las 18:24) y la subida entró recién a las 24 h de la primera.
    """

    HORA = 3600
    T0 = 2_000_000_000.0

    def setUp(self):
        super().setUp()
        self.ahora = self.T0
        self.servicio = self.nuevo_servicio()
        self.servicio.estado["ultima_apelacion"] = self.ahora  # la corrida diaria no toca

    def subida_registrada(self, hace_s, origen="subir"):
        """Una fila del registro de publicados con la fecha de hace `hace_s` segundos."""
        fecha = datetime.fromtimestamp(self.ahora - hace_s).astimezone().isoformat(timespec="seconds")
        with open(pa.REGISTRO_PUBLICADOS, "a", encoding="utf-8") as archivo:
            archivo.write(f"banda {hace_s}|disco\tBanda {hace_s} - Disco\t{origen}\tV{hace_s}\t{fecha}\n")

    def subida_al_limite(self, nombre="Banda - Disco"):
        """Lleva un álbum hasta su subida y la hace chocar con el límite del canal."""
        carpeta, mensaje = self.pedir_aprobacion(nombre)
        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        self.lanzador.terminar("subir", {"ok": False, "motivo": "limite_canal"})
        self.servicio.paso()
        return carpeta, mensaje

    def hora(self, momento):
        return time.strftime("%H:%M", time.localtime(momento))

    def test_avisa_una_vez_y_reintenta_cuando_la_subida_mas_vieja_cumple_24_horas(self):
        # Defecto: preguntaba «¿Reintento?» en vez de esperar; o el reintento se calculaba con
        # otra subida que la más vieja de las últimas 24 h (o contaba filas que no son subidas).
        self.subida_registrada(30 * self.HORA)  # ya salió de las 24 h
        self.subida_registrada(20 * self.HORA)
        self.subida_registrada(10 * self.HORA)
        self.subida_registrada(self.HORA)
        self.subida_registrada(2 * self.HORA, origen="eliminar")  # no es una subida

        carpeta, mensaje = self.subida_al_limite()

        self.assertIs(self.ultima_pregunta(), mensaje)
        aviso = self.telegram.mensajes[-1]["texto"]
        libre = self.T0 + 4 * self.HORA + sp.MARGEN_LIMITE_S
        self.assertIn("3 en 24 h", aviso)
        self.assertIn(self.hora(libre), aviso)
        self.assertIn("Banda - Disco", aviso)
        self.ahora = libre - 1
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("subir")), 1)
        self.ahora = libre
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("subir"), [["subir", "--carpeta", carpeta]] * 2)

    def test_si_el_reintento_choca_otra_vez_prueba_cada_hora_sin_repetir_el_aviso(self):
        # Defecto: un aviso por cada reintento, o ningún reintento después del primero; y
        # después de entrar, la espera seguía y relanzaba la subida de una carpeta ya borrada.
        self.subida_registrada(20 * self.HORA)
        carpeta, _ = self.subida_al_limite()
        self.ahora += 4 * self.HORA + sp.MARGEN_LIMITE_S
        self.servicio.paso()
        mensajes = len(self.telegram.mensajes)

        self.lanzador.terminar("subir", {"ok": False, "motivo": "limite_canal"})
        self.servicio.paso()
        self.assertEqual(len(self.telegram.mensajes), mensajes)
        self.ahora += self.HORA - 1
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("subir")), 2)
        self.ahora += 1
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("subir")), 3)

        shutil.rmtree(carpeta)
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "VID1", "titulo": "Banda - Disco", "carpeta_borrada": True}
        )
        self.servicio.paso()
        self.ahora += 2 * self.HORA
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("subir")), 3)
        self.assertEqual(self.lanzador.lanzados("programar"), [["programar", "--video-id", "VID1", "--esperar"]])

    def test_la_espera_sobrevive_un_reinicio(self):
        # Defecto: con la espera solo en memoria, al reiniciar el álbum se verificaba y se
        # preguntaba otra vez, y nada lo reintentaba.
        self.subida_registrada(20 * self.HORA)
        carpeta, mensaje = self.subida_al_limite()

        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertIs(self.ultima_pregunta(), mensaje)
        self.ahora += 4 * self.HORA + sp.MARGEN_LIMITE_S
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("subir"), [["subir", "--carpeta", carpeta]] * 2)

    def test_un_album_que_ya_quedo_subido_no_se_vuelve_a_subir_al_reintentar(self):
        # Defecto: si el servicio se cortaba (un corte de luz) durante el reintento, al volver
        # encontraba la espera en disco y subía otra vez un video que YouTube ya tenía.
        carpeta, _ = self.subida_al_limite()
        self.ahora += self.HORA
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("subir")), 2)
        pa.guardar_pendientes(
            [{"video_id": "VID1", "titulo": "Banda - Disco", "album": "Banda - Disco", "subido_en": self.ahora}]
        )

        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.ahora += self.HORA
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("subir")), 2)
        self.assertEqual(self.lanzador.lanzados("programar"), [["programar", "--video-id", "VID1", "--esperar"]])
        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertTrue(Path(carpeta).is_dir())

    def test_si_el_reintento_falla_por_otra_causa_pregunta_y_no_reintenta_solo(self):
        # Defecto: la espera quedaba guardada con su hora ya pasada y el servicio relanzaba la
        # subida en cada vuelta mientras la pregunta «¿Reintento?» seguía abierta.
        carpeta, _ = self.subida_al_limite()
        self.ahora += self.HORA
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("subir")), 2)

        self.lanzador.terminar("subir", {"ok": False, "motivo": "sin_credenciales"})
        self.servicio.paso()
        self.ahora += 3 * self.HORA
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("subir")), 2)
        texto = self.ultima_pregunta()["texto"]
        self.assertIn("¿Reintento?", texto)
        self.assertIn(Path(carpeta).name, texto)


class TestGeneroBloqueado(BaseServicio):
    """`subir` se negó a subir un álbum de porngrind: un aviso, ninguna pregunta, y la cola sigue.

    El 2026-12-02 el canal recibió un primer strike de Pautas de la comunidad por un álbum de
    porngrind ("se prohíben los audios con contenido sexual explícito"). Reintentar no cambia el
    género, así que no se pregunta nada.
    """

    def subir_bloqueado(self, **extra):
        """Lleva un álbum hasta su subida y la hace terminar con `genero_bloqueado`."""
        carpeta, mensaje = self.pedir_aprobacion("Banda - Disco")
        self.album_en_cola("Banda - Siguiente")
        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        self.antes = len(self.telegram.mensajes)
        shutil.rmtree(carpeta)  # `subir` la apartó de Renderizando/
        resultado = {
            "ok": False, "motivo": "genero_bloqueado", "album": "Banda - Disco",
            "genero": "Goregrind/Porngrind", "destino": "/mnt/Render/Lista negra/Banda - Disco",
        }
        resultado.update(extra)
        self.lanzador.terminar("subir", resultado)
        self.servicio.paso()
        return carpeta

    def test_avisa_una_vez_con_el_album_el_genero_y_donde_quedo_la_carpeta_sin_preguntar(self):
        # Defecto: caía en «❌ No pude subir ...¿Reintento?» y volvía a mandar el álbum a subir.
        carpeta = self.subir_bloqueado()
        nuevos = self.telegram.mensajes[self.antes:]

        self.assertEqual(len(nuevos), 1, nuevos)
        aviso = nuevos[0]["texto"]
        for dato in (
            "Banda - Disco", "Goregrind/Porngrind", "porngrind está bloqueado", "2026-12-02",
            "/mnt/Render/Lista negra/Banda - Disco", "no la borré",
        ):
            self.assertIn(dato, aviso)
        self.assertEqual(nuevos[0]["botones"], [])
        # Sin pregunta ni reintento: sigue con el próximo álbum de la cola.
        self.servicio.paso()
        self.assertEqual(len([m for m in self.telegram.mensajes if m["botones"]]), 1)
        self.assertEqual(self.lanzador.lanzados("subir"), [["subir", "--carpeta", carpeta]])
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])

    def test_si_no_pudo_apartar_la_carpeta_lo_dice_y_no_la_vuelve_a_ofrecer(self):
        # Defecto: el álbum seguía en Renderizando/, se verificaba otra vez y se volvía a preguntar.
        carpeta, mensaje = self.pedir_aprobacion("Banda - Disco")
        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        self.lanzador.terminar(
            "subir",
            {"ok": False, "motivo": "genero_bloqueado", "album": "Banda - Disco",
             "genero": "Porngrind", "error": "[Errno 13] Permission denied"},
        )
        self.servicio.paso()
        self.servicio.paso()

        avisos = [m["texto"] for m in self.telegram.mensajes if "porngrind" in m["texto"]]
        self.assertEqual(len(avisos), 1, avisos)
        aviso = avisos[0]
        self.assertIn("Banda - Disco", aviso)
        self.assertIn("Porngrind", aviso)
        self.assertIn("Permission denied", aviso)
        self.assertIn("Renderizando/", aviso)
        self.assertEqual(len(self.lanzador.lanzados("verificar")), 1)
        self.assertEqual(len([m for m in self.telegram.mensajes if m["botones"]]), 1)


class TestReclamos(BaseServicio):
    def test_programado_manda_el_resumen(self):
        carpeta, mensaje = self.pedir_aprobacion()
        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        shutil.rmtree(carpeta)
        self.lanzador.terminar("subir", {"ok": True, "video_id": "VID1", "titulo": "T", "carpeta_borrada": True})
        self.servicio.paso()

        self.lanzador.terminar(
            "programar", {"ok": True, "video_id": "VID1", "resumen": "📅 T se publica el 02/11 10:00"}
        )
        self.servicio.paso()

        self.assertEqual(self.telegram.mensajes[-1]["texto"], "📅 T se publica el 02/11 10:00")

    def terminar_programar_con(self, monetizacion):
        self.servicio.lanzar_paso("programar", "--video-id", "VID1", "--esperar")
        self.lanzador.terminar(
            "programar",
            {
                "ok": True,
                "video_id": "VID1",
                "titulo": "Banda - Disco",
                "resumen": "✓ Banda - Disco\nSin reclamos: programado para 2026-11-02 18:00.",
                "monetizacion": monetizacion,
            },
        )
        self.servicio.paso()
        # El mismo paso puede avisar otras cosas (la cola de álbumes vacía).
        return [m["texto"] for m in self.telegram.mensajes if "Banda - Disco" in m["texto"]]

    def test_si_falla_la_monetizacion_avisa_con_el_link_de_studio_para_hacerlo_a_mano(self):
        textos = self.terminar_programar_con(
            {"estado": "fallo", "motivo": "cuestionario_ya_enviado", "captura": "/tmp/m.png"}
        )
        self.assertEqual(len(textos), 2, textos)
        self.assertIn("Sin reclamos: programado", textos[0])
        self.assertIn("Banda - Disco", textos[1])
        # Es irreversible: el aviso tiene que decir que el cuestionario ya salió.
        self.assertIn("ya envié el cuestionario", textos[1])
        self.assertIn("https://studio.youtube.com/video/VID1/monetization", textos[1])

    def test_monetizacion_activada_u_omitida_no_manda_aviso_aparte(self):
        for monetizacion in ({"estado": "activada"}, {"estado": "ya_activa"}, {"estado": "omitida"}):
            with self.subTest(monetizacion=monetizacion):
                self.telegram.mensajes.clear()
                self.assertEqual(len(self.terminar_programar_con(monetizacion)), 1)

    def test_reclamo_dudoso_pregunta_y_programa_con_la_respuesta(self):
        self.servicio.lanzar_paso("programar", "--video-id", "VID1", "--esperar")
        self.lanzador.terminar(
            "programar",
            {
                "ok": False,
                "motivo": "reclamo_desconocido",
                "video_id": "VID1",
                "titulo": "Banda - Disco",
                "detalle": "texto_no_reconocido",
                "captura_studio": str(self.tmp / "studio.png"),
            },
        )
        self.servicio.paso()
        pregunta = self.ultima_pregunta()

        self.telegram.apretar(pregunta, "Sí, tiene reclamo")
        self.servicio.paso()

        self.assertEqual(pregunta["foto"], str(self.tmp / "studio.png"))
        self.assertIn("studio.youtube.com/video/VID1/copyright", pregunta["texto"])
        self.assertEqual(
            self.lanzador.lanzados("programar")[-1],
            ["programar", "--video-id", "VID1", "--reclamo", "si"],
        )


class TestListaNegra(BaseServicio):
    """Un video con reclamo de un sello de la lista negra: aviso con botón para eliminarlo."""

    ELIMINAR = "🗑️ Eliminar video"
    CONSERVAR = "Conservar"

    def terminar_programar(self, en_lista_negra=("Believe Music, UMG",)):
        resultado = {
            "ok": True,
            "video_id": "VID1",
            "titulo": "Banda - Disco",
            "con_reclamo": True,
            "reclamantes": ["Believe Music", "Believe Music, UMG"],
            "captura_studio": str(self.tmp / "studio.png"),
            "monetizacion": {"estado": "omitida", "motivo": "con_reclamo"},
            "resumen": "⚠️ Banda - Disco\nTiene reclamo (Believe Music, UMG): programado para 2028-11-02 10:00.",
        }
        if en_lista_negra is not None:
            resultado["reclamantes_en_lista_negra"] = list(en_lista_negra)
        self.servicio.lanzar_paso("programar", "--video-id", "VID1", "--esperar")
        self.lanzador.terminar("programar", resultado)
        self.servicio.paso()

    def preguntas(self):
        return [m for m in self.telegram.mensajes if m["botones"]]

    def test_pregunta_con_el_video_el_reclamante_el_link_de_studio_y_la_captura(self):
        # Defecto: avisar sin decir qué video, quién reclama o dónde mirarlo, o sin los botones.
        self.terminar_programar()
        pregunta = self.ultima_pregunta()

        self.assertEqual(len(self.preguntas()), 1)
        self.assertIn("Banda - Disco", pregunta["texto"])
        self.assertIn("Believe Music, UMG", pregunta["texto"])
        self.assertIn("https://studio.youtube.com/video/VID1/claims", pregunta["texto"])
        self.assertEqual(pregunta["foto"], str(self.tmp / "studio.png"))
        self.assertEqual([etiqueta for etiqueta, _ in pregunta["botones"]], [self.CONSERVAR, self.ELIMINAR])

    def test_el_resumen_de_programado_sigue_llegando_antes_de_la_pregunta(self):
        # Comportamiento previo: el aviso de que el video quedó programado no se pierde.
        self.terminar_programar()
        mensajes = [m for m in self.telegram.mensajes if "Banda - Disco" in m["texto"]]
        self.assertEqual(len(mensajes), 2, mensajes)
        self.assertIn("programado para 2028-11-02", mensajes[0]["texto"])
        self.assertFalse(mensajes[0]["botones"])
        self.assertTrue(mensajes[1]["botones"])

    def test_eliminar_video_lanza_el_paso_que_lo_borra_y_avisa_que_se_borro(self):
        # Defecto: apretar el botón sin que se borre nada, o borrar sin decirle al usuario.
        self.terminar_programar()
        self.telegram.apretar(self.ultima_pregunta(), self.ELIMINAR)
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("eliminar_video"), [["eliminar_video", "--video-id", "VID1"]])

        self.lanzador.terminar("eliminar_video", {"ok": True, "video_id": "VID1", "titulo": "Banda - Disco"})
        self.servicio.paso()
        self.assertIn("Borré", self.telegram.mensajes[-1]["texto"])
        self.assertIn("Banda - Disco", self.telegram.mensajes[-1]["texto"])

    def test_si_no_se_pudo_borrar_el_aviso_dice_que_el_video_sigue_en_youtube(self):
        # Defecto: dar por borrado un video que YouTube no borró.
        self.terminar_programar()
        self.telegram.apretar(self.ultima_pregunta(), self.ELIMINAR)
        self.servicio.paso()
        self.lanzador.terminar("eliminar_video", {"ok": False, "motivo": "error_api", "video_id": "VID1"})
        self.servicio.paso()

        aviso = self.telegram.mensajes[-1]["texto"]
        self.assertIn("No pude borrar", aviso)
        self.assertIn("error_api", aviso)
        self.assertIn("https://studio.youtube.com/video/VID1/edit", aviso)

    def test_si_el_video_ya_no_existe_el_aviso_no_dice_que_sigue_en_youtube(self):
        # Defecto: decir «Sigue en YouTube» de un video que YouTube ya no tiene
        # (borrado a mano, o borrado en un intento cuya respuesta se perdió).
        self.terminar_programar()
        self.telegram.apretar(self.ultima_pregunta(), self.ELIMINAR)
        self.servicio.paso()
        self.lanzador.terminar("eliminar_video", {"ok": False, "motivo": "no_existe", "video_id": "VID1"})
        self.servicio.paso()

        aviso = self.telegram.mensajes[-1]["texto"]
        self.assertIn("VID1", aviso)
        self.assertIn("ya no está en YouTube", aviso)
        self.assertNotIn("Sigue en YouTube", aviso)

    def test_conservar_cierra_la_pregunta_y_un_boton_viejo_ya_no_borra(self):
        # Defecto: que «Conservar» deje la pregunta abierta y un toque posterior en
        # «Eliminar video» borre un video que el usuario decidió conservar.
        self.terminar_programar()
        pregunta = self.ultima_pregunta()

        self.telegram.apretar(pregunta, self.CONSERVAR)
        self.servicio.paso()
        self.telegram.apretar(pregunta, self.ELIMINAR)
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("eliminar_video"), [])
        self.assertEqual(self.servicio.estado["preguntas"], {})

    def test_el_boton_sigue_valiendo_tras_reiniciar_el_servicio(self):
        # Defecto: perder la pregunta (o el id del video) en un reinicio.
        self.terminar_programar()
        pregunta = self.ultima_pregunta()

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.assertEqual(len(self.preguntas()), 1)
        self.telegram.apretar(pregunta, self.ELIMINAR)
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("eliminar_video"), [["eliminar_video", "--video-id", "VID1"]])

    def test_un_video_con_reclamo_fuera_de_la_lista_negra_solo_recibe_la_pregunta_de_impugnar(self):
        # Sin coincidencia (también con el JSON de antes, que no traía el campo) no llega la
        # pregunta de la lista negra: llega una sola, la de impugnar o eliminar el video.
        for en_lista_negra in ([], None):
            with self.subTest(en_lista_negra=en_lista_negra):
                self.telegram.mensajes.clear()
                self.terminar_programar(en_lista_negra)
                botones = [[etiqueta for etiqueta, _ in pregunta["botones"]] for pregunta in self.preguntas()]
                self.assertEqual(botones, [["⚖️ Impugnar", "Conservar", self.ELIMINAR]])
                # El resumen de programado sigue llegando una sola vez.
                resumenes = [m for m in self.telegram.mensajes if "programado para" in m["texto"]]
                self.assertEqual(len(resumenes), 1, resumenes)
                self.lanzador.procesos.clear()


class TestCopiaRetirada(BaseServicio):
    ELIMINAR = "🗑️ Eliminar video"

    def terminar_programar(self, resultado):
        self.servicio.lanzar_paso("programar", "--video-id", "VID1", "--esperar")
        self.lanzador.terminar("programar", resultado)
        self.servicio.paso()

    def test_una_copia_retirada_avisa_por_que_y_solo_ofrece_eliminarla(self):
        # Defecto: el aviso genérico "rechazó o perdió", sin decir por qué ni ofrecer borrarlo; un
        # botón de más (no hay nada que conservar ni que reintentar); o un "Eliminar" que corre la
        # comprobación de siempre, que con este video dice "ya estaba borrado" sin borrar nada.
        self.terminar_programar({
            "ok": False,
            "motivo": "copia_retirada",
            "video_id": "VID1",
            "titulo": "🇩🇪 Naked Whipper - Chapel Defilement (2025)",
            "detalle": ["De: Naked Whipper Official", "Solicitud recibida: 2 feb 2025"],
            "captura_studio": str(self.tmp / "retiro.png"),
        })
        (pregunta,) = [m for m in self.telegram.mensajes if m["botones"]]
        self.assertEqual([etiqueta for etiqueta, _ in pregunta["botones"]], [self.ELIMINAR])
        texto = pregunta["texto"]
        self.assertIn("Naked Whipper - Chapel Defilement (2025)", texto)
        self.assertIn("No se puede publicar porque es copia de otro", texto)
        self.assertIn("De: Naked Whipper Official", texto)
        self.assertIn("https://studio.youtube.com/video/VID1/edit", texto)
        self.assertEqual(pregunta["foto"], str(self.tmp / "retiro.png"))
        self.assertFalse(any("rechazó o perdió" in m["texto"] for m in self.telegram.mensajes))

        self.telegram.apretar(pregunta, self.ELIMINAR)
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("eliminar_video"), [["eliminar_video", "--video-id", "VID1", "--retirado"]]
        )

    def copia_retirada(self, **extra):
        self.terminar_programar({
            "ok": False, "motivo": "copia_retirada", "video_id": "VID1",
            "titulo": "🇩🇪 Naked Whipper - Chapel Defilement (2025)", "detalle": [], "captura_studio": None, **extra,
        })
        (pregunta,) = [m for m in self.telegram.mensajes if m["botones"]]
        return pregunta

    def eliminar_y_terminar(self, resultado):
        """Aprieta Eliminar, deja que `eliminar_video` termine con `resultado` y devuelve el aviso."""
        self.telegram.apretar(self.ultima_pregunta(), self.ELIMINAR)
        self.servicio.paso()
        self.lanzador.terminar("eliminar_video", {"video_id": "VID1", "log": "/logs/eliminar.out", **resultado})
        self.servicio.paso()
        return self.telegram.mensajes[-1]["texto"]

    def test_el_aviso_de_borrado_nombra_el_album_y_no_el_id(self):
        # Defecto: con --retirado `eliminar_video` no consulta el video y devuelve el id como
        # título: el aviso decía «Borré el video "VID1"» en vez del nombre del álbum.
        self.copia_retirada()
        aviso = self.eliminar_y_terminar({"ok": True, "titulo": "VID1"})
        self.assertIn("🇩🇪 Naked Whipper - Chapel Defilement (2025)", aviso)
        self.assertNotIn("VID1", aviso)

    def test_una_pregunta_guardada_sin_titulo_borra_y_avisa_con_el_id_como_antes(self):
        # Comportamiento previo: una pregunta de antes del cambio no trae `titulo`.
        self.copia_retirada()
        for pregunta in self.servicio.estado["preguntas"].values():
            pregunta.pop("titulo", None)
        aviso = self.eliminar_y_terminar({"ok": True, "titulo": "VID1"})
        self.assertIn("Borré el video \"VID1\"", aviso)

    def test_un_404_al_borrar_dice_que_youtube_no_lo_encuentra_y_no_que_sigue(self):
        # Defecto: un 404 de videos.delete puede ser un video que ya no existía, pero el aviso
        # afirmaba «Sigue en YouTube». Cualquier otro error de la API conserva el aviso de siempre.
        self.copia_retirada()
        aviso = self.eliminar_y_terminar({"ok": False, "motivo": "no_encontrado"})
        self.assertIn("YouTube no encuentra el video VID1", aviso)
        self.assertIn("https://studio.youtube.com/video/VID1/edit", aviso)
        self.assertNotIn("Sigue en YouTube", aviso)

    def test_otro_error_de_la_api_al_borrar_sigue_diciendo_que_el_video_sigue_en_youtube(self):
        # Comportamiento previo: solo el 404 cambia; un 403 no borró nada y el video sigue.
        self.copia_retirada()
        aviso = self.eliminar_y_terminar({"ok": False, "motivo": "error_api"})
        self.assertIn("Sigue en YouTube", aviso)

    def test_el_aviso_solo_dice_que_el_album_esta_en_el_registro_si_quedo_anotado(self):
        # Defecto: sin entrada en pendientes (o sin álbum) `programar` no anota nada, pero el
        # aviso aseguraba que el álbum no se vuelve a renderizar ni a subir.
        for registrado in (True, False):
            with self.subTest(album_registrado=registrado):
                self.telegram.mensajes.clear()
                texto = self.copia_retirada(album_registrado=registrado)["texto"]
                self.assertIn("Ya no queda pendiente de programar", texto)
                self.assertEqual("registro de publicados" in texto, registrado)
                self.servicio.estado["preguntas"].clear()

    def test_un_video_que_ya_no_existe_avisa_una_sola_vez_y_no_se_reintenta(self):
        # Defecto: `inexistente` caía en «Reintento en 30 min» y el video volvía a programarse.
        self.terminar_programar(
            {"ok": False, "motivo": "inexistente", "video_id": "VID1", "titulo": "🇬🇧 Mithras - Disco (2002)"}
        )
        self.assertEqual([m for m in self.telegram.mensajes if m["botones"]], [])
        avisos = [m["texto"] for m in self.telegram.mensajes if "Mithras" in m["texto"]]
        self.assertEqual(len(avisos), 1, avisos)
        self.assertIn("ni en la API ni en Studio", avisos[0])
        self.assertIn("no vuelvo a avisar", avisos[0])
        self.assertEqual(self.servicio.reintentos, [])

    def test_un_video_que_no_existe_sigue_con_el_aviso_de_siempre(self):
        # Comportamiento previo: `no_existe` avisa una vez, sin pregunta.
        self.terminar_programar({"ok": False, "motivo": "no_existe", "status": {}, "video_id": "VID1"})
        self.assertEqual([m for m in self.telegram.mensajes if m["botones"]], [])
        avisos = [m["texto"] for m in self.telegram.mensajes if "VID1" in m["texto"]]
        self.assertEqual(avisos, ["❌ YouTube rechazó o perdió el video VID1 (no_existe)."])


class TestImpugnarDesdeTelegram(BaseServicio):
    """Un video con reclamo fuera de la lista negra: pregunta con botón para impugnarlo.

    Impugnar es una declaración legal a nombre del usuario: nada se impugna sin que apriete
    el «⚖️ Impugnar» de ese video.
    """

    IMPUGNAR = "⚖️ Impugnar"
    CONSERVAR = "Conservar"
    ELIMINAR = "🗑️ Eliminar video"
    ENLACE = "https://studio.youtube.com/video/VID1/claims"

    def terminar_programar(self, con_reclamo=True, en_lista_negra=(), reclamantes=("Believe Music", "UMG")):
        resultado = {
            "ok": True,
            "video_id": "VID1",
            "titulo": "Banda - Disco",
            "con_reclamo": con_reclamo,
            "reclamantes": list(reclamantes) if con_reclamo else [],
            "reclamantes_en_lista_negra": list(en_lista_negra),
            "captura_studio": str(self.tmp / "studio.png"),
            "monetizacion": {"estado": "omitida", "motivo": "con_reclamo"},
            "resumen": "⚠️ Banda - Disco\nTiene reclamo: programado para 2028-11-02 10:00.",
        }
        self.servicio.lanzar_paso("programar", "--video-id", "VID1", "--esperar")
        self.lanzador.terminar("programar", resultado)
        self.servicio.paso()

    def preguntas(self):
        return [m for m in self.telegram.mensajes if m["botones"]]

    def etiquetas(self, mensaje):
        return [etiqueta for etiqueta, _ in mensaje["botones"]]

    def lanzar_impugnar(self):
        self.terminar_programar()
        self.telegram.apretar(self.ultima_pregunta(), self.IMPUGNAR)
        self.servicio.paso()

    def test_pregunta_con_el_video_los_reclamantes_el_link_y_la_captura(self):
        # Defecto: preguntar sin decir qué video, quién reclama ni dónde mirarlo, sin
        # advertir que es una declaración con la licencia y la firma ya configuradas, o sin
        # la opción de borrar el video.
        self.terminar_programar()
        (pregunta,) = self.preguntas()
        self.assertEqual(self.etiquetas(pregunta), [self.IMPUGNAR, self.CONSERVAR, self.ELIMINAR])
        self.assertIn("Banda - Disco", pregunta["texto"])
        self.assertIn("Believe Music", pregunta["texto"])
        self.assertIn("UMG", pregunta["texto"])
        self.assertIn(self.ENLACE, pregunta["texto"])
        self.assertIn("Licencia", pregunta["texto"])
        self.assertEqual(pregunta["foto"], str(self.tmp / "studio.png"))

    def test_sin_reclamantes_conocidos_pregunta_igual_y_no_deja_una_lista_vacia(self):
        # Defecto: el usuario contestó «Sí, tiene reclamo» a mano y no hay nombres que mostrar;
        # no preguntar dejaría ese video sin la opción, y una lista vacía confunde.
        self.terminar_programar(reclamantes=())
        (pregunta,) = self.preguntas()
        self.assertIn("Banda - Disco", pregunta["texto"])
        self.assertNotIn("•", pregunta["texto"])
        self.assertIn(self.ENLACE, pregunta["texto"])

    def test_impugnar_lanza_el_paso_de_ese_video_y_nada_mas(self):
        # Defecto: apretar el botón sin que se impugne nada, o impugnar otro video o borrarlo.
        self.lanzar_impugnar()
        self.assertEqual(self.lanzador.lanzados("impugnar"), [["impugnar", "--video-id", "VID1"]])
        self.assertEqual(self.lanzador.lanzados("eliminar_video"), [])
        self.assertEqual(self.servicio.estado["preguntas"], {})

    def test_conservar_cierra_la_pregunta_sin_impugnar_ni_borrar(self):
        # Defecto: «Conservar» que impugna o borra, o una pregunta que queda abierta y un toque
        # posterior en «Impugnar» que manda la declaración igual.
        self.terminar_programar()
        pregunta = self.ultima_pregunta()
        self.telegram.apretar(pregunta, self.CONSERVAR)
        self.servicio.paso()
        self.telegram.apretar(pregunta, self.IMPUGNAR)
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("impugnar"), [])
        self.assertEqual(self.lanzador.lanzados("eliminar_video"), [])
        self.assertEqual(self.servicio.estado["preguntas"], {})

    def test_eliminar_video_borra_ese_video_y_un_impugnar_tardio_se_rechaza(self):
        # Defecto: que «Eliminar video» no borre nada, borre otro video o además impugne, o
        # que deje la pregunta abierta y un toque posterior en «Impugnar» envíe una
        # declaración legal sobre el video que el usuario decidió borrar.
        self.terminar_programar()
        pregunta = self.ultima_pregunta()

        self.telegram.apretar(pregunta, self.ELIMINAR)
        self.servicio.paso()
        self.telegram.apretar(pregunta, self.IMPUGNAR)
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("eliminar_video"), [["eliminar_video", "--video-id", "VID1"]])
        self.assertEqual(self.lanzador.lanzados("impugnar"), [])
        self.assertEqual(self.servicio.estado["preguntas"], {})
        self.assertIn("ya no está vigente", self.telegram.respuestas[-1])

    def test_impugnar_dos_veces_seguidas_lanza_un_solo_paso(self):
        # Defecto: un doble toque en el botón enviaría dos veces la misma declaración legal.
        self.terminar_programar()
        pregunta = self.ultima_pregunta()
        self.telegram.apretar(pregunta, self.IMPUGNAR)
        self.telegram.apretar(pregunta, self.IMPUGNAR)
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("impugnar"), [["impugnar", "--video-id", "VID1"]])

    def test_un_video_de_la_lista_negra_solo_pregunta_por_eliminarlo(self):
        # Defecto: sumar la pregunta de impugnar a la de la lista negra: el usuario ya decidió
        # que ese reclamante no se discute y se le pediría una segunda decisión.
        self.terminar_programar(en_lista_negra=("Believe Music",))
        (pregunta,) = self.preguntas()
        self.assertEqual(self.etiquetas(pregunta), ["Conservar", "🗑️ Eliminar video"])
        self.assertNotIn(self.IMPUGNAR, self.etiquetas(pregunta))

    def test_un_video_sin_reclamo_no_pregunta_nada(self):
        # Defecto: ofrecer impugnar un video sin reclamos.
        self.terminar_programar(con_reclamo=False)
        self.assertEqual(self.preguntas(), [])

    def test_la_pregunta_sigue_valiendo_tras_reiniciar_el_servicio(self):
        # Defecto: perder la pregunta (o el id del video) en un reinicio.
        self.terminar_programar()
        pregunta = self.ultima_pregunta()

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.assertEqual(len(self.preguntas()), 1)
        self.telegram.apretar(pregunta, self.IMPUGNAR)
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("impugnar"), [["impugnar", "--video-id", "VID1"]])

    def test_el_resumen_de_programado_sigue_llegando_antes_de_la_pregunta(self):
        # Comportamiento previo: el aviso de que el video quedó programado no se pierde.
        self.terminar_programar()
        mensajes = [m for m in self.telegram.mensajes if "programado para" in m["texto"]]
        self.assertEqual(len(mensajes), 1)
        self.assertFalse(mensajes[0]["botones"])
        self.assertLess(self.telegram.mensajes.index(mensajes[0]), self.telegram.mensajes.index(self.ultima_pregunta()))

    def terminar_impugnar(self, resultado):
        self.lanzar_impugnar()
        self.lanzador.terminar("impugnar", {"video_id": "VID1", "titulo": "Banda - Disco", **resultado})
        self.servicio.paso()
        return self.telegram.mensajes[-1]

    def test_informa_cuantos_reclamos_se_impugnaron(self):
        # Defecto: no decirle al usuario cómo salió, o no mostrar la captura de /claims.
        aviso = self.terminar_impugnar(
            {"ok": True, "reclamos": 5, "impugnados": 5, "fallos": [], "captura": str(self.tmp / "claims.png")}
        )
        self.assertIn("Impugné 5 de 5", aviso["texto"])
        self.assertIn("Banda - Disco", aviso["texto"])
        self.assertEqual(aviso["foto"], str(self.tmp / "claims.png"))
        self.assertFalse(aviso["botones"])

    def test_un_resultado_parcial_dice_cuantos_salieron_por_que_fallo_y_donde_terminar(self):
        # Defecto: dar por impugnado todo el video, o callar la causa y el link para terminar
        # a mano los reclamos que quedaron.
        aviso = self.terminar_impugnar(
            {
                "ok": False,
                "reclamos": 5,
                "impugnados": 4,
                "fallos": [{"motivo": "verificacion_de_identidad", "detalle": "2fa_no_completado (timeout)"}],
            }
        )
        self.assertIn("Impugné 4 de 5", aviso["texto"])
        self.assertIn("verific", aviso["texto"].lower())
        self.assertIn(self.ENLACE, aviso["texto"])

    def test_un_envio_no_confirmado_pide_revisar_studio(self):
        # Defecto: avisar «Impugné» cuando Studio no mostró el reclamo como impugnado.
        aviso = self.terminar_impugnar(
            {"ok": False, "reclamos": 2, "impugnados": 0, "fallos": [{"motivo": "no_confirmado", "detalle": "x"}]}
        )
        self.assertIn("Impugné 0 de 2", aviso["texto"])
        self.assertIn("no sé si salió", aviso["texto"])
        self.assertIn(self.ENLACE, aviso["texto"])
        self.assertFalse(aviso["botones"])  # solo la verificación ofrece la ventana

    def test_una_verificacion_de_identidad_ofrece_impugnar_con_ventana(self):
        # Defecto: el aviso decía que el servicio no puede pasar la verificación y el video
        # quedaba sin impugnar, sin forma de terminarlo desde Telegram.
        aviso = self.terminar_impugnar(
            {"ok": False, "reclamos": 3, "impugnados": 0, "log": "/logs/impugnar.out",
             "fallos": [{"motivo": "verificacion_de_identidad", "detalle": "2fa_no_completado (timeout)"}]}
        )
        self.assertEqual([etiqueta for etiqueta, _ in aviso["botones"]], ["🖥 Impugnar con ventana"])
        self.assertIn("Verifica que eres tú", aviso["texto"])
        self.assertIn(self.ENLACE, aviso["texto"])
        # Defecto: esta rama del aviso perdió la línea con el log del paso que traen los demás.
        self.assertIn("Log: /logs/impugnar.out", aviso["texto"])
        self.assertEqual(self.lanzador.lanzados("impugnar_con_ventana"), [])
        self.telegram.apretar(aviso, "🖥 Impugnar con ventana")
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("impugnar_con_ventana"), [["impugnar_con_ventana", "--video-id", "VID1"]]
        )

    def test_sin_reclamos_impugnables_dice_que_no_habia_nada_que_impugnar(self):
        # Defecto: reportar un fallo (o «Impugné 0 de 0») cuando simplemente no había nada.
        aviso = self.terminar_impugnar({"ok": False, "motivo": "sin_reclamos_impugnables", "reclamos": 0})
        self.assertIn("no tiene reclamos que se puedan impugnar", aviso["texto"])
        self.assertNotIn("Impugné", aviso["texto"])

    def test_un_fallo_antes_de_empezar_no_dice_que_se_impugno_algo(self):
        # Defecto: sin sesión de Studio (o sin respuesta del paso) no hay conteos: el aviso no
        # debe inventar «Impugné 0 de 0» y sí decir qué pasó y dónde revisar.
        for resultado, causa in (
            ({"ok": False, "motivo": "sin_sesion_en_studio"}, "sesión"),
            ({"ok": False, "motivo": "sin_respuesta", "codigo": -9, "log": "/tmp/x.out"}, "sin_respuesta"),
        ):
            with self.subTest(motivo=resultado["motivo"]):
                aviso = self.terminar_impugnar(resultado)
                self.assertIn("No pude impugnar", aviso["texto"])
                self.assertIn(causa, aviso["texto"])
                self.assertIn(self.ENLACE, aviso["texto"])
                self.assertNotIn("Impugné", aviso["texto"])
                self.lanzador.procesos.clear()
                self.telegram.mensajes.clear()


class TestPapelera(BaseServicio):
    HORA = sp.INTERVALO_PAPELERA_S

    def vaciar(self, resultado):
        self.ahora += self.HORA
        self.servicio.paso()
        self.lanzador.terminar("vaciar_papelera", resultado)
        self.servicio.paso()

    def test_vacia_la_papelera_una_vez_por_hora(self):
        # Defecto: lanzar `vaciar_papelera` en cada vuelta del ciclo, o nunca.
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("vaciar_papelera"), [])
        self.ahora = self.HORA
        self.servicio.paso()
        self.servicio.paso()  # sigue corriendo: no se lanza otra
        self.lanzador.terminar("vaciar_papelera", {"ok": True, "vaciadas": [], "fallos": []})
        self.ahora += self.HORA - 1
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("vaciar_papelera"), [["vaciar_papelera"]])
        self.ahora += 1
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("vaciar_papelera")), 2)

    def test_lo_que_se_vacio_pierde_el_boton_de_deshacer(self):
        # Defecto: el botón seguía ahí y, apretado, prometía devolver algo que ya no está.
        self.servicio.preguntar("deshacer", "🗑 Borré A", papelera="/Papelera/a", album="A")
        self.servicio.preguntar("deshacer", "🗑 Borré B", papelera="/Papelera/b", album="B")
        aviso_a, aviso_b = self.telegram.mensajes[-2:]

        self.vaciar({"ok": True, "vaciadas": ["/Papelera/a"], "fallos": []})
        self.telegram.apretar(aviso_a, "↩️ Deshacer")
        self.servicio.paso()

        self.assertEqual(self.telegram.sin_botones, [self.telegram.mensajes.index(aviso_a) + 1])
        self.assertEqual(self.telegram.respuestas, ["Esa pregunta ya no está vigente."])
        self.assertEqual(self.lanzador.lanzados("restaurar"), [])
        self.assertEqual([p["papelera"] for p in self.servicio.estado["preguntas"].values()], ["/Papelera/b"])

    def test_si_no_puede_vaciar_la_papelera_avisa_una_sola_vez(self):
        # Defecto: un fallo callado deja llenarse el disco; uno avisado cada hora llena el chat.
        fallo = {"ok": False, "vaciadas": [], "fallos": [{"papelera": "/Papelera/a", "error": "Permission denied"}]}

        self.vaciar(fallo)
        self.vaciar(fallo)

        avisos = [m["texto"] for m in self.telegram.mensajes if "No pude vaciar la papelera" in m["texto"]]
        self.assertEqual(len(avisos), 1)
        self.assertIn("/Papelera/a: Permission denied", avisos[0])


class TestVideosPropios(BaseServicio):
    """El servicio pregunta, de a uno, si sube un video propio terminado (lyric video o letra
    vieja) y, ya procesado por YouTube, lo manda a la papelera 24 h con ↩️ Deshacer."""

    HORA = 3600
    T0 = 2_000_000_000.0
    ARCHIVO = "/lyric/songs/anagnorisis/out/anagnorisis.mp4"
    OTRO = "/lyric/songs/a-una-ninfa/out/a-una-ninfa.mp4"
    TITULO = "Hollow Kingdom - Anagnorisis"
    PAPELERA = "/lyric/Papelera/20261201-100000-abc123"

    def setUp(self):
        super().setUp()
        pa.DIR_LYRIC_VIDEOS.mkdir()  # con la raíz presente, el servicio ofrece videos propios
        self.ahora = self.T0
        self.servicio = self.nuevo_servicio()
        self.servicio.estado["ultima_apelacion"] = self.ahora  # la corrida diaria no toca

    def candidato(self, archivo=None, titulo=None):
        return {
            "ok": True,
            "archivo": archivo or self.ARCHIVO,
            "titulo": titulo or self.TITULO,
            "descripcion": "Lyric Video — Hardcore — Honduras",
            "tamano": 1_509_494_261,
            "tipo": "lyric_video",
        }

    def preguntar_por_original(self, archivo=None, titulo=None):
        """Lleva la búsqueda del próximo video propio hasta su pregunta."""
        self.servicio.paso()
        self.lanzador.terminar("siguiente_original", self.candidato(archivo, titulo))
        self.servicio.paso()
        return self.ultima_pregunta()

    def apretar_subir(self, archivo=None):
        pregunta = self.preguntar_por_original(archivo)
        self.telegram.apretar(pregunta, "⬆️ Subir")
        self.servicio.paso()
        return pregunta

    def subido(self, video_id="VID1", archivo=None):
        """La subida terminó bien: queda lanzado `programar`."""
        self.lanzador.terminar(
            "subir_original", {"ok": True, "video_id": video_id, "titulo": self.TITULO, "archivo": archivo or self.ARCHIVO}
        )
        self.servicio.paso()

    def programado(self, video_id="VID1", **extra):
        self.lanzador.terminar(
            "programar",
            {"ok": True, "video_id": video_id, "titulo": self.TITULO, "resumen": f"✓ {self.TITULO}\nSin reclamos: publicado ahora.", **extra},
        )
        self.servicio.paso()

    def en_la_papelera(self, archivo=None):
        archivo = archivo or self.ARCHIVO
        self.lanzador.terminar(
            "papelera_original",
            {"ok": True, "album": Path(archivo).name, "papelera": self.PAPELERA, "original": True},
        )
        self.servicio.paso()

    def terminar_el_ultimo(self, comando, resultado):
        """Termina el último proceso lanzado de ese paso (el de un servicio que se reinició)."""
        [p for p in self.lanzador.procesos if p.argumentos[0] == comando][-1].salida = resultado

    def hasta_la_papelera(self):
        self.apretar_subir()
        self.subido()
        self.programado()
        self.en_la_papelera()

    # -- la pregunta ---------------------------------------------------------------

    def test_pregunta_por_un_video_propio_y_no_lo_sube_hasta_que_se_aprieta_subir(self):
        # Defecto: subir sin preguntar, o preguntar sin título ni tamaño para decidir.
        pregunta = self.preguntar_por_original()
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("siguiente_original"), [["siguiente_original"]])
        self.assertEqual([etiqueta for etiqueta, _ in pregunta["botones"]], ["⬆️ Subir", "🚫 No subir"])
        self.assertIn(self.TITULO, pregunta["texto"])
        self.assertIn("1.5 GB", pregunta["texto"])
        self.assertEqual(self.lanzador.lanzados("subir_original"), [])

    def test_sin_raiz_de_videos_propios_no_busca_ni_pregunta(self):
        # Defecto: lanzar un proceso en cada vuelta cuando no hay de dónde sacar videos
        # (el disco no está o la carpeta no existe).
        pa.DIR_LYRIC_VIDEOS.rmdir()

        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("siguiente_original"), [])

    def test_sin_videos_propios_espera_una_hora_antes_de_volver_a_mirar(self):
        # Defecto: lanzar `siguiente_original` en cada vuelta (cada 20 s) cuando ya no queda nada.
        self.servicio.paso()
        self.lanzador.terminar("siguiente_original", {"ok": False, "motivo": "sin_originales"})
        self.servicio.paso()
        self.ahora += self.HORA - 1
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("siguiente_original")), 1)

        self.ahora += 1
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("siguiente_original")), 2)

    def test_no_pregunta_por_otro_mientras_hay_uno_abierto_o_en_curso(self):
        # Defecto: dos preguntas o dos subidas de videos propios a la vez.
        self.preguntar_por_original()
        for _ in range(3):
            self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("siguiente_original")), 1)

        self.telegram.apretar(self.ultima_pregunta(), "⬆️ Subir")
        self.servicio.paso()
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("siguiente_original")), 1)
        self.assertEqual(len(self.lanzador.lanzados("subir_original")), 1)

    def test_no_subir_lo_deja_afuera_para_siempre_tambien_despues_de_un_reinicio(self):
        # Defecto: volver a preguntar por lo que se contestó «No subir», por ejemplo al reiniciar el servicio.
        pregunta = self.preguntar_por_original()

        self.telegram.apretar(pregunta, "🚫 No subir")
        self.servicio.paso()
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("subir_original"), [])
        self.assertEqual(
            self.lanzador.lanzados("siguiente_original")[-1], ["siguiente_original", f"--excluir={self.ARCHIVO}"]
        )

        self.servicio = self.nuevo_servicio()
        self.servicio.paso()

        self.assertEqual(
            self.lanzador.lanzados("siguiente_original")[-1], ["siguiente_original", f"--excluir={self.ARCHIVO}"]
        )
        self.assertEqual(self.lanzador.lanzados("subir_original"), [])

    # -- los álbumes siguen ----------------------------------------------------------

    def test_la_pregunta_de_un_video_propio_no_frena_el_flujo_de_albumes(self):
        # Defecto: con la pregunta sin contestar, el servicio dejaba de buscar y renderizar álbumes.
        self.preguntar_por_original()
        self.album_en_cola("Banda - Disco")

        carpeta, pregunta = self.preguntar_antes_de_renderizar("Banda - Disco")
        self.telegram.apretar(pregunta, "✅ Renderizar y subir")
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", "Banda - Disco"]])
        self.assertEqual([p["tipo"] for p in self.servicio.estado["preguntas"].values()], ["original"])

    def test_subir_un_video_propio_tampoco_frena_a_los_albumes(self):
        # Defecto: la subida de un video propio (horas) paraba el flujo de álbumes.
        self.apretar_subir()
        self.album_en_cola("Banda - Disco")

        _, pregunta = self.preguntar_antes_de_renderizar("Banda - Disco")

        self.assertIn("✅ Renderizar y subir", [etiqueta for etiqueta, _ in pregunta["botones"]])
        self.assertEqual(len(self.lanzador.lanzados("subir_original")), 1)

    # -- subir, programar, papelera --------------------------------------------------

    def test_subir_sube_programa_y_solo_con_el_video_procesado_lo_manda_a_la_papelera(self):
        # Defecto: mover el archivo antes de que YouTube termine de procesarlo deja sin copia
        # buena si el procesado falla; `programar` es quien espera ese momento.
        self.apretar_subir()
        self.assertEqual(self.lanzador.lanzados("subir_original"), [["subir_original", "--archivo", self.ARCHIVO]])
        self.assertEqual(self.lanzador.lanzados("programar"), [])

        self.subido()
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("programar"), [["programar", "--video-id", "VID1", "--esperar"]])
        self.assertEqual(self.lanzador.lanzados("papelera_original"), [])
        self.assertIn("Subido como privado", self.telegram.mensajes[-1]["texto"])

        self.programado()

        self.assertEqual(self.lanzador.lanzados("papelera_original"), [["papelera_original", "--archivo", self.ARCHIVO]])
        self.assertIn("Sin reclamos", self.telegram.mensajes[-1]["texto"])

    def test_con_el_video_en_la_papelera_avisa_con_deshacer_y_pregunta_por_el_siguiente(self):
        # Defecto: sin el botón no hay vuelta atrás; o quedarse esperando y no ofrecer más videos.
        self.hasta_la_papelera()

        aviso = self.ultima_pregunta()

        self.assertEqual([etiqueta for etiqueta, _ in aviso["botones"]], ["↩️ Deshacer"])
        self.assertIn("anagnorisis.mp4", aviso["texto"])
        self.assertIn("24 h", aviso["texto"])
        self.assertEqual(len(self.lanzador.lanzados("siguiente_original")), 2)
        self.assertIsNone(self.servicio.estado["original"])

    def test_deshacer_devuelve_el_video_y_no_promete_preguntar_otra_vez(self):
        # Defecto: decir «te lo vuelvo a preguntar» de un video que ya está en YouTube.
        self.hasta_la_papelera()

        self.telegram.apretar(self.ultima_pregunta(), "↩️ Deshacer")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("restaurar"), [["restaurar", "--papelera", self.PAPELERA]])
        self.lanzador.terminar(
            "restaurar", {"ok": True, "album": "anagnorisis.mp4", "carpeta": self.ARCHIVO, "original": True}
        )
        self.servicio.paso()

        texto = self.telegram.mensajes[-1]["texto"]
        self.assertIn("Volvió anagnorisis.mp4", texto)
        self.assertIn("ya está en YouTube", texto)
        self.assertNotIn("vuelvo a preguntar", texto)

    def test_si_programar_termina_sin_publicar_el_archivo_no_va_a_la_papelera(self):
        # Defecto: borrar (a las 24 h) el único ejemplar de un video que YouTube rechazó.
        self.apretar_subir()
        self.subido()

        self.lanzador.terminar("programar", {"ok": False, "motivo": "fallo", "video_id": "VID1"})
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("papelera_original"), [])
        self.assertIn("sigue en su lugar", self.telegram.mensajes[-1]["texto"])
        self.assertIsNone(self.servicio.estado["original"])

    def test_la_pregunta_de_reclamo_de_programar_sigue_y_la_papelera_espera_a_su_respuesta(self):
        # Defecto: cerrar el flujo en el primer `programar` que no sale ok, o no seguirlo cuando
        # la respuesta del usuario relanza `programar`.
        self.apretar_subir()
        self.subido()
        self.lanzador.terminar(
            "programar",
            {"ok": False, "motivo": "reclamo_desconocido", "detalle": "pagina_rara", "video_id": "VID1", "titulo": self.TITULO},
        )
        self.servicio.paso()
        pregunta = self.ultima_pregunta()
        self.assertEqual([etiqueta for etiqueta, _ in pregunta["botones"]], ["Sí, tiene reclamo", "No tiene"])
        self.assertEqual(self.lanzador.lanzados("papelera_original"), [])

        self.telegram.apretar(pregunta, "No tiene")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("programar")[-1], ["programar", "--video-id", "VID1", "--reclamo", "no"])
        self.programado()

        self.assertEqual(self.lanzador.lanzados("papelera_original"), [["papelera_original", "--archivo", self.ARCHIVO]])

    def test_un_video_con_reclamo_conserva_sus_preguntas_de_impugnar_y_va_a_la_papelera(self):
        # Defecto: la parte nueva se llevaba por delante las preguntas de reclamos de `programar`.
        self.apretar_subir()
        self.subido()

        self.programado(con_reclamo=True, reclamantes=["Sello X"], reclamantes_en_lista_negra=[])

        self.assertIn("impugnar", [p["tipo"] for p in self.servicio.estado["preguntas"].values()])
        self.assertEqual(self.lanzador.lanzados("papelera_original"), [["papelera_original", "--archivo", self.ARCHIVO]])

    def test_el_programar_de_un_album_no_manda_a_la_papelera_el_video_propio_en_curso(self):
        # Defecto: tomar cualquier `programar` terminado por el del video propio.
        self.apretar_subir()
        self.subido("VIDEO_PROPIO")

        self.servicio.lanzar_paso("programar", "--video-id", "VID_ALBUM", "--esperar")
        self.terminar_el_ultimo("programar", {"ok": True, "video_id": "VID_ALBUM", "resumen": "✓ Banda - Disco"})
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("papelera_original"), [])

    def programar_termina_sin_copia_en_youtube(self, motivo):
        pa.anotar_original_subido(self.ARCHIVO, "VID1", self.TITULO, huella={"tamano": 1, "modificado_ns": 1})
        self.apretar_subir()
        self.subido()
        self.lanzador.terminar("programar", {"ok": False, "motivo": motivo, "video_id": "VID1"})
        self.servicio.paso()

    def test_si_youtube_ya_no_tiene_el_video_propio_lo_vuelve_a_ofrecer(self):
        # Defecto: sin copia en YouTube, el archivo quedaba fuera de las preguntas para siempre.
        self.programar_termina_sin_copia_en_youtube("inexistente")

        self.assertTrue(pa.leer_originales_subidos()[self.ARCHIVO].get("reofrecer"))
        self.assertIn("Te lo vuelvo a ofrecer", self.telegram.mensajes[-1]["texto"])
        self.assertEqual(self.lanzador.lanzados("papelera_original"), [])

    def test_si_youtube_no_pudo_procesar_el_video_propio_lo_vuelve_a_ofrecer(self):
        self.programar_termina_sin_copia_en_youtube("fallo")

        self.assertTrue(pa.leer_originales_subidos()[self.ARCHIVO].get("reofrecer"))
        self.assertIn("Te lo vuelvo a ofrecer", self.telegram.mensajes[-1]["texto"])
        self.assertEqual(self.lanzador.lanzados("papelera_original"), [])

    def test_si_el_video_propio_cambio_desde_la_subida_dice_por_que_no_lo_aparta(self):
        # Defecto: el aviso decía el código crudo y no que el archivo es otro render.
        self.apretar_subir()
        self.subido()
        self.programado()

        self.lanzador.terminar("papelera_original", {"ok": False, "motivo": "archivo_cambiado"})
        self.servicio.paso()

        self.assertIn("cambió desde que lo subí", self.telegram.mensajes[-1]["texto"])

    def test_un_registro_de_originales_ilegible_no_rompe_la_cuenta_del_limite(self):
        # Defecto: el registro de los videos propios roto hacía caer el manejo del límite de los
        # álbumes, que antes no dependía de ese archivo.
        pa.ORIGINALES_JSON.write_text("{", encoding="utf-8")

        self.assertEqual(sp.subidas_recientes(datetime.now().astimezone()), [])

    def test_si_la_papelera_falla_avisa_donde_quedo_y_no_lo_vuelve_a_ofrecer(self):
        # Defecto: un fallo callado, o frenar para siempre las preguntas por videos propios.
        self.apretar_subir()
        self.subido()
        self.programado()

        self.lanzador.terminar("papelera_original", {"ok": False, "motivo": "archivo_no_existe"})
        self.servicio.paso()

        self.assertIn("No pude pasar anagnorisis.mp4 a la papelera", self.telegram.mensajes[-1]["texto"])
        self.assertIsNone(self.servicio.estado["original"])
        self.assertEqual(len(self.lanzador.lanzados("siguiente_original")), 2)

    def test_si_la_subida_falla_avisa_y_lo_vuelve_a_preguntar_mas_tarde_sin_reintentar_en_cada_vuelta(self):
        # Defecto: relanzar la subida en cada vuelta mientras falla (sin credenciales, sin red).
        self.apretar_subir()

        self.lanzador.terminar("subir_original", {"ok": False, "motivo": "sin_credenciales"})
        self.servicio.paso()
        for _ in range(3):
            self.servicio.paso()

        self.assertIn("No pude subir anagnorisis.mp4", self.telegram.mensajes[-1]["texto"])
        self.assertIn(sp.MOTIVOS_SUBIDA["sin_credenciales"], self.telegram.mensajes[-1]["texto"])
        self.assertEqual(len(self.lanzador.lanzados("subir_original")), 1)
        self.assertEqual(len(self.lanzador.lanzados("siguiente_original")), 1)
        self.ahora += sp.REINTENTO_S
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("siguiente_original")), 2)

    def test_si_no_puede_devolver_un_video_propio_dice_por_que(self):
        # Defecto: el aviso decía el código crudo, o hablaba de una «carpeta» siendo un archivo.
        self.hasta_la_papelera()

        for motivo, esperado in (
            ("ya_existe", "ya hay un archivo con ese nombre en su lugar"),
            ("carpeta_fuera_de_raiz", "su lugar de antes ya no es una carpeta mía"),
        ):
            self.telegram.apretar(self.ultima_pregunta(), "↩️ Deshacer")
            self.servicio.paso()
            self.lanzador.terminar(
                "restaurar", {"ok": False, "motivo": motivo, "album": "anagnorisis.mp4", "original": True}
            )
            self.servicio.paso()
            self.assertIn(esperado, self.telegram.mensajes[-1]["texto"], motivo)
            self.servicio.preguntar("deshacer", "🗑 Pasé anagnorisis.mp4", papelera=self.PAPELERA, album="a")

    # -- reinicio --------------------------------------------------------------------

    def test_un_reinicio_a_mitad_de_la_subida_la_relanza_y_no_duplica_programar(self):
        # Defecto: perder el video en curso (y con él las preguntas siguientes), o lanzar dos
        # `programar` del mismo video cuando la subida ya había quedado registrada.
        self.apretar_subir()
        pa.guardar_pendientes([{"video_id": "VID1", "titulo": self.TITULO, "album": None, "subido_en": "x"}])

        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("subir_original")), 2)
        # `iniciar` ya relanzó `programar` por el pendiente: el resultado de la subida no suma otro.
        self.terminar_el_ultimo(
            "subir_original", {"ok": True, "video_id": "VID1", "titulo": self.TITULO, "ya_subido": True}
        )
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("programar"), [["programar", "--video-id", "VID1", "--esperar"]])
        self.assertEqual(self.servicio.estado["original"]["paso"], "programar")

    def test_un_reinicio_con_programar_en_marcha_lo_manda_a_la_papelera_al_terminar(self):
        # Defecto: el servicio nuevo no sabía que ese video era propio y el archivo quedaba sin mover.
        self.apretar_subir()
        self.subido()
        pa.guardar_pendientes([{"video_id": "VID1", "titulo": self.TITULO, "album": None, "subido_en": "x"}])

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("programar"), [["programar", "--video-id", "VID1", "--esperar"]])
        self.programado()

        self.assertEqual(self.lanzador.lanzados("papelera_original"), [["papelera_original", "--archivo", self.ARCHIVO]])

    def test_un_reinicio_con_el_video_ya_programado_y_el_resultado_perdido_lo_manda_a_la_papelera(self):
        # Defecto: `programar` terminó y el servicio murió antes de leerlo: ya no hay pendiente
        # que relance nada y el flujo de videos propios quedaba trabado para siempre.
        self.apretar_subir()
        self.subido()
        pa.PROGRAMADOS_JSONL.write_text(
            '{"video_id": "VID1", "titulo": "x", "publica_en": "2026-12-01T10:00:00-06:00"}\n', encoding="utf-8"
        )

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("programar"), [])
        self.assertEqual(self.lanzador.lanzados("papelera_original"), [["papelera_original", "--archivo", self.ARCHIVO]])

    def test_un_reinicio_sin_rastro_del_video_no_lo_manda_a_la_papelera(self):
        # Defecto: apartar un archivo cuando no se sabe si YouTube llegó a tener el video.
        self.apretar_subir()
        self.subido()

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("papelera_original"), [])
        self.assertIn("sigue en su lugar", self.telegram.mensajes[-1]["texto"])
        self.assertIsNone(self.servicio.estado["original"])

    def test_un_reinicio_con_el_video_en_la_papelera_relanza_el_paso_para_dar_el_aviso(self):
        # Defecto: el video ya estaba apartado pero el aviso con ↩️ Deshacer nunca salía.
        self.apretar_subir()
        self.subido()
        self.programado()

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("papelera_original"), [["papelera_original", "--archivo", self.ARCHIVO]])

    # -- límite diario de subidas ------------------------------------------------------

    def subida_propia(self, hace_s, archivo="/lyric/songs/vieja/out/vieja.mp4"):
        """Un video propio que se subió hace `hace_s` segundos, anotado como lo hace `subir_original`."""
        pa.anotar_original_subido(
            archivo, f"P{hace_s}", "Vieja", subido_en=datetime.fromtimestamp(self.ahora - hace_s).astimezone()
        )

    def subida_de_album(self, hace_s):
        fecha = datetime.fromtimestamp(self.ahora - hace_s).astimezone().isoformat(timespec="seconds")
        with open(pa.REGISTRO_PUBLICADOS, "a", encoding="utf-8") as archivo:
            archivo.write(f"banda {hace_s}|disco\tBanda {hace_s} - Disco\tsubir\tV{hace_s}\t{fecha}\n")

    def album_al_limite(self, nombre="Banda - Disco"):
        carpeta, mensaje = self.pedir_aprobacion(nombre)
        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()
        self.lanzador.terminar("subir", {"ok": False, "motivo": "limite_canal"})
        self.servicio.paso()
        return carpeta

    def test_las_subidas_propias_cuentan_para_saber_cuando_se_libera_el_limite_diario(self):
        # Defecto: ignorar las subidas propias hace calcular el reintento con otra subida que la
        # más vieja de las últimas 24 h, y el reintento llega antes de tiempo (o tarde).
        self.subida_propia(20 * self.HORA)
        self.subida_de_album(10 * self.HORA)

        self.album_al_limite()

        aviso = self.telegram.mensajes[-1]["texto"]
        libre = self.T0 + 4 * self.HORA + sp.MARGEN_LIMITE_S
        self.assertIn("2 en 24 h", aviso)
        self.assertIn(time.strftime("%H:%M", time.localtime(libre)), aviso)

    def test_no_sube_un_video_propio_mientras_el_canal_esta_en_el_limite(self):
        # Defecto: la subida propia chocaría con el límite que el álbum ya encontró, y suma un
        # intento fallido más a las 24 h.
        self.subida_propia(20 * self.HORA)
        carpeta = self.album_al_limite()
        self.telegram.apretar(self.preguntar_por_original(), "⬆️ Subir")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("subir_original"), [])

        self.ahora += 4 * self.HORA + sp.MARGEN_LIMITE_S
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("subir")), 2)  # el reintento del álbum
        self.assertEqual(self.lanzador.lanzados("subir_original"), [])

        shutil.rmtree(carpeta)
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "VIDA", "titulo": "Banda - Disco", "carpeta_borrada": True}
        )
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("subir_original"), [["subir_original", "--archivo", self.ARCHIVO]])

    def test_si_la_subida_propia_choca_con_el_limite_espera_y_se_reintenta_sola(self):
        # Defecto: preguntar «¿Reintento?», relanzar en cada vuelta, o reintentar con `subir
        # --carpeta <archivo>`, el paso de los álbumes.
        self.subida_propia(20 * self.HORA)
        self.apretar_subir()
        self.lanzador.terminar("subir_original", {"ok": False, "motivo": "limite_canal"})
        self.servicio.paso()
        self.album_en_cola("Banda - Disco")
        self.servicio.paso()

        aviso = self.telegram.mensajes[-1]["texto"]
        libre = self.T0 + 4 * self.HORA + sp.MARGEN_LIMITE_S
        self.assertIn("límite de subidas", aviso)
        self.assertIn(self.TITULO, aviso)
        self.assertIn("1 en 24 h", aviso)
        self.assertIn(time.strftime("%H:%M", time.localtime(libre)), aviso)
        # Mientras espera, los álbumes tampoco suben: chocarían con el mismo límite.
        self.assertEqual(self.lanzador.lanzados("buscar"), [])

        self.servicio = self.nuevo_servicio()  # la espera sobrevive a un reinicio
        self.ahora = libre - 1
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("subir_original")), 1)
        self.ahora = libre
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("subir_original"), [["subir_original", "--archivo", self.ARCHIVO]] * 2
        )
        self.assertEqual(self.lanzador.lanzados("subir"), [])

        self.terminar_el_ultimo("subir_original", {"ok": True, "video_id": "VID1", "titulo": self.TITULO})
        self.servicio.paso()
        self.assertIsNone(self.servicio.estado["limite_canal"])
        self.assertEqual(self.lanzador.lanzados("programar"), [["programar", "--video-id", "VID1", "--esperar"]])
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 1)  # los álbumes siguen


class TestApelaciones(BaseServicio):
    DIA = sp.INTERVALO_APELACIONES_S

    def test_apela_una_vez_por_dia_y_lo_recuerda_tras_un_reinicio(self):
        # Defecto: lanzar `apelar` en cada vuelta del ciclo, o de nuevo tras cada reinicio.
        self.ahora = self.DIA
        self.servicio.paso()
        self.servicio.paso()  # sigue corriendo: no se lanza otro
        self.lanzador.terminar("apelar", {"ok": True, "videos": [], "fallos": []})
        self.servicio.paso()
        self.servicio = self.nuevo_servicio()
        self.ahora += self.DIA - 1
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("apelar")), 1)
        self.ahora += 1
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("apelar")), 2)

    def test_avisa_lo_que_mando_y_lo_que_no_pudo(self):
        # Defecto: un aviso que no dice qué video se apeló ni cuál quedó sin confirmar o falló.
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar(
            "apelar",
            {
                "ok": False,
                "log": "/logs/apelar.log",
                "videos": [
                    {"tipo": "edad", "video_id": "ID1", "titulo": "Banda - Uno", "estado": "enviado"},
                    {"tipo": "anuncios", "video_id": "ID2", "titulo": "Banda - Dos", "estado": "no_confirmado"},
                    {"tipo": "edad", "video_id": "ID3", "titulo": "Banda - Tres", "estado": "ya_apelado"},
                    {"tipo": "edad", "video_id": "ID5", "titulo": "Banda - Cinco", "estado": "revisar_a_mano"},
                ],
                "fallos": [
                    {"tipo": "anuncios", "video_id": "ID4", "titulo": "Banda - Cuatro",
                     "motivo": "formulario_no_disponible"},
                ],
            },
        )
        self.servicio.paso()
        texto = self.telegram.mensajes[-1]["texto"]
        self.assertIn("Banda - Uno (restricción de edad)", texto)
        self.assertIn("https://studio.youtube.com/video/ID1/edit", texto)
        self.assertIn("revísalo", texto.split("Banda - Dos")[0])
        self.assertIn("1 ya tenían una apelación", texto)
        a_mano = texto.split("a mano")[1]
        self.assertIn("Banda - Cinco (restricción de edad)", a_mano)
        self.assertIn("https://studio.youtube.com/video/ID5/edit", a_mano)
        self.assertIn("Banda - Cuatro: el formulario de Studio no se parece al esperado", texto)
        self.assertIn("/logs/apelar.log", texto)

    def test_avisa_las_apelaciones_que_youtube_resolvio(self):
        # Defecto: el resultado se anotaba pero el mensaje diario no lo decía (o no salía).
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar(
            "apelar",
            {
                "ok": False,
                "log": "/logs/apelar.log",
                "videos": [],
                "resultados": [
                    {"tipo": "edad", "video_id": "ID6", "titulo": "Banda - Seis", "resultado": "rechazada"},
                    {"tipo": "anuncios", "video_id": "ID7", "titulo": "Banda - Siete", "resultado": "aceptada"},
                ],
                "fallos": [
                    {"tipo": "edad", "video_id": "ID8", "titulo": "Banda - Ocho", "motivo": "dialogo_desconocido",
                     "revision": True},
                ],
            },
        )
        self.servicio.paso()
        texto = self.telegram.mensajes[-1]["texto"]
        rechazadas, resto = texto.split("Banda - Seis (restricción de edad)")
        self.assertIn("rechazó", rechazadas)
        self.assertIn("https://studio.youtube.com/video/ID6/edit", resto.split("Banda - Siete")[0])
        self.assertIn("aceptó", resto.split("Banda - Siete (anuncios limitados)")[0])
        self.assertNotIn("No pude apelar", texto)
        self.assertIn("No pude ver", texto.split("Banda - Ocho")[0])

    def test_tras_apelar_sigue_las_impugnaciones_y_avisa_lo_que_cambio(self):
        # Defecto: el seguimiento de las impugnaciones no se lanzaba, o lo que cambió no llegaba.
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar("apelar", {"ok": True, "videos": [], "fallos": []})
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("seguir_impugnaciones")), 1)
        en_revision = "Impugnación en proceso de revisión. Caduca dentro de 20 días."
        self.lanzador.terminar(
            "seguir_impugnaciones",
            {
                "ok": False,
                "log": "/logs/seguir.log",
                "cambios": [
                    {"video_id": "V1", "titulo": "Banda - Uno", "reclamo": "Canción B — Artista",
                     "antes": en_revision, "ahora": "El reclamante ha rechazado tu impugnación."},
                    {"video_id": "V1", "titulo": "Banda - Uno", "reclamo": "Canción C — Artista",
                     "antes": en_revision, "ahora": None},
                ],
                "fallos": [{"video_id": "V2", "titulo": "Banda - Dos", "motivo": "lista_de_reclamos_no_disponible"}],
            },
        )
        self.servicio.paso()
        texto = self.telegram.mensajes[-1]["texto"]
        uno, dos = texto.split("Banda - Dos")
        self.assertIn("Banda - Uno", uno)
        self.assertIn("El reclamante ha rechazado tu impugnación.", uno.split("Canción B — Artista")[1])
        self.assertIn("ya no está", uno.split("Canción C — Artista")[1])
        self.assertIn("https://studio.youtube.com/video/V1/claims", uno)
        self.assertIn("https://studio.youtube.com/video/V2/claims", dos)
        self.assertIn("/logs/seguir.log", texto)

    def test_un_seguimiento_sin_cambios_no_manda_ningun_mensaje(self):
        # Defecto: un mensaje diario vacío sobre las impugnaciones.
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar("apelar", {"ok": True, "videos": [], "fallos": []})
        self.servicio.paso()
        antes = len(self.telegram.mensajes)
        self.lanzador.terminar("seguir_impugnaciones", {"ok": True, "cambios": [], "fallos": []})
        self.servicio.paso()
        self.assertEqual(len(self.telegram.mensajes), antes)

    def terminar_seguimiento(self, **resultado):
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar("apelar", {"ok": True, "videos": [], "fallos": []})
        self.servicio.paso()
        self.lanzador.terminar("seguir_impugnaciones", {"ok": True, "cambios": [], "fallos": [], **resultado})
        self.servicio.paso()

    def test_un_video_liberado_se_vuelve_a_programar_sin_reclamo_y_sin_preguntar(self):
        # Defecto: un video que quedó sin reclamos sigue a dos años y sin ingresos, o se relanza
        # con la espera de una hora y otra revisión, o pide un botón que nadie pidió.
        self.terminar_seguimiento(liberados=[{"video_id": "V1", "titulo": "Banda - Uno"},
                                             {"video_id": "V2", "titulo": "Banda - Dos"}])
        self.assertEqual(self.lanzador.lanzados("programar"), [
            ["programar", "--video-id", "V1", "--reclamo", "no"],
            ["programar", "--video-id", "V2", "--reclamo", "no"],
        ])
        self.assertEqual([m for m in self.telegram.mensajes if m["botones"]], [])

    def test_una_impugnacion_rechazada_pregunta_y_solo_borra_con_eliminar(self):
        # Defecto: un rechazo sin pregunta o sin decir qué video, qué reclamo ni dónde mirarlo;
        # "Conservar" que borra; o un "Eliminar" sin la comprobación de siempre (--retirado).
        estado = "El reclamante ha rechazado tu impugnación."
        self.terminar_seguimiento(rechazados=[
            {"video_id": video_id, "titulo": titulo, "captura": str(self.tmp / f"{video_id}.png"),
             "reclamos": [{"reclamo": "Canción A — Artista", "estado": estado}]}
            for video_id, titulo in (("V1", "Banda - Uno"), ("V2", "Banda - Dos"))
        ])
        uno, dos = [m for m in self.telegram.mensajes if m["botones"]]
        self.assertIn("Banda - Uno", uno["texto"])
        self.assertIn(estado, uno["texto"].split("Canción A — Artista")[1])
        self.assertIn("https://studio.youtube.com/video/V1/claims", uno["texto"])
        self.assertEqual(uno["foto"], str(self.tmp / "V1.png"))
        self.assertEqual([etiqueta for etiqueta, _ in uno["botones"]], ["Conservar", "🗑️ Eliminar video"])
        self.assertEqual(self.lanzador.lanzados("programar"), [])

        self.telegram.apretar(uno, "Conservar")
        self.telegram.apretar(dos, "🗑️ Eliminar video")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("eliminar_video"), [["eliminar_video", "--video-id", "V2"]])

    def test_sin_nada_que_apelar_no_manda_ningun_mensaje(self):
        # Defecto: un mensaje diario vacío.
        self.ahora = self.DIA
        self.servicio.paso()
        antes = len(self.telegram.mensajes)
        self.lanzador.terminar("apelar", {"ok": True, "videos": [], "fallos": []})
        self.servicio.paso()
        self.assertEqual(len(self.telegram.mensajes), antes)

    def test_sin_sesion_en_studio_no_lanza_el_seguimiento_y_avisa_el_problema_una_vez(self):
        # Defecto: `seguir_impugnaciones` se lanzaba tras cada `apelar`, también cuando `apelar`
        # no tenía sesión: el segundo paso falla igual y el mismo problema llegaba dos veces.
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar(
            "apelar",
            {"ok": False, "motivo": "sin_sesion_en_studio", "videos": [], "fallos": [], "log": "/logs/apelar.log"},
        )
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("seguir_impugnaciones"), [])
        (aviso,) = [m for m in self.telegram.mensajes if sp.MOTIVOS_APELACION["sin_sesion_en_studio"] in m["texto"]]
        self.assertIn("Sigo mañana", aviso["texto"])


class TestAvisosPendientes(BaseServicio):
    """`apelar` y `seguir_impugnaciones` anotan su resultado antes de que el servicio lo avise:
    si Telegram rechaza el mensaje, el aviso tiene que llegar en un paso posterior."""

    DIA = sp.INTERVALO_APELACIONES_S
    APELACION = {
        "ok": True, "fallos": [],
        "videos": [{"tipo": "edad", "video_id": "ID1", "titulo": "Banda - Uno", "estado": "enviado"}],
    }
    SEGUIMIENTO = {
        "ok": True, "fallos": [],
        "cambios": [{"video_id": "V1", "titulo": "Banda - Dos", "reclamo": "Canción B — Artista",
                     "antes": "En revisión", "ahora": "El reclamante ha rechazado tu impugnación."}],
    }

    def telegram_que_rechaza(self, rechaza):
        """`mandar` lanza ErrorTelegram mientras `rechaza(texto)` sea verdadero."""
        def mandar(texto, botones=None, foto=None):
            if rechaza(texto):
                raise sp.ErrorTelegram("sendMessage: Bad Request")
            return TelegramFalso.mandar(self.telegram, texto, botones=botones, foto=foto)

        self.telegram.mandar = mandar

    def telegram_que_rechaza_una_vez(self, fragmento):
        """El primer mensaje que trae `fragmento` es rechazado; los demás pasan. Devuelve los
        rechazos que faltan: vacío cuando ya rechazó ese mensaje."""
        rechazos = [True]
        self.telegram_que_rechaza(lambda texto: fragmento in texto and bool(rechazos) and rechazos.pop())
        return rechazos

    def recibidos(self, fragmento):
        return [m["texto"] for m in self.telegram.mensajes if fragmento in m["texto"]]

    def test_el_aviso_de_la_apelacion_que_telegram_rechaza_llega_en_el_paso_siguiente_una_sola_vez(self):
        # Defecto: `avisar` traga el error de Telegram y el resultado ya quedó anotado en
        # apelaciones.json: el aviso no salía nunca.
        rechazos = self.telegram_que_rechaza_una_vez("Banda - Uno")
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar("apelar", self.APELACION)
        for _ in range(3):
            self.servicio.paso()
        self.assertEqual(rechazos, [])  # el primer envío sí fue rechazado
        self.assertEqual(len(self.recibidos("Banda - Uno")), 1)
        self.assertEqual(self.servicio.estado["avisos_pendientes"], [])

    def test_el_aviso_del_seguimiento_que_telegram_rechaza_llega_en_el_paso_siguiente_una_sola_vez(self):
        # Defecto: el mismo, con el resultado ya anotado en impugnaciones.json.
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar("apelar", {"ok": True, "videos": [], "fallos": []})
        self.servicio.paso()
        rechazos = self.telegram_que_rechaza_una_vez("Canción B")
        self.lanzador.terminar("seguir_impugnaciones", self.SEGUIMIENTO)
        for _ in range(3):
            self.servicio.paso()
        self.assertEqual(rechazos, [])  # el primer envío sí fue rechazado
        self.assertEqual(len(self.recibidos("Canción B")), 1)

    def test_el_aviso_que_no_salio_sobrevive_a_un_reinicio(self):
        # Defecto: la cola solo en memoria: reiniciar el servicio con el aviso sin enviar lo perdía.
        self.telegram_que_rechaza(lambda texto: "Banda - Uno" in texto)
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar("apelar", self.APELACION)
        self.servicio.paso()
        self.telegram_que_rechaza(lambda texto: False)
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.assertEqual(len(self.recibidos("Banda - Uno")), 1)

    def test_con_telegram_caido_el_aviso_espera_sin_gastar_intentos(self):
        # Defecto: contar como intento cada paso con Telegram sin responder; una caída larga
        # descartaba el aviso, que es justo cuando más hace falta que llegue después.
        self.telegram.falla = sp.ErrorTelegram("sin red")
        self.telegram_que_rechaza(lambda texto: True)
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar("apelar", self.APELACION)
        for _ in range(sp.INTENTOS_AVISO + 3):
            self.servicio.paso()
        self.telegram.falla = None
        self.telegram_que_rechaza(lambda texto: False)
        self.servicio.paso()
        self.assertEqual(len(self.recibidos("Banda - Uno")), 1)

    def test_un_aviso_que_telegram_rechaza_siempre_se_descarta_y_no_bloquea_los_demas(self):
        # Defecto: sin tope de intentos, un texto que Telegram nunca acepta quedaba primero de la
        # cola para siempre y los avisos de después no salían.
        self.telegram_que_rechaza(lambda texto: "Banda - Uno" in texto)
        self.ahora = self.DIA
        self.servicio.paso()
        self.lanzador.terminar("apelar", self.APELACION)
        self.servicio.paso()
        self.lanzador.terminar("seguir_impugnaciones", self.SEGUIMIENTO)
        for _ in range(sp.INTENTOS_AVISO + 1):
            self.servicio.paso()
        self.assertEqual(len(self.recibidos("Canción B")), 1)
        self.assertEqual(self.recibidos("Banda - Uno"), [])
        self.assertEqual(self.servicio.estado["avisos_pendientes"], [])


class TestProgramarFallido(BaseServicio):
    ARGUMENTOS = ["programar", "--video-id", "VID1", "--esperar"]
    REINTENTO = "⚠️ No pude programar VID1 (error_api). Reintento en 30 min."
    REINTENTO_NAVEGADOR = (
        '⚠️ No pude revisar los reclamos de "Banda - Disco" (falló el navegador). Reintento en 30 min.'
    )

    def setUp(self):
        super().setUp()
        self.ahora = 0.0
        self.servicio.reloj = lambda: self.ahora

    def fallar(self, motivo="error_api"):
        """Lanza `programar` si no hay uno corriendo y lo termina con un motivo no previsto."""
        if not any(p.salida is None for p in self.lanzador.procesos if p.argumentos[0] == "programar"):
            self.servicio.lanzar_paso(*self.ARGUMENTOS)
        self.lanzador.terminar("programar", {"ok": False, "motivo": motivo, "video_id": "VID1"})
        self.servicio.paso()

    def fallar_al_revisar_reclamos(self, detalle="error_navegador"):
        """Como `fallar`, pero con la revisión de reclamos de Studio sin poder saber (`reclamo_desconocido`)."""
        if not any(p.salida is None for p in self.lanzador.procesos if p.argumentos[0] == "programar"):
            self.servicio.lanzar_paso(*self.ARGUMENTOS)
        self.lanzador.terminar(
            "programar",
            {
                "ok": False,
                "motivo": "reclamo_desconocido",
                "detalle": detalle,
                "video_id": "VID1",
                "titulo": "Banda - Disco",
                "captura_studio": str(self.tmp / "studio.png"),
            },
        )
        self.servicio.paso()

    def esperar_reintento(self):
        self.ahora += sp.REINTENTO_S
        self.servicio.paso()

    def textos(self):
        return [m["texto"] for m in self.telegram.mensajes]

    def preguntas(self):
        return [m for m in self.telegram.mensajes if m["botones"]]

    def fallar_tres_veces(self):
        self.fallar()
        self.esperar_reintento()
        self.fallar()
        self.esperar_reintento()
        self.fallar()

    def test_cortes_por_tiempo_y_conexiones_caidas_cuentan_como_fallos(self):
        # Un corte por tiempo máximo, una conexión caída y un proceso que muere
        # sin respuesta son el mismo video sin programar: los tres suman.
        self.fallar("tiempo_agotado")
        self.esperar_reintento()
        self.fallar("sin_conexion")
        self.esperar_reintento()
        self.fallar("sin_respuesta")

        self.assertEqual(len(self.preguntas()), 1)
        self.assertIn("después de 3 intentos", self.preguntas()[0]["texto"])

    def test_tercer_fallo_pregunta_en_vez_de_reintentar_otra_vez(self):
        self.fallar()
        self.assertEqual(self.textos().count(self.REINTENTO), 1)
        self.assertEqual(len(self.lanzador.lanzados("programar")), 1)
        self.esperar_reintento()
        self.assertEqual(self.lanzador.lanzados("programar"), [self.ARGUMENTOS, self.ARGUMENTOS])
        self.fallar()
        self.assertEqual(self.textos().count(self.REINTENTO), 2)
        self.esperar_reintento()
        self.fallar()

        # El tercer fallo ya no avisa "Reintento en 30 min": pregunta una sola vez.
        self.assertEqual(self.textos().count(self.REINTENTO), 2)
        pregunta = self.ultima_pregunta()
        self.assertEqual(len(self.preguntas()), 1)
        self.assertIn("VID1", pregunta["texto"])
        self.assertIn("error_api", pregunta["texto"])
        self.assertIn("3 intentos", pregunta["texto"])
        self.assertIn("🔁 Reintentar", dict(pregunta["botones"]))
        # Y no vuelve a lanzar `programar` por su cuenta, por mucho que pase el tiempo.
        lanzados = len(self.lanzador.lanzados("programar"))
        self.ahora += 10 * sp.REINTENTO_S
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("programar")), lanzados)

    def test_boton_reintentar_relanza_programar_y_reinicia_la_cuenta(self):
        self.fallar_tres_veces()
        self.telegram.apretar(self.ultima_pregunta(), "🔁 Reintentar")
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("programar")[-1], self.ARGUMENTOS)
        self.assertEqual(len(self.lanzador.lanzados("programar")), 4)
        # La cuenta arrancó de cero: el próximo fallo es el primero, no vuelve a preguntar.
        self.fallar()
        self.assertEqual(self.textos().count(self.REINTENTO), 3)
        self.assertEqual(len(self.preguntas()), 1)

    def test_reintentar_repite_el_programar_que_fallo_con_la_respuesta_del_reclamo(self):
        # Si ya contestaste si tenía reclamo, el botón no vuelve a revisar Studio:
        # relanza el mismo programar que falló, con su --reclamo.
        self.ARGUMENTOS = ["programar", "--video-id", "VID1", "--reclamo", "si"]
        self.fallar_tres_veces()
        self.telegram.apretar(self.ultima_pregunta(), "🔁 Reintentar")
        self.servicio.paso()

        self.assertEqual(
            self.lanzador.lanzados("programar")[-1],
            ["programar", "--video-id", "VID1", "--reclamo", "si"],
        )

    def test_programar_exitoso_reinicia_la_cuenta(self):
        self.fallar()
        self.esperar_reintento()
        self.fallar()
        self.esperar_reintento()
        self.lanzador.terminar("programar", {"ok": True, "video_id": "VID1", "resumen": "📅 T se publica"})
        self.servicio.paso()

        # Dos fallos más de un video que ya se programó una vez no suman al tercero.
        self.fallar()
        self.esperar_reintento()
        self.fallar()

        self.assertEqual(self.preguntas(), [])

    def test_error_del_navegador_al_revisar_reclamos_reintenta_a_los_30_minutos_sin_preguntar(self):
        # Defecto: un fallo pasajero del navegador preguntaba "¿Tiene reclamo?" enseguida, en vez de
        # reintentar como los demás fallos de `programar`.
        self.fallar_al_revisar_reclamos()
        self.assertEqual(self.textos().count(self.REINTENTO_NAVEGADOR), 1)
        self.assertEqual(self.preguntas(), [])
        self.assertEqual(len(self.lanzador.lanzados("programar")), 1)

        self.esperar_reintento()
        # El mismo comando que falló, no uno distinto.
        self.assertEqual(self.lanzador.lanzados("programar"), [self.ARGUMENTOS, self.ARGUMENTOS])
        self.fallar_al_revisar_reclamos()
        self.assertEqual(self.textos().count(self.REINTENTO_NAVEGADOR), 2)
        self.assertEqual(self.preguntas(), [])

    def test_tercer_error_del_navegador_pregunta_el_reclamo_y_reinicia_la_cuenta(self):
        # Defecto: reintentar sin tope (nunca preguntar) o no reiniciar la cuenta al preguntar,
        # con lo que el próximo fallo preguntaría de nuevo sin dar los reintentos.
        self.fallar_al_revisar_reclamos()
        self.esperar_reintento()
        self.fallar_al_revisar_reclamos()
        self.esperar_reintento()
        self.fallar_al_revisar_reclamos()

        self.assertEqual(self.textos().count(self.REINTENTO_NAVEGADOR), 2)
        self.assertEqual(len(self.preguntas()), 1)
        pregunta = self.ultima_pregunta()
        self.assertIn('No pude saber si "Banda - Disco" tiene reclamo (error_navegador)', pregunta["texto"])
        self.assertIn("studio.youtube.com/video/VID1/copyright", pregunta["texto"])
        self.assertEqual(pregunta["foto"], str(self.tmp / "studio.png"))
        self.assertIn("Sí, tiene reclamo", dict(pregunta["botones"]))
        # No queda nada agendado: la respuesta del usuario decide.
        lanzados = len(self.lanzador.lanzados("programar"))
        self.ahora += 10 * sp.REINTENTO_S
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("programar")), lanzados)

        # Con la cuenta en cero, el próximo fallo vuelve a reintentar.
        self.fallar_al_revisar_reclamos()
        self.assertEqual(self.textos().count(self.REINTENTO_NAVEGADOR), 3)
        self.assertEqual(len(self.preguntas()), 1)

    def test_reclamo_desconocido_con_otro_detalle_pregunta_enseguida_sin_reintentar(self):
        # Defecto: reintentar todo `reclamo_desconocido`; una página que no se entiende no mejora
        # sola y el usuario tiene que contestar ya.
        self.fallar_al_revisar_reclamos("texto_no_reconocido")

        self.assertEqual(len(self.preguntas()), 1)
        self.assertIn("texto_no_reconocido", self.ultima_pregunta()["texto"])
        self.assertNotIn(self.REINTENTO_NAVEGADOR, self.textos())
        self.ahora += 10 * sp.REINTENTO_S
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("programar")), 1)

    def test_programar_exitoso_entre_errores_del_navegador_reinicia_la_cuenta(self):
        # Defecto: contar los errores del navegador aparte de `fallos_programar`: un éxito en medio
        # no los borraría y el segundo fallo seguido (no el tercero) ya preguntaría.
        self.fallar_al_revisar_reclamos()
        self.esperar_reintento()
        self.fallar_al_revisar_reclamos()
        self.esperar_reintento()
        self.lanzador.terminar("programar", {"ok": True, "video_id": "VID1", "resumen": "📅 T se publica"})
        self.servicio.paso()

        self.fallar_al_revisar_reclamos()
        self.assertEqual(self.textos().count(self.REINTENTO_NAVEGADOR), 3)
        self.assertEqual(self.preguntas(), [])

    def test_pregunta_abierta_no_frena_el_render_de_otros_albumes(self):
        self.fallar_tres_veces()
        self.assertEqual(len(self.preguntas()), 1)
        self.album_en_cola("Banda - Disco")
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])

    def test_reinicio_con_la_pregunta_abierta_no_relanza_programar(self):
        pa.guardar_pendientes([{"video_id": "VID1", "titulo": "T"}])
        self.fallar_tres_veces()
        pregunta = self.ultima_pregunta()

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("programar"), [])
        self.assertEqual(len(self.preguntas()), 1)
        # El botón del mensaje de antes del reinicio sigue valiendo.
        self.telegram.apretar(pregunta, "🔁 Reintentar")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("programar"), [self.ARGUMENTOS])


class TestReinicio(BaseServicio):
    def test_reinicio_retoma_la_pregunta_y_los_videos_sin_programar(self):
        carpeta, mensaje = self.pedir_aprobacion()
        pa.guardar_pendientes([{"video_id": "VID0", "titulo": "Viejo"}])

        self.lanzador = LanzadorFalso()
        self.servicio = self.nuevo_servicio()
        self.servicio.paso()
        self.telegram.apretar(mensaje, "✅ Subir")
        self.servicio.paso()

        self.assertEqual(len(self.telegram.mensajes), 2)
        self.assertEqual(self.lanzador.lanzados("verificar"), [])
        self.assertIn(["programar", "--video-id", "VID0", "--esperar"], self.lanzador.lanzados())
        self.assertIn(["subir", "--carpeta", carpeta], self.lanzador.lanzados())

    def test_album_que_dejo_otro_render_se_pregunta_sin_renderizar(self):
        carpeta = self.album_renderizado("Banda - Ya renderizado")
        self.album_en_cola("Banda - En cola")

        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados(), [["verificar", "--carpeta", carpeta]])

    def test_render_ajeno_en_curso_espera_sin_lanzar_otro(self):
        # El mp4 puede estar copiándose todavía: no se verifica hasta que termine.
        self.album_renderizado("Banda - Copiándose")
        self.album_en_cola("Banda - En cola")
        with mock.patch.object(pa, "render_en_curso", return_value=True):
            self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados(), [])


class TestTiempoMaximo(BaseServicio):
    """Un paso colgado no puede frenar el servicio para siempre.

    Los pasos son procesos reales (un guion de Python que duerme) y el reloj
    del servicio es falso, así nadie espera 30 minutos de verdad.
    """

    def setUp(self):
        super().setUp()
        parche = mock.patch.object(pa, "DIR_LOGS", self.tmp / "logs")
        parche.start()
        self.addCleanup(parche.stop)
        self.ahora = 1000.0
        self.servicio.reloj = lambda: self.ahora
        self.servicio.lanzar = self.lanzar_real
        self.guion = "import time; time.sleep(600)"

    def lanzar_real(self, argumentos):
        proceso = sp.Proceso(argumentos, comando=[sys.executable, "-c", self.guion])
        self.addCleanup(self.matar, proceso)
        return proceso

    @staticmethod
    def matar(proceso):
        try:
            os.killpg(proceso.popen.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proceso.popen.kill()
        proceso.popen.wait()

    def primera_linea(self, proceso):
        """Espera a que el guion avise que ya arrancó (instaló su señal, lanzó su hijo)."""
        limite = time.monotonic() + 10
        while time.monotonic() < limite:
            texto = proceso.salida.read_text(encoding="utf-8")
            if texto.strip():
                return texto.splitlines()[0]
            time.sleep(0.05)
        self.fail("el paso no escribió nada")

    @staticmethod
    def esta_vivo(pid):
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as archivo:
                return archivo.read().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    def correr(self, segundos):
        """Deja pasar `segundos` desde el lanzamiento y revisa las tareas."""
        self.ahora = 1000.0 + segundos
        self.servicio.revisar_tareas()

    def paso_lanzado(self, *argumentos):
        self.servicio.lanzar_paso(*argumentos)
        return self.servicio.tareas[-1][1]

    def test_verificar_colgado_se_corta_y_avisa_sin_ofrecer_subir(self):
        carpeta = self.album_renderizado("Banda - Disco")
        proceso = self.paso_lanzado("verificar", "--carpeta", carpeta)
        limite = sp.limite_del_paso("verificar")

        self.correr(limite - 1)
        self.assertIsNone(proceso.popen.poll())
        self.assertEqual(self.telegram.mensajes, [])

        self.correr(limite + 1)
        self.assertIsNotNone(proceso.popen.poll())
        self.assertEqual(self.servicio.tareas, [])
        self.assertEqual(len(self.telegram.mensajes), 1)
        aviso = self.telegram.mensajes[0]
        self.assertEqual(aviso["botones"], [])  # no "¿Lo subo?" de un álbum sin verificar
        self.assertIn("Banda - Disco", aviso["texto"])
        self.assertIn(str(proceso.salida), aviso["texto"])

    def test_buscar_colgado_se_corta_avisa_y_se_reintenta_al_pasar_la_pausa(self):
        self.album_en_cola("Banda - Disco")
        proceso = self.paso_lanzado("buscar")

        self.correr(sp.limite_del_paso("buscar") + 1)
        self.assertIsNotNone(proceso.popen.poll())
        self.assertEqual(self.servicio.tareas, [])
        aviso = self.telegram.mensajes[-1]
        self.assertEqual(aviso["botones"], [])
        self.assertIn("No pude buscar el próximo álbum", aviso["texto"])

        self.servicio.lanzar = self.lanzador
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("buscar"), [])
        self.ahora += sp.REINTENTO_S + 1
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])

    def test_verificar_cortado_se_reintenta_al_pasar_la_pausa(self):
        carpeta = self.album_renderizado("Banda - Disco")
        self.servicio.lanzar = self.lanzador
        argumentos = ("verificar", "--carpeta", carpeta)
        self.servicio.tras_verificar(
            {"ok": False, "motivo": "tiempo_agotado", "log": "paso.out"}, argumentos
        )

        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("verificar"), [])

        self.ahora += sp.REINTENTO_S + 1
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("verificar"), [list(argumentos)])

    def test_programar_aguanta_mas_que_un_paso_corto_y_se_corta_al_pasar_el_suyo(self):
        proceso = self.paso_lanzado("programar", "--video-id", "VID1", "--esperar")

        self.correr(sp.limite_del_paso("verificar") + 1)
        self.assertIsNone(proceso.popen.poll())
        self.assertEqual(self.telegram.mensajes, [])

        self.correr(sp.limite_del_paso("programar") + 1)
        self.assertIsNotNone(proceso.popen.poll())
        self.assertIn("VID1", self.telegram.mensajes[0]["texto"])

        self.servicio.lanzar = self.lanzador
        self.ahora += sp.REINTENTO_S + 1
        self.servicio.revisar_reintentos()
        self.assertEqual(
            self.lanzador.lanzados("programar"), [["programar", "--video-id", "VID1", "--esperar"]]
        )

    def test_siguiente_original_colgado_se_corta_y_se_vuelve_a_buscar_pasada_la_pausa(self):
        # Defecto: una búsqueda de videos propios colgada (un disco que no responde) frenaba para
        # siempre las preguntas por videos propios, o se relanzaba en cada vuelta.
        pa.DIR_LYRIC_VIDEOS.mkdir()
        proceso = self.paso_lanzado("siguiente_original")

        self.correr(sp.limite_del_paso("siguiente_original") + 1)

        self.assertIsNotNone(proceso.popen.poll())
        self.assertEqual(self.servicio.tareas, [])
        self.assertIn("No pude buscar un video tuyo", self.telegram.mensajes[-1]["texto"])
        self.servicio.lanzar = self.lanzador
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("siguiente_original"), [])
        self.ahora += sp.INTERVALO_ORIGINALES_S + 1
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("siguiente_original"), [["siguiente_original"]])

    def test_subir_original_aguanta_horas_y_no_se_corta_solo_se_avisa(self):
        # Defecto: cortar a los 30 min la subida de un video de más de un giga la dejaba a medias.
        proceso = self.paso_lanzado("subir_original", "--archivo", "/lyric/songs/a/out/a.mp4")

        self.correr(sp.limite_del_paso("verificar") + 1)
        self.assertIsNone(proceso.popen.poll())
        self.assertEqual(self.telegram.mensajes, [])

        self.correr(sp.limite_del_paso("subir_original") + 1)
        self.assertIsNone(proceso.popen.poll())
        self.assertEqual(len(self.telegram.mensajes), 1)
        self.assertIn("subir_original", self.telegram.mensajes[0]["texto"])

    def test_cortar_mata_tambien_a_los_hijos_del_paso(self):
        self.guion = (
            "import subprocess, sys, time\n"
            "hijo = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
            "print(hijo.pid, flush=True)\n"
            "time.sleep(600)\n"
        )
        proceso = self.lanzar_real(("verificar", "--carpeta", "x"))
        pid_hijo = int(self.primera_linea(proceso))
        self.assertTrue(self.esta_vivo(pid_hijo))

        proceso.cortar()

        limite = time.monotonic() + 5
        while self.esta_vivo(pid_hijo) and time.monotonic() < limite:
            time.sleep(0.05)
        self.assertFalse(self.esta_vivo(pid_hijo))

    def test_paso_que_ignora_sigterm_muere_con_sigkill(self):
        self.guion = (
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "print('listo', flush=True)\n"
            "time.sleep(600)\n"
        )
        proceso = self.lanzar_real(("verificar", "--carpeta", "x"))
        self.primera_linea(proceso)

        with mock.patch.object(sp, "GRACIA_CORTE_S", 0.3):
            proceso.cortar()

        self.assertEqual(proceso.popen.returncode, -signal.SIGKILL)

    def comprobar_sin_cortar(self, argumentos, limite):
        proceso = self.paso_lanzado(*argumentos)

        self.correr(limite - 1)
        self.assertEqual(self.telegram.mensajes, [])

        self.correr(limite + 60)
        self.correr(limite + 3600)

        self.assertIsNone(proceso.popen.poll())
        self.assertEqual(len(self.servicio.tareas), 1)
        self.assertEqual(len(self.telegram.mensajes), 1)  # un solo aviso por corrida
        texto = self.telegram.mensajes[0]["texto"]
        self.assertIn(" ".join(argumentos), texto)
        self.assertIn(sp.duracion_legible(limite + 60), texto)
        self.assertIn(str(proceso.salida), texto)

    def test_render_que_pasa_su_limite_no_se_corta_y_avisa_una_vez(self):
        # Mismo tiempo que ya espera pipeline_agente.py por un render.
        self.comprobar_sin_cortar(("renderizar",), pa.ESPERA_RENDER_MAX_S)

    def test_subida_que_pasa_su_limite_no_se_corta_y_avisa_una_vez(self):
        carpeta = self.album_renderizado("Banda - Disco")
        self.comprobar_sin_cortar(("subir", "--carpeta", carpeta), sp.limite_del_paso("subir"))

    def test_borrado_que_pasa_su_limite_no_se_corta_y_avisa_una_vez(self):
        carpeta = self.album_renderizado("Banda - Disco")
        self.comprobar_sin_cortar(("eliminar", "--carpeta", carpeta), sp.limite_del_paso("eliminar"))

    def test_duracion_legible_en_horas_y_minutos(self):
        self.assertEqual(sp.duracion_legible(45 * 60), "45 min")
        self.assertEqual(sp.duracion_legible(6 * 3600), "6 h")
        self.assertEqual(sp.duracion_legible(6 * 3600 + 90), "6 h 1 min")


class TestAvisos(BaseServicio):
    def test_con_la_cola_vacia_busca_desde_album_o_ep(self):
        album = self.tmp / "Album"
        (album / "Banda - Disco (2020)").mkdir(parents=True)
        with mock.patch.object(pa, "DIRS_ORIGEN_RENDER", (self.cola, album)):
            self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])

    def test_sin_albumes_avisa_una_sola_vez(self):
        origenes = tuple(self.tmp / nombre for nombre in ("01_limpieza_de_impurezas", "Album", "EP"))
        with mock.patch.object(pa, "DIRS_ORIGEN_RENDER", origenes):
            for _ in range(3):
                self.servicio.paso()

        self.assertEqual(len(self.telegram.mensajes), 1)
        self.assertIn(
            "No quedan álbumes en 01_limpieza_de_impurezas/, Album/ ni EP/.",
            self.telegram.mensajes[0]["texto"],
        )
        self.assertEqual(self.lanzador.lanzados(), [])

    def test_render_fallido_sin_error404_no_manda_a_una_cola_que_no_existe(self):
        self.aceptar("Banda - Disco")
        self.lanzador.terminar(
            "renderizar",
            {"ok": False, "motivo": "render_fallido", "album": "Banda - Disco",
             "movido_a_error404": False, "log_final": ""},
        )
        self.servicio.paso()

        pregunta = self.ultima_pregunta()
        self.assertIn("Falló el render de Banda - Disco", pregunta["texto"])
        self.assertIn("Sigue en su carpeta", pregunta["texto"])
        self.assertNotIn("la cola", pregunta["texto"])
        self.assertIn("🔁 Reintentar", dict(pregunta["botones"]))

    def test_avisa_los_albumes_que_buscar_aparto_por_ya_publicados(self):
        # Defecto: buscar mueve álbumes a Ya publicados/ en silencio, y una reedición
        # legítima apartada por error no se ve nunca.
        apartados = [
            {"album": f"Banda {n} - Disco (2020)", "origen": "canal",
             "como": f"🇺🇸 BANDA {n} - DISCO (2020) ⟨FULL ALBUM⟩", "destino": "x"}
            for n in range(12)
        ] + [{"album": "Banda - Roto (2020)", "origen": "eliminar", "como": "Banda - Roto (2020)",
              "error": "sin permiso"}]
        _, pregunta = self.preguntar_antes_de_renderizar("Banda - Disco", apartados=apartados)

        movidos, no_movido, _busqueda, _pregunta = (m["texto"] for m in self.telegram.mensajes)
        self.assertIn("Ya publicados", movidos)
        self.assertIn("Banda 0 - Disco (2020) → 🇺🇸 BANDA 0 - DISCO (2020) ⟨FULL ALBUM⟩", movidos)
        self.assertIn("Banda 9 - Disco (2020)", movidos)
        self.assertNotIn("Banda 10 - Disco (2020)", movidos)
        self.assertIn("y 2 más", movidos)
        self.assertNotIn("Banda - Roto", movidos)
        self.assertIn("Banda - Roto (2020): sin permiso", no_movido)
        self.assertIn("Banda - Disco", pregunta["texto"])

    def test_avisa_una_linea_por_cada_album_que_buscar_aparto_por_estar_en_youtube(self):
        # Defecto: buscar mueve álbumes a Ya en YouTube/ en silencio, y el usuario no entiende por qué
        # el disco que esperaba nunca llegó a su pregunta.
        apartados = [
            {"album": "Banda A - Disco A (2025)", "video": "Banda A - Disco A (FULL ALBUM) 2025",
             "duracion": "54:03", "destino": "x"},
            {"album": "Banda B - Disco B (2024)", "video": "Banda B - Disco B Full Album",
             "duracion": "1:08:51", "destino": "y"},
        ]
        _, pregunta = self.preguntar_antes_de_renderizar("Banda - Disco", ya_en_youtube=apartados)

        aviso, _busqueda, _pregunta = (m["texto"] for m in self.telegram.mensajes)
        lineas = aviso.split("\n")
        self.assertEqual(len(lineas), 2)
        self.assertIn("Aparté Banda A - Disco A (2025): ya está en YouTube (Banda A - Disco A (FULL ALBUM) 2025)", lineas[0])
        self.assertIn("Aparté Banda B - Disco B (2024): ya está en YouTube (Banda B - Disco B Full Album)", lineas[1])
        self.assertIn("Banda - Disco", pregunta["texto"])

    def test_lo_apartado_por_un_buscar_que_murio_a_mitad_se_avisa_con_el_buscar_siguiente(self):
        # Defecto: un `buscar` que muere (reinicio, tiempo agotado) después de mover un álbum a Ya en YouTube/
        # no devuelve resultado, y ese álbum queda apartado sin que el usuario se entere nunca.
        pa.anotar_ya_en_youtube({"album": "Banda - Muerto (2020)", "video": "Banda - Muerto (Full Album)",
                                 "duracion": "40:00", "destino": "x"})
        self.servicio = self.nuevo_servicio()
        self.preguntar_antes_de_renderizar("Banda - Disco")

        avisos = [m["texto"] for m in self.telegram.mensajes if "Aparté Banda - Muerto (2020)" in m["texto"]]
        self.assertEqual(len(avisos), 1)
        self.assertIn("ya está en YouTube (Banda - Muerto (Full Album))", avisos[0])

    def test_un_apartado_que_buscar_no_pudo_anotar_se_avisa_igual_desde_el_resultado(self):
        # Defecto: avisar solo desde el registro; con el disco lleno la fila no se escribe y el álbum queda en
        # Ya en YouTube/ sin aviso.
        apartado = {"album": "Banda - Sin fila (2020)", "video": "Banda - Sin fila (Full Album)", "duracion": "40:00",
                    "destino": "x", "sin_anotar": True}
        self.preguntar_antes_de_renderizar("Banda - Disco", ya_en_youtube=[apartado])

        avisos = [m["texto"] for m in self.telegram.mensajes if "Aparté Banda - Sin fila (2020)" in m["texto"]]
        self.assertEqual(len(avisos), 1)

    def test_un_error_al_leer_el_registro_no_reenvia_lo_ya_avisado(self):
        # Defecto: tomar un registro ilegible por vacío, poner el contador en 0 y, al volver a leerlo, mandar
        # otra vez todo el historial como si fuera nuevo.
        apartado = {"album": "Banda - Uno (2020)", "video": "Banda - Uno (Full Album)", "duracion": "40:00",
                    "destino": "x"}
        self.preguntar_antes_de_renderizar("Banda - Disco", ya_en_youtube=[apartado])
        with mock.patch.object(pa, "leer_ya_en_youtube", return_value=None):
            self.servicio.avisar_ya_en_youtube([])
        self.servicio.avisar_ya_en_youtube([])

        avisos = [m["texto"] for m in self.telegram.mensajes if "Aparté Banda - Uno (2020)" in m["texto"]]
        self.assertEqual(len(avisos), 1)
        self.assertEqual(self.servicio.estado["ya_en_youtube_avisados"], 1)

    def test_si_el_servicio_muere_al_mandar_el_aviso_se_vuelve_a_avisar_despues(self):
        # Defecto: guardar el contador antes de mandar el aviso; si el servicio muere durante el envío, esas
        # filas quedan dadas por avisadas y el álbum apartado no se avisa nunca.
        pa.anotar_ya_en_youtube({"album": "Banda - Corte (2020)", "video": "Banda - Corte (Full Album)",
                                 "duracion": "40:00", "destino": "x"})
        with mock.patch.object(self.servicio, "avisar", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.servicio.avisar_ya_en_youtube([])

        self.servicio = self.nuevo_servicio()
        self.servicio.avisar_ya_en_youtube([])

        avisos = [m["texto"] for m in self.telegram.mensajes if "Aparté Banda - Corte (2020)" in m["texto"]]
        self.assertEqual(len(avisos), 1)

    def test_lo_anotado_antes_del_primer_arranque_no_se_vuelve_a_avisar(self):
        # Defecto: un estado sin el contador (primer arranque, estado perdido) repite como nuevos todos los
        # álbumes apartados de días anteriores.
        pa.anotar_ya_en_youtube({"album": "Banda - Viejo (2019)", "video": "Banda - Viejo (Full Album)",
                                 "duracion": "40:00", "destino": "x"})
        (self.tmp / "servicio.json").unlink(missing_ok=True)
        self.servicio = self.nuevo_servicio()
        self.preguntar_antes_de_renderizar("Banda - Disco")

        self.assertFalse([m for m in self.telegram.mensajes if "Banda - Viejo" in m["texto"]])

    def test_sin_albumes_que_preguntar_avisa_lo_apartado_por_estar_en_youtube_y_lo_que_no_se_pudo_mover(self):
        # Defecto: el aviso sale solo con una pregunta, y un álbum que no se pudo mover se anuncia como
        # "Aparté" aunque sigue en su carpeta.
        self.album_en_cola("Banda - Disco (2020)")
        self.servicio.paso()
        self.lanzador.terminar(
            "buscar",
            {"ok": False, "motivo": "sin_albumes", "ya_publicados": [], "ya_en_youtube": [
                {"album": "Banda - Disco (2020)", "video": "Banda - Disco (Full Album)", "duracion": "40:00",
                 "destino": "x"},
                {"album": "Banda - Roto (2020)", "video": "Banda - Roto (Full Album)", "duracion": "40:00",
                 "error": "sin permiso"},
            ]},
        )
        self.servicio.paso()

        aviso, no_movido = (m["texto"] for m in self.telegram.mensajes)
        self.assertIn("Aparté Banda - Disco (2020): ya está en YouTube (Banda - Disco (Full Album))", aviso)
        self.assertNotIn("Banda - Roto", aviso)
        self.assertIn("Banda - Roto (2020): sin permiso", no_movido)
        self.assertIn("Ya en YouTube/", no_movido)

    def test_sin_albumes_que_preguntar_igual_avisa_lo_que_aparto(self):
        # Defecto: el aviso sale solo cuando hay un álbum que preguntar, y cuando todo lo que
        # quedaba ya estaba publicado no se entera nadie.
        self.album_en_cola("Banda - Disco (2020)")
        self.servicio.paso()
        self.lanzador.terminar(
            "buscar",
            {"ok": False, "motivo": "sin_albumes", "ya_publicados": [
                {"album": "Banda - Disco (2020)", "origen": "subir", "como": "Banda - Disco (2020)",
                 "destino": "x"},
            ]},
        )
        self.servicio.paso()

        self.assertEqual(len(self.telegram.mensajes), 1)
        self.assertIn("Banda - Disco (2020) → Banda - Disco (2020)", self.telegram.mensajes[0]["texto"])

    def test_un_album_que_no_se_pudo_apartar_no_relanza_la_busqueda_en_cada_vuelta(self):
        # Defecto: el álbum sigue en la cola, la búsqueda se relanza en cada vuelta del servicio
        # (recorriendo miles de carpetas del disco) y el mismo aviso llega una y otra vez.
        self.album_en_cola("Banda - Roto (2020)")
        self.servicio.paso()
        self.lanzador.terminar(
            "buscar",
            {"ok": False, "motivo": "sin_albumes", "ya_publicados": [
                {"album": "Banda - Roto (2020)", "origen": "canal", "como": "Banda - Roto (2020)",
                 "error": "sin permiso"},
            ]},
        )
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("buscar")), 1)
        self.assertEqual(len(self.telegram.mensajes), 1)
        self.assertIn("Banda - Roto (2020): sin permiso", self.telegram.mensajes[0]["texto"])

    def test_un_album_que_no_se_pudo_apartar_se_avisa_una_sola_vez(self):
        # Defecto: el álbum sigue al frente de la cola, cada búsqueda vuelve a intentar moverlo y
        # el mismo aviso llega después de cada una.
        no_movido = {"album": "Banda - Roto (2020)", "origen": "canal", "como": "Banda - Roto (2020)",
                     "error": "sin permiso"}
        for nombre in ("Banda - Uno", "Banda - Dos"):
            self.servicio.tras_buscar(
                {"ok": True, "album": nombre, "carpeta": str(self.cola / nombre), "ya_publicados": [no_movido]},
                ["buscar"],
            )

        avisos = [m for m in self.telegram.mensajes if "sin permiso" in m["texto"]]
        self.assertEqual(len(avisos), 1)

    def test_avisa_los_albumes_que_buscar_aparto_por_la_lista_negra_de_bandas(self):
        # Defecto: `buscar` mueve álbumes a Lista negra/ en silencio y un álbum apartado por una
        # coincidencia de nombre (otra banda con el mismo nombre) no se ve nunca.
        lista_negra = [{"album": f"Banda {n} - Disco (2020)", "destino": "x"} for n in range(12)] + [
            {"album": "Banda - Roto (2020)", "error": "sin permiso"},
        ]
        _, pregunta = self.preguntar_antes_de_renderizar("Banda - Disco", lista_negra=lista_negra)

        movidos, no_movido, _busqueda, _pregunta = (m["texto"] for m in self.telegram.mensajes)
        self.assertIn("⛔ Aparté 12 álbumes de bandas en la lista negra (Lista negra/)", movidos)
        self.assertIn("• Banda 0 - Disco (2020)", movidos)
        self.assertIn("• Banda 9 - Disco (2020)", movidos)
        self.assertNotIn("Banda 10 - Disco (2020)", movidos)
        self.assertIn("y 2 más", movidos)
        self.assertNotIn("Ya estaban publicados", movidos)
        self.assertNotIn("Banda - Roto", movidos)
        self.assertIn("Banda - Roto (2020): sin permiso", no_movido)
        self.assertIn("lista negra", no_movido)
        self.assertIn("Banda - Disco", pregunta["texto"])

    def test_sin_albumes_que_preguntar_igual_avisa_lo_que_aparto_por_la_lista_negra(self):
        # Defecto: el aviso sale solo cuando hay un álbum que preguntar, y cuando todo lo que
        # quedaba era de bandas de la lista negra no se entera nadie.
        self.album_en_cola("Prophecy - Disco (2020)")
        self.servicio.paso()
        self.lanzador.terminar(
            "buscar",
            {"ok": False, "motivo": "sin_albumes", "ya_publicados": [],
             "lista_negra_bandas": [{"album": "Prophecy - Disco (2020)", "destino": "x"}]},
        )
        self.servicio.paso()

        self.assertEqual(len(self.telegram.mensajes), 1)
        self.assertIn("⛔ Aparté 1 álbum de bandas en la lista negra", self.telegram.mensajes[0]["texto"])
        self.assertIn("• Prophecy - Disco (2020)", self.telegram.mensajes[0]["texto"])

    def test_un_album_de_la_lista_negra_que_no_se_pudo_apartar_no_relanza_la_busqueda_en_cada_vuelta(self):
        # Defecto: el álbum sigue en la cola, la búsqueda se relanza en cada vuelta del servicio
        # (recorriendo miles de carpetas del disco) y el mismo aviso llega una y otra vez.
        self.album_en_cola("Prophecy - Roto (2020)")
        self.servicio.paso()
        self.lanzador.terminar(
            "buscar",
            {"ok": False, "motivo": "sin_albumes", "ya_publicados": [],
             "lista_negra_bandas": [{"album": "Prophecy - Roto (2020)", "error": "sin permiso"}]},
        )
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("buscar")), 1)
        self.assertEqual(len(self.telegram.mensajes), 1)
        self.assertIn("Prophecy - Roto (2020): sin permiso", self.telegram.mensajes[0]["texto"])

    def test_un_album_de_la_lista_negra_que_no_se_pudo_apartar_se_avisa_una_sola_vez(self):
        # Defecto: el álbum sigue al frente de la cola, cada búsqueda vuelve a intentar moverlo y
        # el mismo aviso llega después de cada una.
        no_movido = {"album": "Prophecy - Roto (2020)", "error": "sin permiso"}
        for nombre in ("Banda - Uno", "Banda - Dos"):
            self.servicio.tras_buscar(
                {"ok": True, "album": nombre, "carpeta": str(self.cola / nombre),
                 "lista_negra_bandas": [no_movido]},
                ["buscar"],
            )

        avisos = [m for m in self.telegram.mensajes if "sin permiso" in m["texto"]]
        self.assertEqual(len(avisos), 1)

    def test_avisa_lo_que_renderizar_aparto_por_la_lista_negra(self):
        # Defecto: `renderizar` sin --carpeta también aparta álbumes; sin aviso, el servicio
        # los dejaría ir en silencio cuando el próximo paso es un render.
        self.servicio.tras_renderizar(
            {"ok": False, "motivo": "sin_albumes", "ya_publicados": [],
             "lista_negra_bandas": [{"album": "Prophecy - Disco (2020)", "destino": "x"}]},
            ["renderizar", "--carpeta", "Banda - Otro (2020)"],
        )

        self.assertEqual(len(self.telegram.mensajes), 1)
        self.assertIn("Aparté 1 álbum de bandas en la lista negra", self.telegram.mensajes[0]["texto"])

    def test_error_de_red_en_telegram_no_frena_el_servicio(self):
        self.album_en_cola("Banda - Disco")
        self.telegram.falla = sp.ErrorTelegram("sin red")

        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"]])


class TestTelegramCaido(BaseServicio):
    """Con Telegram sin responder, la espera crece y el log avisa una sola vez."""

    def setUp(self):
        super().setUp()
        self.servicio.pausa_error_s = 5
        self.tiempo = [1000.0]
        self.servicio.reloj = lambda: self.tiempo[0]
        parche = mock.patch.object(sp.time, "sleep")
        self.dormir = parche.start()
        self.addCleanup(parche.stop)
        self.telegram.falla = sp.ErrorTelegram("sin red")

    def esperas(self):
        return [llamada.args[0] for llamada in self.dormir.call_args_list]

    def avisos_en(self, capturado, nivel):
        return [r.getMessage() for r in capturado.records if r.levelno == nivel]

    def test_la_espera_se_duplica_hasta_un_minuto(self):
        for _ in range(7):
            self.servicio.atender_telegram()

        self.assertEqual(self.esperas(), [5, 10, 20, 40, 60, 60, 60])

    def test_al_responder_la_espera_vuelve_a_la_inicial(self):
        for _ in range(3):
            self.servicio.atender_telegram()
        self.telegram.falla = None
        self.servicio.atender_telegram()
        self.telegram.falla = sp.ErrorTelegram("sin red")
        self.servicio.atender_telegram()

        self.assertEqual(self.esperas(), [5, 10, 20, 5])

    def test_avisa_una_sola_vez_cuando_telegram_deja_de_responder(self):
        with self.assertLogs("servicio_publicar", "INFO") as capturado:
            for _ in range(5):
                self.servicio.atender_telegram()

        avisos = self.avisos_en(capturado, logging.WARNING)
        self.assertEqual(len(avisos), 1)
        self.assertIn("sin red", avisos[0])

    def test_avisa_una_sola_vez_cuando_telegram_vuelve(self):
        with self.assertLogs("servicio_publicar", "INFO") as capturado:
            for _ in range(3):
                self.servicio.atender_telegram()
                self.tiempo[0] += 10
            self.telegram.falla = None
            self.servicio.atender_telegram()
            self.servicio.atender_telegram()

        avisos = self.avisos_en(capturado, logging.INFO)
        self.assertEqual(len(avisos), 1)
        self.assertIn("3 fallos", avisos[0])
        self.assertIn("30 s", avisos[0])

    def test_un_segundo_corte_vuelve_a_avisar(self):
        with self.assertLogs("servicio_publicar", "INFO") as capturado:
            self.servicio.atender_telegram()
            self.telegram.falla = None
            self.servicio.atender_telegram()
            self.telegram.falla = sp.ErrorTelegram("otra vez sin red")
            self.servicio.atender_telegram()

        avisos = self.avisos_en(capturado, logging.WARNING)
        self.assertEqual(len(avisos), 2)
        self.assertIn("otra vez sin red", avisos[1])

    def test_con_telegram_caido_la_pregunta_pendiente_no_repite_el_aviso(self):
        caida = sp.ErrorTelegram("sin red")
        with mock.patch.object(self.telegram, "mandar", side_effect=caida):
            self.servicio.preguntar("reintentar", "¿Reintento?")
            self.servicio.atender_telegram()
            with self.assertNoLogs("servicio_publicar", "WARNING"):
                for _ in range(3):
                    self.servicio.enviar_preguntas()

        # La pregunta no se perdió: sale en cuanto Telegram vuelve.
        self.telegram.falla = None
        self.servicio.atender_telegram()
        self.servicio.enviar_preguntas()
        self.assertEqual([m["texto"] for m in self.telegram.mensajes], ["¿Reintento?"])

    def test_con_telegram_respondiendo_la_pregunta_que_falla_sigue_avisando(self):
        self.telegram.falla = None
        with mock.patch.object(self.telegram, "mandar", side_effect=sp.ErrorTelegram("PHOTO_INVALID")):
            self.servicio.preguntar("reintentar", "¿Reintento?")
            self.servicio.atender_telegram()
            with self.assertLogs("servicio_publicar", "WARNING") as capturado:
                self.servicio.enviar_preguntas()

        self.assertIn("PHOTO_INVALID", capturado.output[0])

    def test_los_avisos_de_caida_no_dejan_el_token_en_el_log(self):
        self.servicio.telegram = sp.Telegram("123:SECRETO", "42")
        error = requests.ConnectionError("Max retries exceeded with url: /bot123:SECRETO/getUpdates")
        with mock.patch.object(sp.requests, "post", side_effect=error):
            with self.assertLogs("servicio_publicar", "INFO") as capturado:
                for _ in range(2):
                    self.servicio.atender_telegram()
        with mock.patch.object(sp.requests, "post", return_value=mock.Mock(json=lambda: {"ok": True, "result": []})):
            with self.assertLogs("servicio_publicar", "INFO") as vuelta:
                self.servicio.atender_telegram()

        self.assertNotIn("SECRETO", "\n".join(capturado.output + vuelta.output))


class TestConexiones(unittest.TestCase):
    def test_error_de_red_no_deja_el_token_en_el_log(self):
        telegram = sp.Telegram("123:SECRETO", "42")
        error = requests.ConnectionError("Max retries exceeded with url: /bot123:SECRETO/getUpdates")
        with mock.patch.object(sp.requests, "post", side_effect=error):
            with self.assertRaises(sp.ErrorTelegram) as contexto:
                telegram.actualizaciones(0, 1)
        self.assertNotIn("SECRETO", str(contexto.exception))

    def test_foto_rechazada_por_telegram_manda_la_pregunta_igual(self):
        foto = Path(tempfile.mkdtemp()) / "captura.jpg"
        foto.write_bytes(b"no es una imagen")
        self.addCleanup(shutil.rmtree, foto.parent)
        rechazo = mock.Mock(json=lambda: {"ok": False, "description": "PHOTO_INVALID_DIMENSIONS"})
        enviado = mock.Mock(json=lambda: {"ok": True, "result": {"message_id": 7}})
        telegram = sp.Telegram("123:SECRETO", "42")

        with mock.patch.object(sp.requests, "post", side_effect=[rechazo, enviado]) as post:
            message_id = telegram.mandar("¿Lo subo?", botones=[[("✅ Subir", "subir:q1")]], foto=foto)

        self.assertEqual(message_id, 7)
        self.assertTrue(post.call_args.args[0].endswith("/sendMessage"))
        self.assertIn("subir:q1", post.call_args.kwargs["data"]["reply_markup"])

    def test_proceso_devuelve_el_json_final_del_paso(self):
        proceso = sp.Proceso(["estado"])
        proceso.popen.wait(timeout=60)
        self.addCleanup(proceso.salida.unlink)

        resultado = proceso.resultado()

        self.assertTrue(resultado["ok"])
        self.assertIn("por_aprobar", resultado)

    def test_un_id_que_empieza_con_guion_llega_entero_al_paso(self):
        # YouTube da ids que empiezan con «-». Suelto después de --video-id, argparse lo toma
        # por otra opción y el paso termina con «expected one argument» sin hacer nada.
        logs = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, logs)
        casos = {
            "programar": (["programar", "--video-id", "-trLTTpeDEs", "--esperar"], ["-trLTTpeDEs"]),
            "un id normal": (["eliminar_video", "--video-id", "VID1"], ["VID1"]),
            "varios ids": (
                ["impugnar_con_ventana", "--video-id", "-xiG2-NDCGY", "--video-id", "VID2"],
                ["-xiG2-NDCGY", "VID2"],
            ),
        }
        for caso, (argumentos, esperados) in casos.items():
            with self.subTest(caso), mock.patch.object(pa, "DIR_LOGS", logs), \
                    mock.patch.object(sp.subprocess, "Popen") as popen:
                sp.Proceso(argumentos)
                comando = popen.call_args.args[0]
                self.assertEqual(comando[1], "pipeline_agente.py")
                leidos = pa.parse_args(comando[2:]).video_id
                self.assertEqual(leidos if isinstance(leidos, list) else [leidos], esperados)


class TestImpugnarConVentana(BaseServicio):
    """La ventana impugna varios videos con una sola verificación y avisa una vez."""

    def terminar_ventana(self, resultado, videos=("V1", "V2")):
        argumentos = ["impugnar_con_ventana"]
        for video in videos:
            argumentos += ["--video-id", video]
        self.servicio.lanzar_paso(*argumentos)
        self.antes = len(self.telegram.mensajes)
        self.lanzador.terminar("impugnar_con_ventana", {"ventana": True, **resultado})
        self.servicio.paso()
        return [m for m in self.telegram.mensajes[self.antes:] if "ventana" in m["texto"]]

    def test_avisa_una_vez_lo_que_impugno_y_lo_que_fallo(self):
        # Defecto: un aviso por video, o callar el fallo y el link para terminarlo a mano.
        (aviso,) = self.terminar_ventana({"ok": False, "sin_revisar": [], "videos": [
            {"ok": True, "video_id": "V1", "titulo": "Banda - V1", "reclamos": 2, "impugnados": 2, "fallos": []},
            {"ok": False, "video_id": "V2", "titulo": "Banda - V2", "reclamos": 1, "impugnados": 0,
             "fallos": [{"motivo": "no_confirmado", "detalle": "x"}]},
        ]})
        self.assertIn("\"Banda - V1\": 2 de 2", aviso["texto"])
        self.assertIn("\"Banda - V2\": 0 de 1", aviso["texto"])
        self.assertIn(sp.MOTIVOS_IMPUGNACION["no_confirmado"], aviso["texto"])
        self.assertIn("https://studio.youtube.com/video/V2/claims", aviso["texto"])
        self.assertFalse(aviso["botones"])

    def test_si_no_paso_la_verificacion_a_tiempo_ofrece_la_ventana_otra_vez(self):
        # Defecto: lo que quedó sin impugnar se perdía, o se relanzaba solo sin nadie en la PC.
        (pregunta,) = self.terminar_ventana({
            "ok": False, "motivo": "verificacion_de_identidad",
            "videos": [{"ok": False, "video_id": "V1", "titulo": "Banda - V1", "reclamos": 1, "impugnados": 0,
                        "fallos": [{"motivo": "verificacion_de_identidad"}]}],
            "sin_revisar": [{"video_id": "V2", "titulo": "Banda - V2"}],
        })
        self.assertEqual([e for e, _ in pregunta["botones"]], ["🖥 Impugnar con ventana"])
        self.assertIn("Banda - V2", pregunta["texto"])
        self.assertEqual(len(self.lanzador.lanzados("impugnar_con_ventana")), 1)
        self.telegram.apretar(pregunta, "🖥 Impugnar con ventana")
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("impugnar_con_ventana")[-1],
            ["impugnar_con_ventana", "--video-id", "V1", "--video-id", "V2"],
        )

    def ofrecer_ventana(self, *videos):
        """La pregunta «Impugnar con ventana» de esos videos."""
        self.servicio.preguntar_por_ventana(
            ["⚠️ Studio pidió verificar"], [{"video_id": v, "titulo": f"Banda - {v}"} for v in videos]
        )
        return self.ultima_pregunta()

    def apretar_ventana(self, pregunta):
        self.telegram.apretar(pregunta, "🖥 Impugnar con ventana")
        self.servicio.paso()

    def test_la_ventana_no_se_lanza_para_un_video_que_ya_esta_en_otra_ventana(self):
        # Defecto: dos ventanas para el mismo video: una corrida de más en Studio, que además
        # comparte el perfil con todo lo demás.
        primera = self.ofrecer_ventana("V1", "V2")
        segunda = self.ofrecer_ventana("V2", "V3")
        tercera = self.ofrecer_ventana("V1")
        self.apretar_ventana(primera)
        self.apretar_ventana(segunda)
        antes = len(self.telegram.mensajes)
        self.apretar_ventana(tercera)
        self.assertEqual(self.lanzador.lanzados("impugnar_con_ventana"), [
            ["impugnar_con_ventana", "--video-id", "V1", "--video-id", "V2"],
            ["impugnar_con_ventana", "--video-id", "V3"],
        ])
        (aviso,) = self.telegram.mensajes[antes:]
        self.assertIn("ya se están impugnando", aviso["texto"])

    def test_la_ventana_no_se_lanza_para_un_video_que_ya_esta_en_el_lote_de_impugnar_todos(self):
        # Defecto: la ventana y el lote para el mismo video corren uno detrás del otro con el
        # candado de Studio: una corrida de más.
        sin_impugnar = [{"video_id": v, "titulo": f"Banda - {v}", "impugnables": 1, "reclamantes": ["Sello"]}
                        for v in ("V1", "V2")]
        listas = dict.fromkeys(("liberados", "lista_negra", "en_proceso", "fallos", "sin_revisar"), [])
        self.servicio.lanzar_paso("mapear_canal")
        self.lanzador.terminar("mapear_canal", {"ok": True, "aparcados": 2, **listas, "sin_impugnar": sin_impugnar})
        self.servicio.paso()
        self.telegram.apretar(self.ultima_pregunta(), "⚖️ Impugnar todos (2)")
        self.servicio.paso()
        ventana = self.ofrecer_ventana("V1", "V3")
        self.apretar_ventana(ventana)
        self.assertEqual(
            self.lanzador.lanzados("impugnar_con_ventana"), [["impugnar_con_ventana", "--video-id", "V3"]]
        )
        self.assertEqual(self.lanzador.lanzados("impugnar"), [["impugnar", "--video-id", "V1"]])

    def test_un_reinicio_con_la_ventana_abierta_avisa_con_los_links_y_no_la_relanza(self):
        # Defecto: la ventana muere con el reinicio y nadie lo sabe: los videos quedaban sin
        # impugnar, o se relanzaba la ventana y se impugnaba dos veces lo que pudo salir.
        self.apretar_ventana(self.ofrecer_ventana("V1", "V2"))
        antes = len(self.telegram.mensajes)
        self.servicio = self.nuevo_servicio()
        (aviso,) = self.telegram.mensajes[antes:]
        self.assertIn(sp.MOTIVOS_IMPUGNACION["interrumpido"], aviso["texto"])
        for video in ("V1", "V2"):
            self.assertIn(f"Banda - {video}", aviso["texto"])
            self.assertIn(f"https://studio.youtube.com/video/{video}/claims", aviso["texto"])
        self.assertEqual(len(self.lanzador.lanzados("impugnar_con_ventana")), 1)
        # Se avisa una sola vez: otro reinicio ya no encuentra nada.
        antes = len(self.telegram.mensajes)
        self.servicio = self.nuevo_servicio()
        self.assertEqual(self.telegram.mensajes[antes:], [])

    def test_una_ventana_que_termino_no_se_avisa_como_interrumpida_al_reiniciar(self):
        # Defecto: no sacar la ventana del estado al terminar: cada reinicio avisaría un corte
        # que no pasó.
        self.apretar_ventana(self.ofrecer_ventana("V1", "V2"))
        self.lanzador.terminar("impugnar_con_ventana", {"ok": True, "sin_revisar": [], "videos": [
            {"ok": True, "video_id": v, "titulo": f"Banda - {v}", "reclamos": 1, "impugnados": 1, "fallos": []}
            for v in ("V1", "V2")
        ]})
        self.servicio.paso()
        antes = len(self.telegram.mensajes)
        self.servicio = self.nuevo_servicio()
        self.assertEqual(self.telegram.mensajes[antes:], [])

    def test_una_ventana_que_termina_sin_responder_manda_a_studio_y_no_se_ofrece_de_nuevo(self):
        # Defecto: ofrecer otra ventana cuando la primera pudo haber impugnado algo, y
        # mandarlo dos veces.
        (aviso,) = self.terminar_ventana({"ok": False, "motivo": "sin_respuesta", "codigo": -9, "log": "/x.out"})
        self.assertIn("https://studio.youtube.com/video/V1/claims", aviso["texto"])
        self.assertIn("https://studio.youtube.com/video/V2/claims", aviso["texto"])
        self.assertFalse(aviso["botones"])
        self.assertNotIn("impugnar_ventana", [p["tipo"] for p in self.servicio.estado["preguntas"].values()])


class TestMapearCanal(BaseServicio):
    """/mapear_canal relee los videos aparcados por un reclamo y junta en un mensaje lo que falta
    impugnar. Impugnar es una declaración legal: nada sale sin apretar «Impugnar todos»."""

    TODOS = "⚖️ Impugnar todos (2)"
    CONSERVAR = "Conservar"
    ELIMINAR = "🗑️ Eliminar video"

    def mapear(self, **resultado):
        escribir_en(self.telegram, "/mapear_canal")
        self.servicio.paso()
        listas = ("liberados", "sin_impugnar", "lista_negra", "en_proceso", "fallos", "sin_revisar")
        self.antes_del_resultado = len(self.telegram.mensajes)
        self.lanzador.terminar("mapear_canal", {"ok": True, "aparcados": 0, **dict.fromkeys(listas, []), **resultado})
        self.servicio.paso()

    def preguntas(self):
        return [m for m in self.telegram.mensajes if m["botones"]]

    def etiquetas(self, mensaje):
        return [etiqueta for etiqueta, _ in mensaje["botones"]]

    def sin_impugnar(self, *ids):
        return [
            {"video_id": v, "titulo": f"Banda - {v}", "impugnables": 1,
             "reclamantes": ["Sello Independiente", "Otro Sello"] if v == "V1" else ["Sello"]}
            for v in ids
        ]

    def impugnar_todos(self):
        self.mapear(aparcados=2, sin_impugnar=self.sin_impugnar("V1", "V2"))
        self.telegram.apretar(self.ultima_pregunta(), self.TODOS)
        self.servicio.paso()

    def test_el_comando_lanza_el_mapeo_una_sola_vez_y_tambien_escrito_con_guion(self):
        # Defecto: el comando no hace nada, o dos mapeos a la vez se pisan en Studio.
        escribir_en(self.telegram, "/mapear-canal")
        self.servicio.paso()
        escribir_en(self.telegram, "/mapear_canal")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("mapear_canal"), [["mapear_canal"]])
        self.assertIn("mapear_canal", [c["command"] for c in sp.COMANDOS])

    def test_lo_que_falta_impugnar_llega_en_un_solo_mensaje_con_un_boton(self):
        # Defecto: un mensaje por video (S3: "Un solo mensaje"), un resumen sin links ni
        # reclamantes, o una impugnación que sale sin apretar nada.
        self.mapear(
            ok=False,  # como lo manda el paso cuando hay fallos
            aparcados=6,
            sin_impugnar=self.sin_impugnar("V1", "V2"),
            en_proceso=[{"video_id": "V3", "titulo": "Banda - V3"}],
            fallos=[{"video_id": "V4", "titulo": "Banda - V4", "motivo": "lista_de_reclamos_no_disponible"}],
            sin_revisar=[{"video_id": "V5", "titulo": "Banda - V5"}],
        )
        (pregunta,) = self.telegram.mensajes[self.antes_del_resultado:]
        self.assertEqual(self.etiquetas(pregunta), [self.TODOS])
        for texto in ("Banda - V1", "Sello Independiente", "Otro Sello", "Banda - V2",
                      "https://studio.youtube.com/video/V1/claims", "https://studio.youtube.com/video/V2/claims",
                      "https://studio.youtube.com/video/V4/claims", "Licencia"):
            self.assertIn(texto, pregunta["texto"])
        self.assertIn("Con la impugnación en revisión: 1", pregunta["texto"])
        self.assertIn("Sin revisar (/mapear_canal sigue con ellos): 1", pregunta["texto"])
        self.assertEqual(self.lanzador.lanzados("impugnar"), [])

    def test_los_liberados_se_programan_sin_reclamo_y_la_lista_negra_pregunta_aparte(self):
        # Defecto: un video sin reclamos que sigue aparcado dos años (S2), o uno de la lista
        # negra ofrecido para impugnar o preguntado dos veces.
        self.servicio.preguntar("lista_negra", "ya abierta", video_id="V3")
        negro = {"titulo": "Banda - V2", "reclamantes_en_lista_negra": ["UMG"], "captura": str(self.tmp / "v2.png")}
        self.mapear(
            aparcados=3,
            liberados=[{"video_id": "V1", "titulo": "Banda - V1"}],
            lista_negra=[{"video_id": "V2", **negro}, {"video_id": "V3", **negro, "titulo": "Banda - V3"}],
        )
        self.assertEqual(self.lanzador.lanzados("programar"), [["programar", "--video-id", "V1", "--reclamo", "no"]])
        de_lista_negra = [p for p in self.servicio.estado["preguntas"].values() if p["tipo"] == "lista_negra"]
        self.assertEqual(sorted(p["video_id"] for p in de_lista_negra), ["V2", "V3"])
        (nueva,) = [m for m in self.preguntas() if "Banda - V2" in m["texto"]]
        self.assertEqual(self.etiquetas(nueva), ["Conservar", "🗑️ Eliminar video"])
        self.assertEqual(nueva["foto"], str(self.tmp / "v2.png"))
        self.assertEqual(self.lanzador.lanzados("impugnar"), [])

    def test_impugnar_todos_va_de_a_uno_y_avisa_una_sola_vez_al_final(self):
        # Defecto: varios `impugnar` a la vez en Studio, o un aviso por cada video.
        self.impugnar_todos()
        self.assertEqual(self.lanzador.lanzados("impugnar"), [["impugnar", "--video-id", "V1"]])
        antes = len(self.telegram.mensajes)
        self.lanzador.terminar("impugnar", {"ok": True, "video_id": "V1", "titulo": "Banda - V1", "reclamos": 2, "impugnados": 2, "fallos": []})
        self.servicio.paso()
        self.assertEqual(len(self.telegram.mensajes), antes)
        self.assertEqual(self.lanzador.lanzados("impugnar")[1:], [["impugnar", "--video-id", "V2"]])
        self.lanzador.terminar("impugnar", {"ok": False, "motivo": "sin_reclamos_impugnables", "reclamos": 0, "impugnados": 0, "fallos": []})
        self.servicio.paso()
        (aviso,) = self.telegram.mensajes[antes:]
        self.assertIn("Banda - V1", aviso["texto"])
        self.assertIn("2 de 2", aviso["texto"])
        self.assertIn("Banda - V2", aviso["texto"])
        self.assertEqual(len(self.lanzador.lanzados("impugnar")), 2)
        self.assertIsNone(self.servicio.estado["lote_impugnar"])

    def test_una_verificacion_de_identidad_frena_el_lote_y_dice_que_falta(self):
        # Defecto: seguir abriendo formularios con Studio pidiendo verificar la identidad (todos
        # fallarían), o frenar sin decir por qué ni qué quedó sin impugnar.
        self.impugnar_todos()
        antes = len(self.telegram.mensajes)
        self.lanzador.terminar("impugnar", {
            "ok": False, "video_id": "V1", "titulo": "Banda - V1", "reclamos": 1, "impugnados": 0,
            "fallos": [{"motivo": "verificacion_de_identidad"}],
        })
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("impugnar")), 1)
        (aviso,) = self.telegram.mensajes[antes:]
        self.assertIn(sp.MOTIVOS_IMPUGNACION["verificacion_de_identidad"], aviso["texto"])
        self.assertIn("Banda - V2", aviso["texto"])
        self.assertIsNone(self.servicio.estado["lote_impugnar"])

    def test_un_reinicio_no_relanza_el_video_en_curso_y_sigue_con_el_resto(self):
        # Defecto: un reinicio a mitad del lote lo dejaba sin terminar, o relanzaba el video en
        # curso, que pudo haber enviado un reclamo que Studio todavía no muestra (dos veces).
        self.impugnar_todos()
        self.servicio = self.nuevo_servicio()
        self.assertEqual([a[2] for a in self.lanzador.lanzados("impugnar")], ["V1", "V2"])
        antes = len(self.telegram.mensajes)
        self.lanzador.terminar("impugnar", {"ok": True, "video_id": "V1", "reclamos": 1, "impugnados": 1, "fallos": []})
        self.lanzador.terminar("impugnar", {"ok": True, "video_id": "V2", "reclamos": 1, "impugnados": 1, "fallos": []})
        self.servicio.paso()
        (aviso,) = [m for m in self.telegram.mensajes[antes:] if "«Impugnar todos»" in m["texto"]]
        self.assertIn(sp.MOTIVOS_IMPUGNACION["interrumpido"], aviso["texto"])
        self.assertIn("1 de 1", aviso["texto"])
        self.assertIsNone(self.servicio.estado["lote_impugnar"])

    def test_sin_sesion_en_studio_tambien_frena_el_lote(self):
        # Defecto: el fallo de todo el paso (sin "fallos" por reclamo) no frenaba el lote, y
        # cada video siguiente fallaba igual.
        self.impugnar_todos()
        self.lanzador.terminar("impugnar", {"ok": False, "motivo": "sin_sesion_en_studio", "fallos": []})
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("impugnar")), 1)
        self.assertIn(sp.MOTIVOS_IMPUGNACION["sin_sesion_en_studio"], self.telegram.mensajes[-1]["texto"])
        self.assertIn("Banda - V2", self.telegram.mensajes[-1]["texto"])
        self.assertFalse(self.telegram.mensajes[-1]["botones"])  # una ventana no arregla la sesión

    def test_el_lote_frenado_por_la_verificacion_ofrece_la_ventana_para_lo_que_quedo(self):
        # Defecto: el lote frenado solo decía que corriera /mapear_canal de nuevo, que chocaría
        # con la misma verificación.
        self.impugnar_todos()
        self.lanzador.terminar("impugnar", {
            "ok": False, "video_id": "V1", "titulo": "Banda - V1", "reclamos": 1, "impugnados": 0,
            "fallos": [{"motivo": "verificacion_de_identidad"}],
        })
        self.servicio.paso()
        pregunta = self.ultima_pregunta()
        self.assertEqual(self.etiquetas(pregunta), ["🖥 Impugnar con ventana"])
        self.assertIn("Banda - V2", pregunta["texto"])
        self.telegram.apretar(pregunta, "🖥 Impugnar con ventana")
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados("impugnar_con_ventana"),
            [["impugnar_con_ventana", "--video-id", "V1", "--video-id", "V2"]],
        )

    def test_un_liberado_que_ya_se_esta_programando_no_se_programa_dos_veces(self):
        # Defecto: dos /mapear_canal seguidos lanzaban dos `programar` del mismo video.
        liberado = [{"video_id": "V1", "titulo": "Banda - V1"}]
        self.mapear(aparcados=1, liberados=liberado)
        self.mapear(aparcados=1, liberados=liberado)
        self.assertEqual(len(self.lanzador.lanzados("programar")), 1)

    PROGRAMAR = "▶️ Programar"

    def privados(self, *ids):
        return [
            {"video_id": v, "titulo": f"Banda - {v}", "subido": f"2026-06-0{n}T10:15:00Z"}
            for n, v in enumerate(ids, start=3)
        ]

    def test_los_privados_sin_fecha_suman_una_linea_y_preguntan_aparte_cada_uno(self):
        # Defecto (S2, #65): un video privado y sin fecha que nada avisa; o juntarlos en una sola
        # pregunta, o preguntar sin título, fecha, link ni la advertencia de que borrar no se
        # deshace. Nada se lanza sin apretar un botón.
        self.mapear(aparcados=0, privados_sin_programar=self.privados("P1", "P2"))
        (resumen,) = [m for m in self.telegram.mensajes[self.antes_del_resultado:] if not m["botones"]]
        self.assertIn(
            "🔒 Privados sin fecha de publicación (te pregunto aparte por cada uno): 2", resumen["texto"]
        )
        p1, p2 = self.preguntas()
        for pregunta, video_id, fecha in ((p1, "P1", "2026-06-03"), (p2, "P2", "2026-06-04")):
            self.assertEqual(self.etiquetas(pregunta), [self.PROGRAMAR, self.CONSERVAR, self.ELIMINAR])
            for texto in (f"Banda - {video_id}", fecha, f"https://studio.youtube.com/video/{video_id}/edit",
                          "Está privado y sin fecha de publicación: así no se publica nunca.",
                          "Eliminar no se puede deshacer."):
                self.assertIn(texto, pregunta["texto"])
        self.assertNotIn("Banda - P2", p1["texto"])
        self.assertEqual(self.lanzador.lanzados(), [["mapear_canal"]])

    def test_un_segundo_mapeo_no_repite_la_pregunta_de_un_privado_que_ya_tiene_una_abierta(self):
        # Defecto: cada /mapear_canal apilaba otra pregunta por el mismo video privado.
        self.mapear(aparcados=0, privados_sin_programar=self.privados("P1"))
        self.mapear(aparcados=0, privados_sin_programar=self.privados("P1", "P2"))
        abiertas = [
            p["video_id"] for p in self.servicio.estado["preguntas"].values() if p["tipo"] == "privado_sin_programar"
        ]
        self.assertEqual(sorted(abiertas), ["P1", "P2"])

    def test_un_privado_que_ya_se_esta_programando_no_se_vuelve_a_preguntar(self):
        # Defecto: un /mapear_canal que leyó la lista antes de apretar «Programar» preguntaba
        # otra vez por el mismo video, y un segundo toque lanzaba otro `programar`.
        self.mapear(aparcados=0, privados_sin_programar=self.privados("P1"))
        (p1,) = self.preguntas()
        self.telegram.apretar(p1, self.PROGRAMAR)
        self.servicio.paso()
        self.mapear(aparcados=0, privados_sin_programar=self.privados("P1"))
        abiertas = [p for p in self.servicio.estado["preguntas"].values() if p["tipo"] == "privado_sin_programar"]
        self.assertEqual(abiertas, [])

    def test_si_no_pudo_buscar_los_privados_lo_dice_en_el_resumen(self):
        # Defecto: un fallo de la API al buscar los privados que pasa en silencio: «ninguno» y
        # «no pude mirar» se verían igual.
        self.mapear(aparcados=0, privados_sin_programar=[], motivo_privados="error_api")
        (resumen,) = [m for m in self.telegram.mensajes[self.antes_del_resultado:] if not m["botones"]]
        self.assertIn("❌ No pude buscar los privados sin fecha (error_api).", resumen["texto"])

    def test_cada_boton_de_un_privado_lanza_solo_su_paso_y_conservar_ninguno(self):
        # Defecto: «Programar» sin --esperar (se queda en `esperando_margen`), «Eliminar» que
        # borra otro video, o «Conservar» que lanza algo.
        self.mapear(aparcados=0, privados_sin_programar=self.privados("P1", "P2", "P3"))
        p1, p2, p3 = self.preguntas()
        self.telegram.apretar(p1, self.PROGRAMAR)
        self.telegram.apretar(p2, self.ELIMINAR)
        self.telegram.apretar(p3, self.CONSERVAR)
        self.servicio.paso()
        self.assertEqual(
            self.lanzador.lanzados(),
            [["mapear_canal"], ["programar", "--video-id", "P1", "--esperar"],
             ["eliminar_video", "--video-id", "P2"]],
        )
        self.assertEqual(self.servicio.estado["preguntas"], {})

    def test_un_resumen_largo_no_pierde_videos_y_el_boton_va_al_final(self):
        # Defecto: Telegram corta el texto en 4096 caracteres y los últimos videos no se ven.
        ids = [f"V{i:02d}" for i in range(60)]
        videos = [{**v, "titulo": f"Banda con un nombre bastante largo {v['video_id']} - Álbum (2026)"}
                  for v in self.sin_impugnar(*ids)]
        self.mapear(aparcados=60, sin_impugnar=videos)
        nuevos = self.telegram.mensajes[self.antes_del_resultado:]
        textos = [m["texto"] for m in nuevos]
        self.assertTrue(all(len(t) <= sp.LIMITE_TEXTO for t in textos))
        for v in ids:
            self.assertIn(f"https://studio.youtube.com/video/{v}/claims", "\n".join(textos))
        self.assertGreater(len(nuevos), 1)
        self.assertEqual([self.etiquetas(m) for m in nuevos if m["botones"]], [["⚖️ Impugnar todos (60)"]])
        self.assertTrue(nuevos[-1]["botones"])

    def test_un_segundo_impugnar_todos_no_repite_lo_que_el_lote_ya_hizo(self):
        # Defecto: un video ya impugnado en el lote se volvía a correr y salía dos veces.
        self.impugnar_todos()
        self.lanzador.terminar("impugnar", {"ok": True, "video_id": "V1", "reclamos": 1, "impugnados": 1, "fallos": []})
        self.servicio.paso()
        self.mapear(aparcados=2, sin_impugnar=self.sin_impugnar("V1", "V2"))
        self.telegram.apretar(self.ultima_pregunta(), self.TODOS)
        self.servicio.paso()
        self.lanzador.terminar("impugnar", {"ok": True, "video_id": "V2", "reclamos": 1, "impugnados": 1, "fallos": []})
        self.servicio.paso()
        self.assertEqual([a[2] for a in self.lanzador.lanzados("impugnar")], ["V1", "V2"])
        self.assertEqual(self.telegram.mensajes[-1]["texto"].count("Banda - V1"), 1)

    def test_un_mapeo_cortado_antes_de_empezar_no_dice_que_reviso_cero(self):
        # Defecto: "Revisé 0 de 0" cuando el paso ni llegó a leer la lista de subidas.
        escribir_en(self.telegram, "/mapear_canal")
        self.servicio.paso()
        self.lanzador.terminar("mapear_canal", {"ok": False, "motivo": "tiempo_agotado", "log": "x.log"})
        self.servicio.paso()
        texto = self.telegram.mensajes[-1]["texto"]
        self.assertIn(sp.MOTIVOS_APELACION["tiempo_agotado"], texto)
        self.assertNotRegex(texto, r"\b0\b")

    def test_un_mapeo_que_no_termina_dice_por_que(self):
        # Defecto: silencio después de que el usuario escribió el comando.
        self.mapear(ok=False, motivo="sin_sesion_en_studio", aparcados=4,
                    sin_revisar=[{"video_id": "V1", "titulo": "Banda - V1"}])
        self.assertIn(sp.MOTIVOS_IMPUGNACION["sin_sesion_en_studio"], self.telegram.mensajes[-1]["texto"])


class TestMetalTracker(BaseServicio):
    """Un estreno de metal-tracker se pregunta con Descargar / Saltar; sin carpeta todavía, no hay nada que renderizar."""

    ID = 123
    ALBUM = "Banda - Disco (2026)"
    URL = "https://metal-tracker.com/torrents/info/id/123.html"
    LANZAMIENTO = {
        "banda": "Banda", "album": "Disco", "anio": 2026, "estilo": "Death Metal", "pais": "Suecia",
        "formato": "320 mp3", "tamano": "120.5 MB", "descargas": 1234, "url": URL,
    }
    DESCARGAR, SALTAR = "⬇️ Descargar", "⏭️ Saltar"

    def etiquetas(self, mensaje):
        return [etiqueta for etiqueta, _ in mensaje["botones"]]

    def con_botones(self):
        return [m for m in self.telegram.mensajes if m["botones"]]

    def oferta(self, **extra):
        """Lo que devuelve `buscar` en el turno de metal-tracker."""
        return {
            "ok": True, "fuente": "metal_tracker", "id_metal_tracker": self.ID, "album": self.ALBUM,
            "carpeta": None, "portada": str(self.tmp / "portada_mt.jpg"),
            "captura_busqueda": str(self.tmp / "busqueda.png"), "busqueda": f"{self.ALBUM} (Full Album)",
            "ya_publicados": [], "lista_negra_bandas": [], "turno": "metal_tracker",
            "descargas_metal_tracker": 1234, "lanzamiento": dict(self.LANZAMIENTO), **extra,
        }

    def preguntar_metal_tracker(self, **extra):
        """Lleva el servicio hasta la pregunta del estreno (con otro álbum esperando en la cola)."""
        self.album_en_cola("Otra - Cola")
        self.servicio.paso()
        self.lanzador.terminar("buscar", self.oferta(**extra))
        self.servicio.paso()
        return self.ultima_pregunta()

    def descargar(self, **extra):
        pregunta = self.preguntar_metal_tracker(**extra)
        self.telegram.apretar(pregunta, self.DESCARGAR)
        self.servicio.paso()
        return pregunta

    def bajado(self):
        """El resultado de `descargar_metal_tracker` con éxito: la carpeta final en la cola."""
        carpeta = self.cola / self.ALBUM
        carpeta.mkdir()
        return {"ok": True, "id": self.ID, "album": self.ALBUM, "carpeta": str(carpeta), "log": "/tmp/log"}

    def test_la_pregunta_lleva_la_portada_los_datos_y_solo_dos_botones(self):
        # Defecto: el estreno sale con los botones de un álbum de la cola (Renderizar, Censurar,
        # Eliminar) que necesitan una carpeta que todavía no existe, o sin los datos del lanzamiento.
        pregunta = self.preguntar_metal_tracker()

        self.assertEqual(self.etiquetas(pregunta), [self.DESCARGAR, self.SALTAR])
        self.assertEqual(pregunta["foto"], str(self.tmp / "portada_mt.jpg"))
        lineas = pregunta["texto"].split("\n")
        self.assertIn(self.ALBUM, pregunta["texto"])
        self.assertIn("metal-tracker", pregunta["texto"])
        for dato in ("Death Metal", "Suecia", "320 mp3", "120.5 MB", "1.234", self.URL):
            self.assertTrue(any(dato in linea for linea in lineas), dato)
        # La captura de la búsqueda en YouTube va antes, sin botones, como en cualquier oferta.
        previa = self.telegram.mensajes[-2]
        self.assertEqual((previa["foto"], previa["botones"]), (str(self.tmp / "busqueda.png"), []))
        self.assertIn(self.ALBUM, previa["texto"])

    def test_la_pregunta_no_ofrece_ninguna_accion_que_pida_carpeta(self):
        # Defecto: un botón de la cola (renderizar, censurar, eliminar...) sobre un estreno sin carpeta
        # llegaría a `Path(None)` y tiraría el servicio.
        pregunta = self.preguntar_metal_tracker()

        acciones = {datos.split(":")[0] for _, datos in pregunta["botones"]}
        self.assertEqual(acciones, set(sp.acciones("metal_tracker")))
        self.assertTrue(acciones.isdisjoint({"renderizar", "censurar", "eliminar", "a_la_lista", "subir"}))

    def test_sin_captura_de_busqueda_el_enlace_va_en_la_pregunta(self):
        # Defecto: sin la captura (YouTube sin responder) el usuario no tiene cómo mirar la búsqueda.
        pregunta = self.preguntar_metal_tracker(captura_busqueda=None)

        self.assertIn("youtube.com/results", pregunta["texto"])

    def test_los_datos_que_faltan_no_dejan_lineas_vacias_ni_none(self):
        # Defecto: un lanzamiento sin país o tamaño mostraría «País: None».
        lanzamiento = {**self.LANZAMIENTO, "pais": None, "tamano": None, "descargas": None}
        pregunta = self.preguntar_metal_tracker(lanzamiento=lanzamiento)

        self.assertNotIn("None", pregunta["texto"])
        self.assertNotIn("País", pregunta["texto"])
        self.assertEqual(self.etiquetas(pregunta), [self.DESCARGAR, self.SALTAR])

    def test_descargar_lanza_el_paso_con_el_id_y_lo_dice_en_una_linea(self):
        # Defecto: el botón no hace nada, lanza otro paso, o lo hace sin avisar y el usuario espera a ciegas.
        self.descargar()

        self.assertEqual(self.lanzador.lanzados("descargar_metal_tracker"), [["descargar_metal_tracker", f"--id={self.ID}"]])
        aviso = self.telegram.mensajes[-1]
        self.assertEqual(aviso["botones"], [])
        self.assertIn(self.ALBUM, aviso["texto"])
        self.assertIn("descarg", aviso["texto"].lower())
        self.assertEqual(len(aviso["texto"].splitlines()), 1)
        self.assertEqual(self.telegram.respuestas[-1], sp.AVISO_BOTON["descargar"])

    def test_mientras_baja_no_empieza_otra_oferta(self):
        # Defecto: la descarga dura minutos y el servicio, viendo el hueco libre, lanza `buscar`
        # y ofrece otro álbum encima.
        self.descargar()
        preguntas_antes = len(self.con_botones())
        # La búsqueda adelantada, lanzada con la oferta en pantalla, termina mientras baja: se guarda, no se pregunta.
        self.lanzador.terminar("buscar", self.buscado("Otra - Cola"))
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("buscar")), 2)
        self.assertEqual(len(self.con_botones()), preguntas_antes)
        self.assertEqual(self.servicio.estado["oferta_adelantada"]["album"], "Otra - Cola")
        self.assertEqual(self.lanzador.lanzados("renderizar"), [])

    def test_mientras_la_pregunta_sigue_abierta_no_se_lanza_otro_buscar(self):
        # Defecto: el estreno sin responder no frena la cola y se acumulan ofertas.
        self.preguntar_metal_tracker()
        # La búsqueda adelantada de la oferta siguiente (sin carpeta que excluir) termina con otro álbum.
        self.lanzador.terminar("buscar", self.buscado("Otra - Cola"))
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("buscar"), [["buscar"], ["buscar"]])
        self.assertEqual(len(self.con_botones()), 1)

    def test_al_terminar_la_descarga_sigue_como_un_album_aprobado_sin_otra_pregunta(self):
        # Defecto: el álbum bajado queda esperando otro «¿Ya está publicado?» (S5 pide ninguno), o se
        # renderiza por un camino distinto al de la aprobación y se pierde el alta en `aceptados`.
        self.descargar()
        preguntas_antes = len(self.con_botones())
        resultado = self.bajado()
        self.lanzador.terminar("descargar_metal_tracker", resultado)
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", self.ALBUM]])
        self.assertEqual(self.servicio.estado["aceptados"], [self.ALBUM])
        self.assertEqual(len(self.con_botones()), preguntas_antes)
        # La normal y la adelantada de cuando salió la oferta: terminar la descarga no lanza otra.
        self.assertEqual(self.lanzador.lanzados("buscar").__len__(), 2)

        # Y sigue hasta subir sin preguntar nada más.
        carpeta = self.album_renderizado(self.ALBUM)
        shutil.rmtree(self.cola / self.ALBUM)
        self.lanzador.terminar("renderizar", {"ok": True, "album": self.ALBUM, "carpeta": carpeta})
        self.servicio.paso()
        self.lanzador.terminar("verificar", self.verificado(self.ALBUM))
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("subir"), [["subir", "--carpeta", carpeta]])
        self.assertEqual(len(self.con_botones()), preguntas_antes)

    def test_en_modo_lista_la_oferta_dice_que_lo_suma_a_la_lista(self):
        # Defecto (2026-12-05, «ahorita estoy en modo lista? osea aun estoy creando la lista»): la
        # oferta prometía renderizarlo y subirlo aunque el usuario estuviera armando una lista.
        escribir_en(self.telegram, "/crear_lista")
        self.servicio.paso()

        texto = self.preguntar_metal_tracker()["texto"]

        self.assertIn("lo sumo a la lista", texto)
        self.assertNotIn("lo renderizo y lo subo", texto)

    def test_en_modo_lista_lo_bajado_va_a_la_lista_sin_renderizarse(self):
        # Defecto: el estreno bajado se renderizaba y se subía enseguida, fuera de la lista.
        escribir_en(self.telegram, "/crear_lista")
        self.servicio.paso()
        self.descargar()
        self.assertIn("si sale bien, lo sumo a la lista", self.telegram.mensajes[-1]["texto"])
        # La búsqueda adelantada de la oferta terminó (sin nada) mientras bajaba.
        self.cerrar_adelantada()
        busquedas = len(self.lanzador.lanzados("buscar"))

        self.lanzador.terminar("descargar_metal_tracker", self.bajado())
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("renderizar"), [])
        self.assertEqual((self.servicio.estado["lista"], self.servicio.estado["aceptados"]), ([self.ALBUM], []))
        textos = [m["texto"] for m in self.telegram.mensajes]
        self.assertIn(f"✅ Bajé {self.ALBUM} de metal-tracker y lo sumé a la lista (1).", textos)
        # La búsqueda que sigue armando la lista, lanzada después de la descarga, no lo vuelve a ofrecer.
        self.assertEqual(len(self.lanzador.lanzados("buscar")), busquedas + 1)
        self.assertIn(f"--excluir={self.ALBUM}", self.lanzador.lanzados("buscar")[-1])

    def test_decide_el_modo_en_que_esta_el_servicio_al_terminar_la_descarga(self):
        # Defecto: /crear_lista durante la descarga no cuenta y el álbum se renderiza fuera de la
        # lista que el usuario empezó a armar (lo mismo hace una censura aceptada).
        self.descargar()
        escribir_en(self.telegram, "/crear_lista")
        self.servicio.paso()

        self.lanzador.terminar("descargar_metal_tracker", self.bajado())
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("renderizar"), [])
        self.assertEqual(self.servicio.estado["lista"], [self.ALBUM])

    def test_con_la_gpu_ocupada_el_album_bajado_espera_su_render_aceptado(self):
        # Defecto: el camino nuevo lanza el render encima de un análisis de portada; el de la
        # aprobación común lo deja en `aceptados` y avanzar_album lo renderiza al terminar.
        self.descargar()
        self.lanzador.terminar("descargar_metal_tracker", self.bajado())
        with mock.patch.object(pa, "analisis_en_curso", return_value=True):
            self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("renderizar"), [])
        self.assertEqual(self.servicio.estado["aceptados"], [self.ALBUM])

    def test_una_descarga_que_falla_dice_el_motivo_en_una_linea_y_sigue_con_el_proximo(self):
        # Defecto: el fallo se traga en silencio (el usuario no sabe por qué no llegó el álbum), o
        # el servicio queda esperando una descarga que ya terminó y no vuelve a ofrecer nada.
        casos = {
            "login_fallido": "no aceptó",
            "torrent_invalido": "torrent",
            "qbittorrent_caido": "qBittorrent",
            "qbittorrent_rechazo": "qBittorrent",
            "error_qbittorrent": "qBittorrent",
            "torrent_perdido": "desapareció",
            "sin_semillas": "semillas",
            "tiempo_agotado": "tiempo",
            "sin_archivos": "archivos",
            "sin_conexion": "conexión",
            "lanzamiento_no_existe": "no existe",
            "pagina_ilegible": "leer",
            "lanzamiento_incompleto": "datos",
        }
        for motivo, palabra in casos.items():
            with self.subTest(motivo):
                self.setUp()
                self.descargar()
                self.lanzador.terminar(
                    "descargar_metal_tracker", {"ok": False, "motivo": motivo, "id": self.ID, "log": "/tmp/log"}
                )
                self.servicio.paso()

                aviso = next(m for m in self.telegram.mensajes if m["texto"].startswith("❌"))
                self.assertEqual(aviso["botones"], [])
                self.assertEqual(len(aviso["texto"].splitlines()), 1)
                self.assertIn(self.ALBUM, aviso["texto"])
                self.assertIn(palabra, aviso["texto"])
                self.assertNotIn(motivo, aviso["texto"])
                self.assertEqual(len(self.lanzador.lanzados("buscar")), 2)
                self.assertEqual(self.lanzador.lanzados("renderizar"), [])
                self.assertEqual(self.servicio.estado["aceptados"], [])

    def test_sin_credenciales_dice_que_faltan_las_dos_variables_del_env(self):
        # Defecto: el usuario no sabe qué completar para que funcione la descarga.
        self.descargar()
        self.lanzador.terminar(
            "descargar_metal_tracker",
            {"ok": False, "motivo": "sin_credenciales_metal_tracker", "id": self.ID, "log": "/tmp/log"},
        )
        self.servicio.paso()

        texto = next(m["texto"] for m in self.telegram.mensajes if m["texto"].startswith("❌"))
        for palabra in ("METAL_TRACKER_USUARIO", "METAL_TRACKER_CLAVE", ".env"):
            self.assertIn(palabra, texto)

    def test_todo_fallo_que_guardo_lo_descargado_dice_donde_quedo(self):
        # Defecto: la descarga ya hecha (o el 100 % que qBittorrent no pudo entregar) queda en una
        # carpeta que el usuario no sabe dónde buscar.
        for motivo in ("ya_existe", "no_se_pudo_mover", "sin_archivos", "error_qbittorrent", "tiempo_agotado"):
            with self.subTest(motivo):
                self.setUp()
                self.descargar()
                self.lanzador.terminar(
                    "descargar_metal_tracker",
                    {"ok": False, "motivo": motivo, "id": self.ID, "album": self.ALBUM,
                     "preservado_en": "/mnt/Entretenimiento/metal-tracker/Banda - Disco (2026)", "log": "/tmp/log"},
                )
                self.servicio.paso()

                texto = next(m["texto"] for m in self.telegram.mensajes if m["texto"].startswith("❌"))
                self.assertIn("/mnt/Entretenimiento/metal-tracker/Banda - Disco (2026)", texto)
                self.assertEqual(len(texto.splitlines()), 1)
                self.assertEqual(len(self.lanzador.lanzados("buscar")), 2)

    def test_la_configuracion_y_la_carpeta_de_staging_se_explican_en_palabras(self):
        # Defecto: el aviso muestra el código crudo ("configuracion_invalida") y el usuario no sabe
        # que el problema es la ruta de qBittorrent en config.py o el disco.
        for motivo, palabra in (("configuracion_invalida", "QBITTORRENT_RUTA_HOST"), ("no_se_pudo_preparar", "carpeta")):
            with self.subTest(motivo):
                self.setUp()
                self.descargar()
                self.lanzador.terminar(
                    "descargar_metal_tracker", {"ok": False, "motivo": motivo, "id": self.ID, "album": self.ALBUM}
                )
                self.servicio.paso()

                texto = next(m["texto"] for m in self.telegram.mensajes if m["texto"].startswith("❌"))
                self.assertNotIn(motivo, texto)
                self.assertIn(palabra, texto)

    def test_un_motivo_nuevo_o_sin_respuesta_muestra_el_detalle_o_el_motivo(self):
        # Defecto: un motivo que el servicio no conoce rompe el aviso (KeyError) y frena todo.
        casos = (
            {"ok": False, "motivo": "motivo_nuevo", "detalle": "algo raro", "id": self.ID},
            {"ok": False, "motivo": "sin_respuesta", "codigo": 1, "log": "/tmp/log"},
        )
        for numero, resultado in enumerate(casos):
            with self.subTest(numero):
                self.setUp()
                self.descargar()
                self.lanzador.terminar("descargar_metal_tracker", resultado)
                self.servicio.paso()

                texto = next(m["texto"] for m in self.telegram.mensajes if m["texto"].startswith("❌"))
                self.assertIn(resultado.get("detalle") or resultado["motivo"], texto)
                self.assertEqual(len(self.lanzador.lanzados("buscar")), 2)

    def test_un_exito_sin_carpeta_no_renderiza_nada(self):
        # Defecto: un resultado ok sin carpeta lanzaría `renderizar --carpeta None`.
        self.descargar()
        self.lanzador.terminar("descargar_metal_tracker", {"ok": True, "id": self.ID, "log": "/tmp/log"})
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("renderizar"), [])
        self.assertEqual(self.servicio.estado["aceptados"], [])
        self.assertTrue(any(m["texto"].startswith("❌") for m in self.telegram.mensajes))

    def test_saltar_lanza_el_paso_con_el_id_y_despues_busca_el_proximo(self):
        # Defecto: el estreno saltado no se anota (vuelve a ofrecerse) o el servicio no sigue con el próximo.
        pregunta = self.preguntar_metal_tracker()
        self.telegram.apretar(pregunta, self.SALTAR)
        self.servicio.paso()

        self.assertEqual(self.lanzador.lanzados("saltar_metal_tracker"), [["saltar_metal_tracker", f"--id={self.ID}"]])
        self.assertEqual(self.lanzador.lanzados("descargar_metal_tracker"), [])
        # Hasta que el salto queda anotado no se pregunta por el próximo ni sale otro `buscar`: la
        # adelantada (lanzada con la oferta en pantalla) termina y se guarda.
        self.lanzador.terminar("buscar", self.buscado("Otra - Cola"))
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 2)
        self.assertEqual(self.servicio.estado["preguntas"], {})

        self.lanzador.terminar("saltar_metal_tracker", {"ok": True, "id": self.ID})
        self.servicio.paso()

        # Anotado el salto sale lo que ya estaba buscado, sin un `buscar` normal en el medio.
        self.assertEqual([p["album"] for p in self.servicio.estado["preguntas"].values()], ["Otra - Cola"])
        self.assertEqual(self.lanzador.lanzados("buscar")[2], ["buscar", "--excluir=Otra - Cola"])
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 3)

    def test_saltar_con_la_busqueda_adelantada_vacia_sigue_con_un_buscar_normal(self):
        # Defecto: dar por buena una búsqueda adelantada que no trajo nada y quedarse sin ofrecer más tras el salto.
        pregunta = self.preguntar_metal_tracker()
        self.cerrar_adelantada()
        self.telegram.apretar(pregunta, self.SALTAR)
        self.servicio.paso()
        self.servicio.paso()
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 2)

        self.lanzador.terminar("saltar_metal_tracker", {"ok": True, "id": self.ID})
        self.servicio.paso()

        self.assertEqual(len(self.lanzador.lanzados("buscar")), 3)
        self.assertEqual(self.lanzador.lanzados("buscar")[2], ["buscar"])

    def test_si_no_se_pudo_anotar_el_salto_avisa_y_sigue(self):
        # Defecto: el `saltar` que falla tira el servicio (no hay handler) o lo deja sin ofrecer nada.
        pregunta = self.preguntar_metal_tracker()
        self.cerrar_adelantada()
        self.telegram.apretar(pregunta, self.SALTAR)
        self.servicio.paso()
        self.lanzador.terminar(
            "saltar_metal_tracker", {"ok": False, "motivo": "no_se_pudo_anotar", "id": self.ID, "detalle": "disco lleno"}
        )
        self.servicio.paso()

        self.assertIn("disco lleno", self.telegram.mensajes[-1]["texto"])
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 3)

    def test_la_pregunta_abierta_sobrevive_un_reinicio_y_se_puede_contestar(self):
        # Defecto: el estreno ofrecido se pierde con el reinicio (nadie lo vuelve a preguntar porque
        # buscar ya lo anotó como ofrecido) o los botones viejos dejan de andar.
        pregunta = self.preguntar_metal_tracker()
        self.servicio = self.nuevo_servicio()
        mensajes = len(self.telegram.mensajes)
        self.servicio.paso()

        (guardada,) = self.servicio.estado["preguntas"].values()
        self.assertEqual(guardada["tipo"], "metal_tracker")
        self.assertEqual(len(self.telegram.mensajes), mensajes)  # no se manda dos veces
        # Sigue frenando la cola: lo único nuevo es la búsqueda adelantada que murió con el reinicio.
        self.assertEqual(len(self.lanzador.lanzados("buscar")), 3)

        self.telegram.apretar(pregunta, self.DESCARGAR)
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("descargar_metal_tracker"), [["descargar_metal_tracker", f"--id={self.ID}"]])

    def test_una_pregunta_sin_enviar_sale_al_reiniciar_con_los_dos_botones(self):
        # Defecto: el estreno que no llegó a Telegram (sin red) no se manda tras el reinicio.
        self.telegram.falla = None
        with mock.patch.object(self.telegram, "mandar", side_effect=sp.ErrorTelegram("sin red")):
            self.album_en_cola("Otra - Cola")
            self.servicio.paso()
            self.lanzador.terminar("buscar", self.oferta())
            self.servicio.revisar_tareas()
        self.servicio = self.nuevo_servicio()

        self.assertEqual(self.etiquetas(self.ultima_pregunta()), [self.DESCARGAR, self.SALTAR])

    def test_crear_lista_no_toca_la_pregunta_del_estreno(self):
        # Defecto: /crear_lista rearma las preguntas abiertas con su carpeta; sin carpeta, tira el servicio.
        pregunta = self.preguntar_metal_tracker()
        escribir_en(self.telegram, "/crear_lista")
        self.servicio.paso()

        (guardada,) = self.servicio.estado["preguntas"].values()
        self.assertEqual(guardada["tipo"], "metal_tracker")
        self.assertEqual(self.etiquetas(self.ultima_pregunta()), [self.DESCARGAR, self.SALTAR])
        self.assertEqual(self.ultima_pregunta()["texto"], pregunta["texto"])

    def test_un_reinicio_a_mitad_de_la_descarga_avisa_y_no_la_relanza(self):
        # Defecto: tras el reinicio el servicio olvida en silencio la descarga que el usuario aprobó
        # (o la relanza y duplica el torrent en qBittorrent).
        self.descargar()
        self.servicio = self.nuevo_servicio()

        self.assertIn(self.ALBUM, self.telegram.mensajes[-1]["texto"])
        self.assertIn("reinici", self.telegram.mensajes[-1]["texto"])
        self.assertEqual(len(self.lanzador.lanzados("descargar_metal_tracker")), 1)
        self.assertIsNone(self.servicio.estado["descargando_metal_tracker"])

    def test_una_oferta_de_la_cola_sigue_igual_junto_a_la_de_metal_tracker(self):
        # Defecto: tocar tras_buscar para el estreno cambia la pregunta de un álbum de la cola.
        _, pregunta = self.preguntar_antes_de_renderizar("Banda - Cola")

        self.assertEqual(
            self.etiquetas(pregunta), ["✅ Renderizar y subir", "🔞 Censurar", "🗑 Eliminar (ya está publicado)"]
        )
        self.telegram.apretar(pregunta, "✅ Renderizar y subir")
        self.servicio.paso()
        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", "Banda - Cola"]])
        self.assertEqual(self.servicio.estado["aceptados"], ["Banda - Cola"])

    def test_la_descarga_larga_no_se_corta_solo_se_avisa_pasadas_las_horas_del_paso(self):
        # Defecto: el límite de 30 min de los pasos comunes avisa «lleva demasiado» a media descarga
        # que puede durar horas (qBittorrent espera hasta 6 h).
        self.assertGreaterEqual(sp.limite_del_paso("descargar_metal_tracker"), 6 * 3600)
        self.assertNotIn("descargar_metal_tracker", sp.PASOS_CORTABLES)


class TestOfertaAdelantada(BaseServicio):
    """Con una oferta en pantalla, la búsqueda de la siguiente ya corre: al contestar sale al instante."""

    UNO, DOS, TRES = "Banda - Uno", "Banda - Dos", "Banda - Tres"
    ID, ALBUM_MT = 123, "Estreno - Disco (2026)"
    ELIMINAR = "🗑 Eliminar (ya está publicado)"

    def estreno(self, **extra):
        """Lo que devuelve `buscar` en el turno de metal-tracker."""
        return {
            "ok": True, "fuente": "metal_tracker", "id_metal_tracker": self.ID, "album": self.ALBUM_MT,
            "carpeta": None, "portada": str(self.tmp / "portada_mt.jpg"),
            "captura_busqueda": str(self.tmp / "busqueda.png"), "busqueda": f"{self.ALBUM_MT} (Full Album)",
            "ya_publicados": [], "lista_negra_bandas": [], "turno": "metal_tracker",
            "descargas_metal_tracker": 1234, "lanzamiento": {"banda": "Estreno", "album": "Disco", "anio": 2026},
            **extra,
        }

    def en_pantalla(self, modo_lista=False):
        """Uno en pantalla (con Dos y Tres esperando en la cola); la búsqueda adelantada queda corriendo."""
        if modo_lista:
            escribir_en(self.telegram, "/crear_lista")
        for nombre in (self.DOS, self.TRES):
            self.album_en_cola(nombre)
        _, pregunta = self.preguntar_antes_de_renderizar(self.UNO, dejar_adelantada=True)
        return pregunta

    def adelantada(self, resultado):
        """Termina la búsqueda adelantada con ese resultado y deja pasar un ciclo."""
        self.lanzador.terminar("buscar", resultado)
        self.servicio.paso()

    def contestar(self, pregunta, etiqueta, ciclos=2):
        self.telegram.apretar(pregunta, etiqueta)
        for _ in range(ciclos):
            self.servicio.paso()

    def preguntas_abiertas(self):
        return [(p["tipo"], p.get("album")) for p in self.servicio.estado["preguntas"].values()]

    def etiquetas(self, mensaje):
        return [etiqueta for etiqueta, _ in mensaje["botones"]]

    def buscares(self):
        return self.lanzador.lanzados("buscar")

    def eliminar_lo_que_esta_en_pantalla(self, pregunta):
        """Eliminar y esperar a que termine el borrado: el paso del usuario ya no frena nada."""
        self.contestar(pregunta, self.ELIMINAR)
        self.lanzador.terminar("eliminar", {"ok": True, "album": self.UNO, "papelera": "/p/x"})
        self.servicio.paso()

    # -- cuándo se lanza -------------------------------------------------------

    def test_con_una_oferta_en_pantalla_ya_se_busca_la_siguiente_sin_repetir_ese_album(self):
        # Defecto: sin lanzarla por adelantado, el usuario espera el `buscar` (4 s, a veces 45 s) después de
        # cada respuesta; y sin excluir el álbum en pantalla, la búsqueda devolvería ese mismo.
        self.en_pantalla()

        self.assertEqual(self.buscares(), [["buscar"], ["buscar", f"--excluir={self.UNO}"]])

    def test_la_busqueda_adelantada_sigue_el_aleatorio_y_la_lista_ademas_del_album_en_pantalla(self):
        # Defecto: perder `--aleatorio` o los álbumes de la lista haría que la oferta adelantada repitiera
        # uno ya aprobado o rompiera el orden que el usuario eligió.
        self.servicio.estado["aleatorio"] = True
        self.servicio.estado["lista"] = ["Banda - De la lista"]
        self.en_pantalla()

        self.assertEqual(
            self.buscares()[1],
            ["buscar", "--aleatorio", "--excluir=Banda - De la lista", f"--excluir={self.UNO}"],
        )

    def test_no_se_adelanta_la_busqueda_mientras_corre_un_render(self):
        # Defecto: un `buscar` (Brave y YouTube) encima de un render que mueve el mp4 a Renderizando/.
        self.sin_adelanto_con("render_en_curso")

    def test_no_se_adelanta_la_busqueda_mientras_corre_un_analisis_de_portada(self):
        # Defecto: un `buscar` encima del análisis de portada que ya ocupa unos 17 GB de la GPU.
        self.sin_adelanto_con("analisis_en_curso")

    def test_no_se_adelanta_la_busqueda_mientras_corre_una_narracion(self):
        # Defecto: un `buscar` encima de la narración de los videos por país que tiene la GPU.
        self.sin_adelanto_con("narracion_en_curso")

    def sin_adelanto_con(self, guardia):
        """Uno sale en pantalla con `guardia` activa: no se adelanta nada hasta que se libera."""
        for nombre in (self.UNO, self.DOS):
            self.album_en_cola(nombre)
        self.servicio.paso()
        with mock.patch.object(pa, guardia, return_value=True):
            self.lanzador.terminar("buscar", self.buscado(self.UNO))
            for _ in range(3):
                self.servicio.paso()
            self.assertEqual(len(self.buscares()), 1)
        self.servicio.paso()
        self.assertEqual(self.buscares()[1], ["buscar", f"--excluir={self.UNO}"])

    def test_no_se_adelanta_la_busqueda_durante_la_pausa_de_albumes(self):
        # Defecto: saltarse la pausa que dejó un `buscar` fallido solo porque hay una oferta en pantalla.
        self.album_en_cola(self.UNO)
        self.servicio.paso()
        self.servicio.album_pausado_hasta = self.servicio.reloj() + 1000
        self.lanzador.terminar("buscar", self.buscado(self.UNO))
        for _ in range(3):
            self.servicio.paso()
        self.assertEqual(len(self.buscares()), 1)
        self.servicio.album_pausado_hasta = 0.0
        self.servicio.paso()
        self.assertEqual(len(self.buscares()), 2)

    def test_no_se_adelanta_la_busqueda_con_el_limite_del_canal_alcanzado(self):
        # Defecto: buscar más álbumes con el límite diario de YouTube alcanzado: nada puede avanzar.
        self.album_en_cola(self.UNO)
        self.servicio.paso()
        self.servicio.estado["limite_canal"] = {"carpeta": str(self.cola / "Otra"), "hasta": self.ahora + 1000}
        self.lanzador.terminar("buscar", self.buscado(self.UNO))
        for _ in range(3):
            self.servicio.paso()
        self.assertEqual(len(self.buscares()), 1)

    def test_con_la_cola_vacia_no_se_adelanta_nada(self):
        # Defecto: lanzar `buscar` sin álbumes que buscar detrás de un estreno (el `buscar` normal tampoco
        # sale con la cola vacía: avisa que no quedan).
        self.album_en_cola(self.UNO)
        self.servicio.paso()
        shutil.rmtree(self.cola / self.UNO)
        self.adelantada(self.estreno())
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.preguntas_abiertas(), [("metal_tracker", self.ALBUM_MT)])
        self.assertEqual(len(self.buscares()), 1)

    def test_crear_lista_con_la_busqueda_adelantada_corriendo_no_lanza_otra_encima(self):
        # Defecto: /crear_lista vuelve a preguntar la oferta con otro id: sin mirar los pasos en curso, se
        # lanzaría un segundo `buscar` a la vez (dos ofertas y el turno de la cola gastado dos veces).
        self.en_pantalla()
        escribir_en(self.telegram, "/crear_lista")
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.preguntas_abiertas(), [("lista", self.UNO)])
        self.assertEqual(len(self.buscares()), 2)
        self.adelantada(self.buscado(self.DOS))
        self.assertEqual(self.servicio.estado["oferta_adelantada"]["album"], self.DOS)

    def test_no_se_adelanta_la_busqueda_mientras_sube_un_album(self):
        # Defecto: un `buscar` encima de una subida en curso con una oferta abierta (el render del siguiente
        # sí se adelanta durante la subida; la búsqueda no).
        self.album_en_cola(self.UNO)
        self.servicio.lanzar_paso("subir", "--carpeta", str(self.renderizando / "Otro"))
        self.servicio.preguntar_por_album(self.UNO, str(self.cola / self.UNO), None, [], "")
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.buscares(), [])
        self.lanzador.terminar("subir", {"ok": False, "motivo": "sin_credenciales"})
        self.servicio.paso()
        self.assertEqual(self.buscares(), [["buscar", f"--excluir={self.UNO}"]])

    def test_detras_de_la_pregunta_de_subir_no_se_adelanta_nada(self):
        # Defecto: adelantar detrás de «¿Lo subo?», que frena la cola por otra razón y no es una oferta.
        self.album_en_cola(self.DOS)
        self.pedir_aprobacion()
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.buscares(), [])

    def test_detras_de_fin_lista_no_se_adelanta_nada(self):
        # Defecto: adelantar detrás de la pregunta final de la lista (▶️ Renderizar la lista).
        self.album_en_cola(self.DOS)
        self.servicio.estado.update(modo_lista=True, lista=[self.DOS])
        self.servicio.preguntar("fin_lista", "📭 No quedan más álbumes. En la lista hay 1 álbum.")
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.buscares(), [])

    # -- cuando llega -------------------------------------------------------------

    def test_la_oferta_adelantada_que_llega_con_la_pregunta_abierta_no_pregunta_y_queda_guardada(self):
        # Defecto: preguntar por la siguiente con la anterior sin contestar (dos ofertas a la vez),
        # o perder el resultado que `buscar` ya pagó (turno gastado, ids de metal-tracker ofrecidos).
        self.en_pantalla()
        mensajes = len(self.telegram.mensajes)
        self.adelantada(self.buscado(self.DOS))
        self.servicio.paso()

        self.assertEqual(self.preguntas_abiertas(), [("renderizar", self.UNO)])
        self.assertEqual(len(self.telegram.mensajes), mensajes)
        self.assertEqual(self.servicio.estado["oferta_adelantada"]["album"], self.DOS)
        self.assertEqual(len(self.buscares()), 2)

    def test_lo_apartado_por_la_busqueda_adelantada_se_avisa_al_llegar_y_no_otra_vez_al_mostrarla(self):
        # Defecto: dejar el aviso de «Aparté X: ya está en YouTube» para cuando se muestre la oferta
        # (minutos después), o repetirlo al mostrarla.
        pregunta = self.en_pantalla()
        self.adelantada(self.buscado(
            self.DOS,
            ya_en_youtube=[{"album": "Banda - Roto (2020)", "video": "Banda - Roto (Full Album)", "duracion": "40:00", "destino": "x"}],
        ))

        avisos = [m["texto"] for m in self.telegram.mensajes if "Aparté Banda - Roto" in m["texto"]]
        self.assertEqual(len(avisos), 1)
        self.eliminar_lo_que_esta_en_pantalla(pregunta)
        self.assertIn(("renderizar", self.DOS), self.preguntas_abiertas())
        self.assertEqual(len([m for m in self.telegram.mensajes if "Aparté Banda - Roto" in m["texto"]]), 1)

    def test_una_busqueda_adelantada_fallida_por_falta_de_albumes_no_avisa_no_pausa_y_no_guarda_nada(self):
        # Defecto: el «no quedan álbumes» (fin_lista) saliendo con la oferta anterior aún en pantalla:
        # dos preguntas frenando a la vez, y la búsqueda repetida en cada vuelta.
        pregunta = self.en_pantalla(modo_lista=True)
        self.servicio.estado["lista"] = ["Banda - Aprobada"]
        mensajes = len(self.telegram.mensajes)
        self.adelantada({"ok": False, "motivo": "sin_albumes", "ya_publicados": []})
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(self.preguntas_abiertas(), [("lista", self.UNO)])
        self.assertEqual(len(self.telegram.mensajes), mensajes)
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])
        self.assertEqual(self.servicio.album_pausado_hasta, 0.0)
        self.assertEqual(len(self.buscares()), 2)
        # Al contestar sigue como siempre: el `buscar` normal y, si no hay más, su fin_lista.
        self.contestar(pregunta, "➕ A la lista")
        self.assertEqual(len(self.buscares()), 3)
        self.lanzador.terminar("buscar", {"ok": False, "motivo": "sin_albumes", "ya_publicados": []})
        self.servicio.paso()
        self.assertEqual([tipo for tipo, _ in self.preguntas_abiertas()], ["fin_lista"])

    def test_una_busqueda_adelantada_fallida_por_otro_motivo_no_avisa_ni_pausa_la_cola(self):
        # Defecto: «Reintento en 30 min» y la pausa de media hora por un `buscar` que ni se necesitaba
        # todavía, con la oferta anterior en pantalla (y el render de la lista frenado por esa pausa).
        self.en_pantalla()
        mensajes = len(self.telegram.mensajes)
        self.adelantada({"ok": False, "motivo": "sin_conexion", "log": "/tmp/log"})
        for _ in range(3):
            self.servicio.paso()

        self.assertEqual(len(self.telegram.mensajes), mensajes)
        self.assertEqual(self.servicio.album_pausado_hasta, 0.0)
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])
        self.assertEqual(len(self.buscares()), 2)

    def test_sin_oferta_abierta_la_busqueda_pregunta_al_llegar_como_siempre(self):
        # Defecto: retener también el resultado del `buscar` normal (sin oferta en pantalla) y que la
        # pregunta salga un ciclo tarde o nunca.
        self.album_en_cola(self.UNO)
        self.servicio.paso()
        self.lanzador.terminar("buscar", self.buscado(self.UNO))
        self.servicio.revisar_tareas()

        self.assertEqual(self.preguntas_abiertas(), [("renderizar", self.UNO)])
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])

    def test_una_adelantada_fallida_que_llega_con_la_oferta_ya_contestada_pregunta_fin_lista_sin_repetir_la_busqueda(self):
        # Defecto (R4-002): con la oferta ya contestada y el servicio esperando solo a esta búsqueda, el
        # fallo se tiraba en silencio y salía un segundo `buscar` completo: el usuario esperaba el doble.
        pregunta = self.en_pantalla(modo_lista=True)
        self.servicio.estado["lista"] = ["Banda - Aprobada"]
        self.contestar(pregunta, "➕ A la lista")
        self.assertEqual(self.preguntas_abiertas(), [])
        self.assertEqual(len(self.buscares()), 2)

        self.adelantada({"ok": False, "motivo": "sin_albumes", "ya_publicados": []})

        self.assertEqual([tipo for tipo, _ in self.preguntas_abiertas()], ["fin_lista"])
        self.assertIn("No quedan más álbumes", self.ultima_pregunta()["texto"])
        for _ in range(3):
            self.servicio.paso()
        self.assertEqual(len(self.buscares()), 2)

    def test_una_adelantada_fallida_que_llega_con_la_oferta_ya_contestada_avisa_y_pausa_como_un_buscar_normal(self):
        # Defecto (R4-002): un timeout o un error de conexión de la búsqueda adelantada no llegaba nunca al
        # usuario cuando ya había contestado: sin aviso, sin pausa de 30 min, y otro `buscar` encima.
        pregunta = self.en_pantalla()
        self.eliminar_lo_que_esta_en_pantalla(pregunta)
        # Queda el aviso de «Deshacer», que no frena nada: ninguna pregunta de oferta abierta.
        self.assertEqual([tipo for tipo, _ in self.preguntas_abiertas() if tipo in sp.PREGUNTAS_QUE_FRENAN], [])
        self.assertEqual(len(self.buscares()), 2)

        self.adelantada({"ok": False, "motivo": "tiempo_agotado", "log": "/tmp/log"})

        self.assertIn("No pude buscar el próximo álbum (tiempo_agotado)", self.telegram.mensajes[-1]["texto"])
        self.assertGreater(self.servicio.album_pausado_hasta, self.servicio.reloj())
        for _ in range(3):
            self.servicio.paso()
        self.assertEqual(len(self.buscares()), 2)

    def test_una_adelantada_fallida_que_llega_con_otro_paso_del_album_en_marcha_sigue_en_silencio(self):
        # Defecto: avisar y pausar 30 min por una búsqueda que no hacía falta todavía mientras el álbum
        # aceptado se renderiza: la pausa frenaría su verificación y su subida.
        pregunta = self.en_pantalla()
        self.contestar(pregunta, "✅ Renderizar y subir", ciclos=1)
        mensajes = len(self.telegram.mensajes)

        self.adelantada({"ok": False, "motivo": "tiempo_agotado", "log": "/tmp/log"})

        self.assertEqual(len(self.telegram.mensajes), mensajes)
        self.assertEqual(self.servicio.album_pausado_hasta, 0.0)
        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", self.UNO]])

    def test_una_adelantada_exitosa_que_llega_con_la_oferta_ya_contestada_se_pregunta_en_ese_mismo_ciclo(self):
        # Defecto (R4-002, lado exitoso): retener la oferta ya pagada, o repetir el `buscar`, cuando no hay
        # ninguna pregunta de oferta abierta y el servicio solo la esperaba.
        pregunta = self.en_pantalla(modo_lista=True)
        self.contestar(pregunta, "➕ A la lista")
        self.assertEqual(self.preguntas_abiertas(), [])
        gastadas = len(self.buscares())

        self.adelantada(self.buscado(
            self.DOS,
            ya_en_youtube=[{"album": "Banda - Roto (2020)", "video": "Banda - Roto (Full Album)", "duracion": "40:00", "destino": "x"}],
        ))

        self.assertEqual(self.ultima_pregunta()["texto"].splitlines()[0], self.DOS)
        self.assertIn(("lista", self.DOS), self.preguntas_abiertas())
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])
        self.assertEqual(len([m for m in self.telegram.mensajes if "Aparté Banda - Roto" in m["texto"]]), 1)
        # Detrás de la oferta nueva sale su propia búsqueda adelantada, y ninguna normal de más.
        self.assertEqual(len(self.buscares()), gastadas + 1)
        self.assertEqual(self.buscares()[-1], ["buscar", f"--excluir={self.UNO}", f"--excluir={self.DOS}"])

    # -- una adelantada que termina sin pasar por tras_buscar --------------------------

    def contestar_y_fallar_la_buscar_normal(self, pregunta):
        """Contesta con ➕ y deja que la `buscar` normal que sigue falle sin álbumes: en modo lista pregunta fin_lista."""
        self.contestar(pregunta, "➕ A la lista")
        self.lanzador.terminar("buscar", {"ok": False, "motivo": "sin_albumes", "ya_publicados": []})
        self.servicio.paso()
        self.assertEqual([tipo for tipo, _ in self.preguntas_abiertas()], ["fin_lista"])
        self.assertIn("No quedan más álbumes", self.ultima_pregunta()["texto"])

    def oferta_con_la_adelantada_sin_lanzar(self):
        """Uno en pantalla, en modo lista, y el lanzamiento de la búsqueda adelantada falla; devuelve su pregunta."""
        escribir_en(self.telegram, "/crear_lista")
        for nombre in (self.UNO, self.DOS):
            self.album_en_cola(nombre)
        self.servicio.paso()

        def sin_lanzar(argumentos):
            raise OSError("no se pudo lanzar")

        self.servicio.lanzar = sin_lanzar
        self.lanzador.terminar("buscar", self.buscado(self.UNO))
        with self.assertRaises(OSError):
            self.servicio.paso()
        self.servicio.lanzar = self.lanzador
        return self.ultima_pregunta()

    def test_una_adelantada_cuyo_lanzamiento_fallo_no_convierte_en_adelantada_a_la_buscar_normal_que_falla(self):
        # Defecto (R3-006): la marca de «adelantada» se ponía antes de lanzar y solo la borraba `tras_buscar`:
        # el lanzamiento fallido la dejaba puesta y el fallo de la siguiente `buscar` normal se tragaba
        # sin aviso (sin fin_lista, sin pausa).
        pregunta = self.oferta_con_la_adelantada_sin_lanzar()
        self.assertEqual(self.buscares(), [["buscar"]])

        self.contestar_y_fallar_la_buscar_normal(pregunta)

        self.assertEqual(len(self.buscares()), 2)

    def test_una_adelantada_cuyo_lanzamiento_fallo_no_retiene_el_exito_de_la_buscar_normal(self):
        # Defecto (R3-006): el resultado de la `buscar` normal se guardaba como adelantado en vez de
        # preguntarse al llegar.
        pregunta = self.oferta_con_la_adelantada_sin_lanzar()
        self.contestar(pregunta, "➕ A la lista")

        self.lanzador.terminar("buscar", self.buscado(self.DOS))
        self.servicio.revisar_tareas()

        self.assertIn(("lista", self.DOS), self.preguntas_abiertas())
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])

    def test_una_adelantada_que_sale_de_las_tareas_sin_que_su_manejador_termine_no_marca_la_buscar_normal(self):
        # Defecto (R3-006): un error en `tras_buscar` antes de limpiar la marca (aquí al avisar lo apartado)
        # dejaba la tarea fuera de la lista y la marca puesta para siempre.
        pregunta = self.en_pantalla(modo_lista=True)
        self.lanzador.terminar("buscar", self.buscado(self.DOS))
        with mock.patch.object(self.servicio, "avisar_lo_apartado", side_effect=KeyError("album")):
            with self.assertRaises(KeyError):
                self.servicio.paso()
        self.assertEqual(self.servicio.tareas, [])

        self.contestar_y_fallar_la_buscar_normal(pregunta)

    def test_una_adelantada_cortada_por_el_limite_de_tiempo_no_marca_la_buscar_normal(self):
        # Defecto (R3-006), en el camino de corte que sí existe: tras `tiempo_agotado` la siguiente
        # `buscar` normal debe avisar sus fallos como siempre.
        self.tiempo = 1000.0
        self.servicio.reloj = lambda: self.tiempo
        pregunta = self.en_pantalla(modo_lista=True)
        adelantada = self.lanzador.procesos[-1]
        # Cortado, el proceso ya no cuenta como corriendo para `LanzadorFalso.terminar`.
        adelantada.cortar = lambda: setattr(adelantada, "salida", {"ok": False})
        mensajes = len(self.telegram.mensajes)
        self.tiempo += sp.limite_del_paso("buscar") + 1
        self.servicio.paso()

        self.assertEqual(self.servicio.tareas, [])
        self.assertEqual(len(self.telegram.mensajes), mensajes)
        self.assertEqual(self.servicio.album_pausado_hasta, 0.0)
        self.contestar_y_fallar_la_buscar_normal(pregunta)

    # -- cuándo se muestra -----------------------------------------------------------

    def test_al_contestar_sale_la_adelantada_en_el_ciclo_siguiente_sin_otro_buscar_normal(self):
        # Defecto: tras ➕ el servicio lanzaba su `buscar` recién entonces y el usuario esperaba 4 s o más.
        pregunta = self.en_pantalla(modo_lista=True)
        self.adelantada(self.buscado(self.DOS))
        self.contestar(pregunta, "➕ A la lista")

        siguiente = self.ultima_pregunta()
        self.assertEqual(siguiente["texto"].splitlines()[0], self.DOS)
        self.assertEqual(self.etiquetas(siguiente)[0], "➕ A la lista")
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])
        # La normal del inicio, la adelantada detrás de Uno, y la adelantada detrás de Dos (ya excluyéndolo).
        self.assertEqual(len(self.buscares()), 3)
        self.assertEqual(self.buscares()[2], ["buscar", f"--excluir={self.UNO}", f"--excluir={self.DOS}"])

    def test_al_eliminar_la_adelantada_sale_apenas_termina_el_borrado_y_no_antes(self):
        # Defecto: mostrar la siguiente oferta con el `eliminar` aún moviendo carpetas, o esperar al
        # próximo `buscar` cuando ya había una oferta lista.
        pregunta = self.en_pantalla()
        self.adelantada(self.buscado(self.DOS))
        self.contestar(pregunta, self.ELIMINAR)

        self.assertEqual(self.preguntas_abiertas(), [])
        self.lanzador.terminar("eliminar", {"ok": True, "album": self.UNO, "papelera": "/p/x"})
        self.servicio.paso()

        self.assertIn(("renderizar", self.DOS), self.preguntas_abiertas())
        self.assertEqual(len(self.buscares()), 3)
        self.assertIn(f"--excluir={self.DOS}", self.buscares()[2])

    def test_si_la_busqueda_adelantada_sigue_corriendo_al_contestar_se_espera_y_sale_al_llegar(self):
        # Defecto: lanzar un segundo `buscar` encima del que corre (dos ofertas, turno gastado dos veces),
        # o dejar la oferta sin mostrar cuando por fin llega.
        pregunta = self.en_pantalla(modo_lista=True)
        self.assertEqual(len(self.buscares()), 2)
        self.contestar(pregunta, "➕ A la lista")

        self.assertEqual(len(self.buscares()), 2)
        self.assertEqual(self.preguntas_abiertas(), [])
        self.adelantada(self.buscado(self.DOS))

        self.assertIn(("lista", self.DOS), self.preguntas_abiertas())

    def test_la_oferta_adelantada_sobrevive_a_un_reinicio_y_sale_al_contestar(self):
        # Defecto: guardar la oferta solo en memoria: un reinicio la pierde, y el turno de la cola y los
        # ids de metal-tracker ya quedaron gastados en `buscar`.
        pregunta = self.en_pantalla(modo_lista=True)
        self.adelantada(self.buscado(self.DOS))
        self.servicio = self.nuevo_servicio()

        self.assertEqual(self.servicio.estado["oferta_adelantada"]["album"], self.DOS)
        self.contestar(pregunta, "➕ A la lista")

        self.assertIn(("lista", self.DOS), self.preguntas_abiertas())
        self.assertEqual(len(self.buscares()), 3)
        self.assertIn(f"--excluir={self.DOS}", self.buscares()[2])

    def test_una_oferta_adelantada_cuya_carpeta_desaparecio_se_descarta_y_se_busca_de_nuevo(self):
        # Defecto: preguntar por un álbum que ya no existe (el render o el borrado fallarían sobre una
        # carpeta fantasma) en vez de buscar otro.
        pregunta = self.en_pantalla(modo_lista=True)
        self.adelantada(self.buscado(self.DOS))
        shutil.rmtree(self.cola / self.DOS)
        self.contestar(pregunta, "➕ A la lista")

        self.assertEqual(self.preguntas_abiertas(), [])
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])
        self.assertEqual(len(self.buscares()), 3)
        self.assertEqual(self.buscares()[2], ["buscar", f"--excluir={self.UNO}"])

    def test_una_oferta_adelantada_que_mientras_tanto_entro_en_la_lista_se_descarta(self):
        # Defecto: ofrecer otra vez un álbum que ya está aprobado en la lista (por ejemplo, un estreno que
        # terminó de bajar mientras `buscar` recorría la cola) y renderizarlo dos veces.
        pregunta = self.en_pantalla(modo_lista=True)
        self.adelantada(self.buscado(self.DOS))
        self.servicio.estado["lista"].append(self.DOS)
        self.contestar(pregunta, "➕ A la lista")

        self.assertEqual(self.preguntas_abiertas(), [])
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])
        self.assertEqual(len(self.buscares()), 3)

    def test_una_oferta_adelantada_ilegible_en_el_estado_se_descarta_y_no_tumba_el_servicio(self):
        # Defecto: un estado a medio escribir (sin la carpeta del álbum) hace caer el servicio en cada
        # arranque, siempre con la misma oferta guardada.
        pregunta = self.en_pantalla(modo_lista=True)
        self.cerrar_adelantada()
        self.servicio.estado["oferta_adelantada"] = {"ok": True, "album": self.DOS}
        self.contestar(pregunta, "➕ A la lista")

        self.assertIsNone(self.servicio.estado["oferta_adelantada"])
        self.assertEqual(self.preguntas_abiertas(), [])
        self.assertEqual(len(self.buscares()), 3)

    def test_el_estreno_adelantado_sale_con_descargar_y_saltar(self):
        # Defecto: tratar la oferta adelantada como un álbum de la cola (botones de render sobre una
        # carpeta que no existe) cuando es un estreno de metal-tracker.
        pregunta = self.en_pantalla()
        self.adelantada(self.estreno())
        self.eliminar_lo_que_esta_en_pantalla(pregunta)

        self.assertIn(("metal_tracker", self.ALBUM_MT), self.preguntas_abiertas())
        self.assertEqual(self.etiquetas(self.ultima_pregunta()), ["⬇️ Descargar", "⏭️ Saltar"])

    def test_un_estreno_adelantado_que_ya_se_estaba_bajando_se_descarta(self):
        # Defecto: ofrecer ⬇️ Descargar sobre un estreno que ya baja (duplica el torrent en qBittorrent).
        pregunta = self.en_pantalla()
        self.adelantada(self.estreno())
        self.servicio.estado["descargando_metal_tracker"] = {"id": self.ID, "album": self.ALBUM_MT}
        self.eliminar_lo_que_esta_en_pantalla(pregunta)

        self.assertNotIn(("metal_tracker", self.ALBUM_MT), self.preguntas_abiertas())
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])
        self.assertEqual(len(self.buscares()), 3)

    def test_un_estreno_adelantado_que_ya_esta_en_la_cola_se_descarta(self):
        # Defecto: ofrecer descargar un estreno cuya carpeta ya está en la cola (se bajó mientras tanto).
        pregunta = self.en_pantalla()
        self.adelantada(self.estreno())
        self.album_en_cola(self.ALBUM_MT)
        self.eliminar_lo_que_esta_en_pantalla(pregunta)

        self.assertNotIn(("metal_tracker", self.ALBUM_MT), self.preguntas_abiertas())
        self.assertIsNone(self.servicio.estado["oferta_adelantada"])
        self.assertEqual(len(self.buscares()), 3)

    def test_renderizar_y_subir_no_espera_a_la_busqueda_adelantada_y_la_oferta_sale_tras_la_subida(self):
        # Defecto: hacer esperar el render hasta 45 s al `buscar` que corre detrás, o mostrar la oferta
        # adelantada mientras el álbum aceptado todavía se renderiza o se sube.
        pregunta = self.en_pantalla()
        self.contestar(pregunta, "✅ Renderizar y subir", ciclos=1)

        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", self.UNO]])
        self.adelantada(self.buscado(self.DOS))
        self.assertEqual(self.preguntas_abiertas(), [])
        carpeta = self.album_renderizado(self.UNO)
        shutil.rmtree(self.cola / self.UNO)
        self.lanzador.terminar("renderizar", {"ok": True, "album": self.UNO, "carpeta": carpeta})
        self.servicio.paso()
        self.lanzador.terminar("verificar", self.verificado(self.UNO))
        self.servicio.paso()
        self.assertEqual(self.preguntas_abiertas(), [])
        self.lanzador.terminar("subir", {"ok": True, "video_id": "V1", "titulo": self.UNO, "carpeta_borrada": True})
        self.servicio.paso()
        self.assertIn(("renderizar", self.DOS), self.preguntas_abiertas())
        self.assertEqual(len(self.buscares()), 3)
        self.assertIn(f"--excluir={self.DOS}", self.buscares()[2])

    def test_renderizar_la_lista_pregunta_primero_la_que_estaba_en_pantalla_y_despues_la_adelantada(self):
        # Defecto: la adelantada pasando por delante de la que el usuario tenía en pantalla al tocar ▶️
        # (que `despues_de_lista` guarda), o perdida mientras la lista se renderiza.
        escribir_en(self.telegram, "/crear_lista")
        for nombre in ("Banda A - Lista", self.UNO, self.DOS):
            self.album_en_cola(nombre)
        _, pregunta_a = self.preguntar_antes_de_renderizar("Banda A - Lista", dejar_adelantada=True)
        self.adelantada(self.buscado(self.UNO))
        self.contestar(pregunta_a, "➕ A la lista")
        pregunta_uno = self.ultima_pregunta()
        self.assertEqual(pregunta_uno["texto"].splitlines()[0], self.UNO)
        self.adelantada(self.buscado(self.DOS))
        self.contestar(pregunta_uno, "▶️ Renderizar la lista (1)")

        self.assertEqual(self.lanzador.lanzados("renderizar"), [["renderizar", "--carpeta", "Banda A - Lista"]])
        self.assertEqual(self.preguntas_abiertas(), [])
        self.assertEqual(self.servicio.estado["oferta_adelantada"]["album"], self.DOS)
        carpeta = self.album_renderizado("Banda A - Lista")
        shutil.rmtree(self.cola / "Banda A - Lista")
        self.lanzador.terminar("renderizar", {"ok": True, "album": "Banda A - Lista", "carpeta": carpeta})
        self.servicio.paso()
        self.lanzador.terminar("verificar", self.verificado("Banda A - Lista"))
        self.servicio.paso()
        self.lanzador.terminar(
            "subir", {"ok": True, "video_id": "V1", "titulo": "Banda A - Lista", "carpeta_borrada": True}
        )
        self.servicio.paso()

        self.assertEqual(self.preguntas_abiertas(), [("renderizar", self.UNO)])
        self.assertEqual(self.servicio.estado["oferta_adelantada"]["album"], self.DOS)
        self.eliminar_lo_que_esta_en_pantalla(self.ultima_pregunta())
        self.assertIn(("renderizar", self.DOS), self.preguntas_abiertas())

    def test_crear_lista_con_una_oferta_adelantada_guardada_no_la_pierde_y_sale_como_lista(self):
        # Defecto: tirar la oferta ya pagada al prender el modo lista, o mostrarla con los botones de
        # render cuando el modo ya es lista.
        self.en_pantalla()
        self.adelantada(self.buscado(self.DOS))
        escribir_en(self.telegram, "/crear_lista")
        self.servicio.paso()
        self.servicio.paso()

        self.assertEqual(self.servicio.estado["oferta_adelantada"]["album"], self.DOS)
        self.assertEqual(self.preguntas_abiertas(), [("lista", self.UNO)])
        self.assertEqual(len(self.buscares()), 2)
        self.contestar(self.ultima_pregunta(), "➕ A la lista")

        self.assertIn(("lista", self.DOS), self.preguntas_abiertas())
        self.assertEqual(self.etiquetas(self.ultima_pregunta())[0], "➕ A la lista")


if __name__ == "__main__":
    unittest.main()
