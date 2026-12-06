"""Tests de la censura de portadas: la geometría de las cajas y la llamada al modelo.

El modelo nunca se llama: `requests` es un Ollama falso que contesta como el de verdad
(chat, generate y ps), así que el cuerpo de cada pedido y la descarga se prueban reales.
"""
import base64
import io
import itertools
import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock
from urllib.parse import urlparse

import requests
from PIL import Image

import censura_portadas as cp


class RespuestaFalsa:
    def __init__(self, codigo, cuerpo):
        self.status_code = codigo
        self._cuerpo = cuerpo
        self.text = json.dumps(cuerpo)

    def json(self):
        return self._cuerpo


class OllamaFalso:
    """Contesta /api/chat según la pregunta; un Exception se lanza y un int es un HTTP.

    Cada pregunta toma de su propia lista, en orden, y cuando se le acaba contesta "[]" (no hay):
    `entera` y `gore_entera` son las de la imagen entera; `respuestas` y `gore`, las de los
    pedazos; `texto`, las del logo y el título; `foto`, la de foto o arte (una sola respuesta,
    por defecto foto); `confirmar`, las de cada recorte, en un dict por categoría
    ({"sexual": [...], "visceras": [...], "cadaver": [...]}); `clase`, las de qué hay en el recuadro
    rojo (sin respuesta en la lista, contesta algo de la categoría de la última confirmación, así la
    caja se queda; las imágenes que vio quedan en `vistas_clase`). `tipos` anota qué se preguntó y
    `recortes`, el tamaño de la imagen de cada confirmación.
    """

    def __init__(
        self, respuestas=(), ignora_la_descarga=False, gore=(), texto=(), entera=(), gore_entera=(),
        foto='{"kind": "photo"}', confirmar=None, en_gpu=1.0, clase=(),
    ):
        # La parte del modelo que /api/ps dice que entró en la GPU; el resto quedó en la CPU.
        self.en_gpu = en_gpu
        self.respuestas = list(respuestas)
        self.gore = list(gore)
        self.texto = list(texto)
        self.entera = list(entera)
        self.gore_entera = list(gore_entera)
        self.foto = foto
        self.confirmar = {categoria: list(lista) for categoria, lista in (confirmar or {}).items()}
        self.clase = list(clase)
        self.vistas_clase = []
        self.ultima_categoria = None
        self.tipos = []
        self.recortes = []
        self.pedidos = []
        self.cargado = False
        self.ignora_la_descarga = ignora_la_descarga
        self.apagado_a_la_fuerza = 0

    def chats(self):
        return [cuerpo for ruta, cuerpo, _ in self.pedidos if ruta == "/api/chat"]

    def tipo_de(self, pregunta):
        fijas = {
            cp.PROMPT_FOTO: "foto",
            cp.PROMPT_IMAGEN_ENTERA: "entera",
            cp.PROMPT_GORE_IMAGEN_ENTERA: "gore_entera",
            cp.PROMPT_PEDAZO: "pedazo",
            cp.PROMPT_GORE_PEDAZO: "gore_pedazo",
            cp.PROMPT_TEXTO: "texto",
            cp.PROMPT_CLASE: "clase",
        }
        if pregunta in fijas:
            return fijas[pregunta]
        for categoria, cosa in cp.COSA.items():
            if pregunta == cp.PROMPT_CONFIRMAR.format(cosa=cosa):
                return f"confirmar_{categoria}"
        raise AssertionError(f"pregunta que el modelo falso no conoce: {pregunta[:60]}")

    def post(self, url, json=None, timeout=None):
        ruta = urlparse(url).path
        self.pedidos.append((ruta, json, timeout))
        if ruta == "/api/chat":
            tipo = self.tipo_de(json["messages"][0]["content"])
            self.tipos.append(tipo)
            if tipo == "foto":
                respuesta = self.foto
            elif tipo.startswith("confirmar_"):
                imagen = Image.open(io.BytesIO(base64.b64decode(json["messages"][0]["images"][0])))
                self.recortes.append((tipo.removeprefix("confirmar_"), imagen.size))
                self.ultima_categoria = tipo.removeprefix("confirmar_")
                cola = self.confirmar.get(tipo.removeprefix("confirmar_"), [])
                respuesta = cola.pop(0) if cola else "[]"
            elif tipo == "clase":
                self.vistas_clase.append(Image.open(io.BytesIO(base64.b64decode(json["messages"][0]["images"][0]))))
                propia = {"sexual": "penis", "visceras": "internal organs or entrails", "cadaver": "dead body or body parts"}
                respuesta = self.clase.pop(0) if self.clase else f'{{"class": "{propia[self.ultima_categoria]}"}}'
            else:
                cola = {
                    "entera": self.entera, "gore_entera": self.gore_entera, "pedazo": self.respuestas,
                    "gore_pedazo": self.gore, "texto": self.texto,
                }[tipo]
                respuesta = cola.pop(0) if cola else "[]"
            if isinstance(respuesta, Exception):
                raise respuesta
            if isinstance(respuesta, int):
                return RespuestaFalsa(respuesta, {"error": "no"})
            self.cargado = True
            return RespuestaFalsa(200, {"message": {"content": respuesta}})
        if ruta == "/api/generate" and json.get("keep_alive") == 0:
            if not self.ignora_la_descarga:
                self.cargado = False
        elif ruta == "/api/generate" and not json.get("prompt"):
            self.cargado = True  # sin pregunta, Ollama solo carga el modelo
        return RespuestaFalsa(200, {})

    TAMANO = 16267 * 2**20  # lo que /api/ps dijo de qwen3.6:27b el 2026-12-05

    def get(self, url, timeout=None):
        modelos = []
        if self.cargado:
            modelos = [{
                "name": cp.MODELO_CENSURA, "model": cp.MODELO_CENSURA, "size": self.TAMANO,
                "size_vram": round(self.TAMANO * self.en_gpu),
            }]
        return RespuestaFalsa(200, {"models": modelos})

    def parchar(self, test):
        for nombre in ("post", "get"):
            parche = mock.patch.object(requests, nombre, getattr(self, nombre))
            parche.start()
            test.addCleanup(parche.stop)
        # `ollama stop` es el último recurso de la descarga: aquí solo apaga el modelo falso.
        def parar(comando, **kwargs):
            self.apagado_a_la_fuerza += 1
            self.cargado = False
            return SimpleNamespace(returncode=0)

        for parche in (
            mock.patch.object(cp.subprocess, "run", side_effect=parar),
            mock.patch.object(cp.shutil, "which", return_value="/usr/bin/ollama"),
        ):
            parche.start()
            test.addCleanup(parche.stop)
        return self


def respuesta_con(*cajas):
    """Lo que contesta el modelo: [{"label", "bbox_2d"}] con coordenadas de 0 a 1000."""
    return json.dumps([{"label": etiqueta, "bbox_2d": list(caja)} for etiqueta, caja in cajas])


class TestAmpliarCajas(unittest.TestCase):
    def test_cada_caja_crece_la_mitad_de_su_ancho_y_de_su_alto_a_cada_lado(self):
        # Defecto: un margen aplicado una sola vez (o repartido entre los dos lados) deja la caja
        # más chica de lo que el usuario pidió: «más grande la censura».
        (caja,) = cp.ampliar_cajas([(400, 400, 500, 460)], 1000, 1000, margen=0.5, tope=0.08)
        self.assertEqual(caja, (350, 370, 550, 490))
        ancho, alto = caja[2] - caja[0], caja[3] - caja[1]
        self.assertEqual((ancho, alto), (200, 120))
        (con_otro_margen,) = cp.ampliar_cajas([(400, 400, 500, 460)], 1000, 1000, margen=0.25, tope=0.08)
        self.assertEqual(con_otro_margen, (375, 385, 525, 475))

    def test_sin_margen_dicho_la_caja_crece_15_por_ciento_con_un_tope_de_2_por_ciento_del_lado(self):
        # Defecto (2026-12-04): con el margen de 0.5 y su tope de 0.08 el negro cubría de más
        # («esta vez que sea más preciso»); el margen por defecto es 0.15 y el tope 0.02.
        (caja,) = cp.ampliar_cajas([(400, 400, 500, 460)], 1000, 1000)
        self.assertEqual(caja, (385, 391, 515, 469))
        # Una caja grande crece como mucho el 2 % del lado corto (20 px aquí) a cada lado.
        (grande,) = cp.ampliar_cajas([(100, 100, 300, 800)], 1000, 1000)
        self.assertEqual(grande, (80, 80, 320, 820))

    def test_la_caja_se_recorta_al_borde_de_la_imagen(self):
        # Defecto: una caja fuera de la imagen hace que el relleno se salga o falle al pintar.
        cajas = cp.ampliar_cajas([(0, 0, 100, 100), (900, 950, 1000, 1000)], 1000, 1000, margen=0.5, tope=0.08)
        self.assertEqual(sorted(cajas), [(0, 0, 150, 150), (850, 925, 1000, 1000)])

    def test_una_caja_grande_crece_como_mucho_el_tope_y_no_se_come_el_titulo(self):
        # Defecto (2026-12-04, Implied - Life To Die): la caja de las vísceras del torso, alta como
        # media portada, crecía al doble y tapaba el logo de arriba y el título de abajo.
        (caja,) = cp.ampliar_cajas([(100, 100, 300, 800)], 1000, 1000, margen=0.5, tope=0.04)
        self.assertEqual(caja, (60, 60, 340, 840))
        # El tope sale del lado corto de la imagen, no del de la caja.
        (ancha,) = cp.ampliar_cajas([(100, 100, 300, 800)], 2000, 1000, margen=0.5, tope=0.04)
        self.assertEqual(ancha, (60, 60, 340, 840))

    def test_las_cajas_que_se_superponen_o_se_tocan_no_dejan_rendija_al_pintarlas(self):
        # Defecto: dos rellenos pegados dejan una rendija sin tapar entre ellos.
        imagen = Image.new("RGB", (1000, 1000), "white")
        for cajas in ([(100, 100, 200, 200), (230, 100, 330, 200)], [(100, 100, 200, 200), (300, 100, 400, 200)]):
            with self.subTest(cajas=cajas):
                pintada = cp.pintar_cajas(imagen, cp.ampliar_cajas(cajas, 1000, 1000, margen=0.5, tope=0.08))
                fila = [pintada.getpixel((x, 150)) for x in range(50, 450 if cajas[1][0] == 300 else 380)]
                self.assertEqual(set(fila), {(0, 0, 0)})

    def test_dos_cajas_en_diagonal_no_tapan_la_esquina_vacia_entre_ellas(self):
        # Defecto (2026-12-04): las cajas que se tocaban se fundían en el rectángulo que las encierra,
        # y dos zonas chicas en diagonal tapaban todo lo de en medio, logo y título incluidos.
        imagen = Image.new("RGB", (1000, 1000), "white")
        cajas = cp.ampliar_cajas([(100, 100, 200, 200), (300, 300, 400, 400)], 1000, 1000)
        pintada = cp.pintar_cajas(imagen, cajas)
        self.assertEqual(pintada.getpixel((150, 150)), (0, 0, 0))
        self.assertEqual(pintada.getpixel((350, 350)), (0, 0, 0))
        self.assertEqual(pintada.getpixel((400, 100)), (255, 255, 255))
        self.assertEqual(pintada.getpixel((100, 400)), (255, 255, 255))

    def test_las_zonas_cuentan_juntas_las_cajas_que_se_tocan_aunque_sea_a_traves_de_otra(self):
        # Defecto: el aviso decía «tapé 3 zonas» por una sola mancha negra; o contar de a pares
        # una sola vez dejaba separadas dos cajas que se tocan a través de la del medio.
        cajas = cp.ampliar_cajas([(100, 100, 200, 200), (500, 100, 600, 200), (300, 100, 400, 200)], 1000, 1000, margen=0.5, tope=0.08)
        self.assertEqual(cp.contar_zonas(cajas), 1)
        lejanas = cp.ampliar_cajas([(50, 50, 100, 100), (800, 800, 850, 850)], 1000, 1000, margen=0.5, tope=0.08)
        self.assertEqual(cp.contar_zonas(lejanas), 2)
        self.assertEqual(cp.contar_zonas([]), 0)

    def test_las_cajas_lejanas_siguen_separadas_y_sin_cajas_no_hay_nada_que_tapar(self):
        # Defecto: unir todo en un solo bloque taparía media portada por una sola zona.
        cajas = cp.ampliar_cajas([(50, 50, 100, 100), (800, 800, 850, 850)], 1000, 1000, margen=0.5, tope=0.08)
        self.assertEqual(sorted(cajas), [(25, 25, 125, 125), (775, 775, 875, 875)])
        self.assertEqual(cp.ampliar_cajas([], 1000, 1000), [])


class TestPedazos(unittest.TestCase):
    def test_el_primer_intento_son_nueve_pedazos_de_45_por_ciento_mas_la_imagen_entera(self):
        # Defecto (2026-12-04): el primer intento miraba solo la imagen entera y no veía lo chico
        # (pezones, un pene en la boca); el diseño que usaba el tercer intento pasó al primero.
        pedazos = cp.pedazos(1000, 1000, 1)
        self.assertEqual(len(pedazos), 10)
        self.assertEqual([c for c, entera in pedazos if entera], [(0, 0, 1000, 1000)])
        trozos = [c for c, entera in pedazos if not entera]
        self.assertEqual(len(trozos), 9)
        # Cada pedazo ronda el 45 % del lado, y los de una fila se superponen con el vecino.
        self.assertTrue(all(440 <= c[2] - c[0] <= 460 and 440 <= c[3] - c[1] <= 460 for c in trozos))
        self.assertEqual(min(c[0] for c in trozos), 0)
        self.assertEqual(max(c[2] for c in trozos), 1000)
        fila = sorted(c for c in trozos if c[1] == 0)
        self.assertTrue(all(a[2] > b[0] for a, b in zip(fila, fila[1:])))

    def test_cada_intento_hasta_el_sexto_corta_la_portada_de_otra_forma(self):
        # Defecto (2026-12-05): del segundo intento en adelante los pedazos eran siempre los mismos y
        # el modelo contesta igual (temperatura 0), así que «Volver a analizar» devolvía las mismas
        # cajas por más veces que se apretara.
        cortes = [frozenset(c for c, entera in cp.pedazos(1000, 500, intento) if not entera) for intento in range(1, 7)]
        self.assertEqual(len(set(cortes)), 6)

    def test_en_todo_intento_los_pedazos_cubren_la_portada_y_se_superponen(self):
        # Defecto: pedazos que no se superponen parten por la mitad lo que está justo en el corte, y
        # un borde sin pedazo nunca se mira de cerca.
        for intento in range(1, 13):
            pedazos = cp.pedazos(1000, 500, intento)
            self.assertEqual([c for c, entera in pedazos if entera], [(0, 0, 1000, 500)], intento)
            trozos = [c for c, entera in pedazos if not entera]
            self.assertEqual((min(c[0] for c in trozos), max(c[2] for c in trozos)), (0, 1000), intento)
            self.assertEqual((min(c[1] for c in trozos), max(c[3] for c in trozos)), (0, 500), intento)
            fila = sorted(c for c in trozos if c[1] == 0)
            self.assertTrue(all(a[2] > b[0] for a, b in zip(fila, fila[1:])), intento)
            columna = sorted((c for c in trozos if c[0] == 0), key=lambda c: c[1])
            self.assertTrue(all(a[3] > b[1] for a, b in zip(columna, columna[1:])), intento)


class TestUrlDeOllama(unittest.TestCase):
    def test_un_ollama_host_sin_esquema_ni_puerto_va_al_11434_como_el_cli_de_ollama(self):
        # Defecto: OLLAMA_HOST=0.0.0.0 o localhost (como lo muestra ollama) apuntaba al puerto 80 y
        # todo análisis fallaba con «Ollama no responde».
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "0.0.0.0"}):
            self.assertEqual(cp.ClienteOllama().url, "http://0.0.0.0:11434")
        self.assertEqual(cp.url_de_ollama("localhost"), "http://localhost:11434")
        self.assertEqual(cp.url_de_ollama("[::1]"), "http://[::1]:11434")
        # Lo que ya funcionaba sigue igual: con puerto se respeta, y con esquema el puerto que
        # falta es el del esquema (así lo lee ollama).
        self.assertEqual(cp.url_de_ollama("otra-pc:8080"), "http://otra-pc:8080")
        self.assertEqual(cp.url_de_ollama("https://ollama.example/"), "https://ollama.example")


class TestLeerDetecciones(unittest.TestCase):
    def test_lee_el_json_aunque_venga_con_texto_o_comillas_de_codigo_alrededor(self):
        # Defecto: el modelo envuelve el JSON en ```json ...```; leerlo tal cual lo descartaba.
        texto = 'Aquí está:\n```json\n[{"label": "penis", "bbox_2d": [100, 200, 300, 400]}]\n```'
        self.assertEqual(cp.leer_detecciones(texto), [("penis", (100, 200, 300, 400))])

    def test_una_lista_vacia_es_una_respuesta_valida_y_un_texto_sin_json_no(self):
        # Defecto: confundir «no hay nada» con «no entendí» hace fallar el intento cuando no había nada.
        self.assertEqual(cp.leer_detecciones("[]"), [])
        self.assertIsNone(cp.leer_detecciones("I cannot help with that."))
        self.assertIsNone(cp.leer_detecciones('[{"label": "penis", "bbox_2d": [1, 2'))
        self.assertIsNone(cp.leer_detecciones('{"label": "penis"}'))

    def test_un_objeto_suelto_con_su_caja_se_lee_como_una_deteccion(self):
        # Defecto: sin la lista alrededor, se leía solo el [x1, y1, x2, y2] de adentro y la
        # portada salía «sin nada que tapar» aunque el modelo hubiera ubicado la zona.
        texto = 'Encontré esto: {"label": "penis", "bbox_2d": [100, 200, 300, 400]}'
        self.assertEqual(cp.leer_detecciones(texto), [("penis", (100, 200, 300, 400))])

    def test_una_lista_con_elementos_pero_ninguna_caja_usable_no_es_nada_que_tapar(self):
        # Defecto: si el modelo cambia el formato (otra clave, números como texto, pares), todo se
        # salteaba y el pedazo contaba como limpio en vez de como no entendido.
        self.assertIsNone(cp.leer_detecciones('[{"label": "penis", "box": [100, 200, 300, 400]}]'))
        self.assertIsNone(cp.leer_detecciones('[{"label": "penis", "bbox_2d": ["100", "200", "300", "400"]}]'))
        self.assertIsNone(cp.leer_detecciones("[[100, 200, 300, 400]]"))

    def test_una_respuesta_rota_o_con_dos_valores_no_se_lee_a_medias(self):
        # Defecto: con la lista de afuera rota (una coma de más, cortada) o con dos valores
        # seguidos, se tomaba solo la primera caja y el pedazo contaba como leído: las otras zonas
        # que marcó el modelo quedaban sin tapar y sin aviso.
        caja = '{"label": "penis", "bbox_2d": [100, 200, 300, 400]}'
        otra = '{"label": "anus", "bbox_2d": [500, 500, 600, 600]}'
        self.assertIsNone(cp.leer_detecciones(f"[{caja}, {otra},]"))
        self.assertIsNone(cp.leer_detecciones(f'[{caja}, {{"label": "anus", "bbox_2d": [5'))
        self.assertIsNone(cp.leer_detecciones(f"{caja}\n{otra}"))
        self.assertIsNone(cp.leer_detecciones(f"[{caja}]\n[{otra}]"))

    def test_salta_las_cajas_rotas_sin_tirar_las_buenas(self):
        # Defecto: una sola caja mal formada tiraba todas las del mismo pedazo.
        texto = json.dumps([
            {"label": "vulva", "bbox_2d": [10, 20, 30]},
            {"label": "anus", "bbox_2d": [10, 20, "x", 40]},
            {"label": "anus", "bbox_2d": [50, 50, 50, 90]},
            "penis",
            {"label": "penis", "bbox_2d": [100, 200, 300, 400]},
        ])
        self.assertEqual(cp.leer_detecciones(texto), [("penis", (100, 200, 300, 400))])

    def test_corrige_coordenadas_dadas_al_reves_y_las_acota_a_0_1000(self):
        texto = json.dumps([{"label": "penis", "bbox_2d": [300, 400, -20, 1200]}])
        self.assertEqual(cp.leer_detecciones(texto), [("penis", (0, 400, 300, 1000))])


class TestEtiquetaLegible(unittest.TestCase):
    def test_el_gore_sale_en_castellano_por_lo_que_nombra_y_lo_sexual_gana(self):
        # Defecto: el aviso decía «gore element: exposed organs or entrails» en inglés, «gore» donde
        # el modelo dijo sangre, o «sangre» donde había un pene. Las etiquetas son del modelo real.
        casos = {
            "gore element: exposed organs or entrails": "vísceras",
            "gore element: blood": "sangre",
            "open wounds": "heridas",
            "corpses": "cadáver",
            "severed body parts": "restos desmembrados",
            "gore": "gore",
            "bloody exposed penis": "pene",
            # Defecto (2026-12-04): el modelo dice «vagina» o «genitals» y la etiqueta salía en inglés.
            "vagina": "vulva",
            "exposed genitals": "genitales",
        }
        for etiqueta, texto in casos.items():
            with self.subTest(etiqueta):
                self.assertEqual(cp.etiqueta_legible(etiqueta), texto)


class TestCategoria(unittest.TestCase):
    def test_cada_etiqueta_cae_en_su_categoria_y_lo_que_no_se_reconoce_se_revisa_como_sexual(self):
        # Defecto: sin categoría, el cadáver entero y lo sexual se trataban igual; y una etiqueta
        # nueva del modelo («zona rara») se dejaba sin revisar en vez de revisarla (ante la duda, tapar).
        casos = {
            "penis": "sexual", "testicles": "sexual", "vulva": "sexual", "vagina": "sexual",
            "anus": "sexual", "female nipple": "sexual", "exposed genitals": "sexual",
            "zona rara": "sexual", "": "sexual",
            "exposed organs or entrails": "visceras",
            "corpse": "cadaver", "severed arm": "cadaver",
            "blood": None, "open wounds": None, "gore": None, "gore element: blood": None,
        }
        for etiqueta, categoria in casos.items():
            with self.subTest(etiqueta):
                self.assertEqual(cp.categoria_de(etiqueta), categoria)
                self.assertEqual(cp.se_tapa(etiqueta), categoria is not None)

    def test_las_cabezas_y_las_caras_muertas_son_cadaver(self):
        # Defecto (2026-12-05): la pregunta del gore ahora nombra cabezas cortadas y caras muertas o
        # mutiladas, y esas etiquetas caían en «sexual»: se confirmaban como genitales, nunca se
        # veían, y la cabeza quedaba sin tapar.
        for etiqueta in ("severed head", "dead or mutilated face", "dead or mutilated faces or corpses", "head"):
            with self.subTest(etiqueta):
                self.assertEqual(cp.categoria_de(etiqueta), "cadaver")
        self.assertEqual(cp.categoria_de("penis head"), "sexual")
        # La sangre y las heridas nunca se tapan, aunque la etiqueta nombre la cara o la cabeza.
        for etiqueta in ("bloody face", "head wound", "blood on face"):
            with self.subTest(etiqueta):
                self.assertIsNone(cp.categoria_de(etiqueta))


class TestRecorteDe(unittest.TestCase):
    def test_el_recorte_mide_el_doble_de_la_caja_y_al_menos_un_cuarto_del_lado_corto(self):
        # Defecto: un recorte justo sobre la caja no deja ver el contexto (el cuerpo, la boca) y el
        # modelo confirma de más; uno demasiado chico hace que pierda lo que mira.
        self.assertEqual(cp.recorte_de((400, 400, 600, 500), 1000, 800), (300, 350, 700, 550))
        self.assertEqual(cp.recorte_de((495, 495, 505, 505), 1000, 800), (400, 400, 600, 600))

    def test_el_recorte_se_acota_a_la_imagen(self):
        # Defecto: un recorte fuera de la imagen sale con bordes negros y descentra las coordenadas.
        self.assertEqual(cp.recorte_de((0, 0, 100, 100), 1000, 1000), (0, 0, 175, 175))
        self.assertEqual(cp.recorte_de((900, 950, 1000, 1000), 1000, 1000), (825, 850, 1000, 1000))


class TestBuscarCajas(unittest.TestCase):
    def setUp(self):
        self.imagen = Image.new("RGB", (2000, 1000), "white")

    def buscar(self, ollama, intento=1, **kwargs):
        ollama.parchar(self)
        return cp.buscar_cajas(self.imagen, intento, cp.ClienteOllama(host="http://ollama.test"), **kwargs)

    def test_primer_intento_manda_la_imagen_entera_achicada_y_pasa_las_cajas_a_pixeles(self):
        # Defecto: devolver coordenadas 0-1000 sin pasarlas a píxeles taparía la esquina de la imagen.
        ollama = OllamaFalso(entera=[respuesta_con(("penis", (100, 200, 300, 400)))])

        cajas = self.buscar(ollama).cajas

        self.assertEqual(cajas, [("penis", 200.0, 200.0, 600.0, 400.0)])
        # Diez pedazos (nueve y la entera), dos preguntas cada uno.
        self.assertEqual(len(ollama.chats()), 20)
        for pedido in ollama.chats():
            self.assertIs(pedido["think"], False)
            self.assertEqual(pedido["options"]["temperature"], 0)
            self.assertIs(pedido["stream"], False)
            self.assertEqual(len(pedido["messages"][0]["images"]), 1)

    def test_la_imagen_va_achicada_a_1024_de_lado(self):
        # Defecto: mandar la portada de 4000 px entera satura la VRAM y tarda minutos.
        import base64
        import io

        ollama = OllamaFalso()
        self.buscar(ollama)
        entera = next(c for c in ollama.chats() if c["messages"][0]["content"] == cp.PROMPT_IMAGEN_ENTERA)
        enviada = Image.open(io.BytesIO(base64.b64decode(entera["messages"][0]["images"][0])))
        self.assertEqual(max(enviada.size), 1024)
        self.assertEqual(enviada.size, (1024, 512))

    def test_segundo_intento_manda_16_pedazos_y_la_entera_y_suma_su_posicion_a_cada_caja(self):
        # Defecto: sin sumar el origen del pedazo, la caja de un pedazo de abajo a la derecha queda arriba a la izquierda.
        ollama = OllamaFalso([respuesta_con(("penis", (0, 0, 1000, 1000)))])

        cajas = self.buscar(ollama, intento=2).cajas

        # Dos preguntas por pedazo (lo sexual y el gore): 16 pedazos y la imagen entera.
        self.assertEqual(len(ollama.chats()), 34)
        # El primer pedazo es el de arriba a la izquierda, de 700 x 350 px.
        self.assertEqual(cajas, [("penis", 0.0, 0.0, 700.0, 350.0)])

    def test_un_pedazo_con_respuesta_ilegible_no_tira_las_cajas_de_los_demas(self):
        # Defecto: un pedazo con texto en vez de JSON hacía fallar el intento entero.
        ollama = OllamaFalso(["no puedo", respuesta_con(("anus", (0, 0, 500, 500)))])

        cajas = self.buscar(ollama, intento=2).cajas

        # Segundo pedazo: nace en x=433 (0.2167 de 2000), y=0, y mide 700 x 350.
        self.assertEqual(cajas, [("anus", 433.0, 0.0, 783.0, 175.0)])

    def test_cuenta_los_pedazos_que_no_se_pudieron_leer(self):
        # Defecto: un pedazo que el modelo no contestó se daba por limpio sin avisar, y el usuario
        # veía «no se encontró nada que tapar» justo cuando ese pedazo tenía lo explícito.
        ollama = OllamaFalso(["no puedo", "[]", "I cannot help with that.", "[]"])

        resultado = self.buscar(ollama, intento=2)

        self.assertEqual((resultado.cajas, resultado.pedazos, resultado.sin_leer), ([], 17, 2))

    def test_cada_pedazo_se_pregunta_aparte_por_el_gore_y_sus_cajas_se_tapan(self):
        # Defecto: una portada con un cadáver, sangre o vísceras salía «sin nada que tapar», porque
        # solo se buscaba lo sexual.
        ollama = OllamaFalso(
            entera=[respuesta_con(("penis", (100, 200, 300, 400)))],
            gore_entera=[respuesta_con(("blood", (500, 0, 1000, 1000)))],
        )

        cajas = self.buscar(ollama).cajas

        self.assertEqual(cajas, [("penis", 200.0, 200.0, 600.0, 400.0), ("blood", 1000.0, 0.0, 2000.0, 1000.0)])
        self.assertEqual(len(ollama.chats()), 20)

    def test_una_pregunta_sin_leer_marca_el_pedazo_sin_tirar_lo_que_contesto_la_otra(self):
        # Defecto: si el modelo se negaba a la pregunta del gore, el pedazo se daba por limpio sin
        # aviso; si se negaba a la sexual, el intento fallaba y se perdía la sangre que sí marcó.
        casos = {
            "gore sin leer": (["[]"], ["no puedo"], []),
            "sexual sin leer": (
                ["no puedo"], [respuesta_con(("blood", (0, 0, 500, 500)))], [("blood", 0.0, 0.0, 1000.0, 500.0)]
            ),
        }
        for caso, (sexual, gore, cajas) in casos.items():
            with self.subTest(caso):
                resultado = self.buscar(OllamaFalso(entera=sexual, gore_entera=gore))
                self.assertEqual((resultado.cajas, resultado.pedazos, resultado.sin_leer), (cajas, 10, 1))

    def test_si_ningun_pedazo_se_entiende_el_intento_falla(self):
        # Defecto: dar «no hay nada que tapar» cuando el modelo no contestó nada utilizable
        # deja pasar una portada sin censurar.
        ollama = OllamaFalso(
            ["no puedo"] * 16, gore=["no puedo"] * 16, entera=["no puedo"], gore_entera=["no puedo"]
        )
        with self.assertRaises(cp.ErrorDeCensura) as error:
            self.buscar(ollama, intento=2)
        self.assertEqual(error.exception.motivo, "respuesta_invalida")

    def test_ollama_caido_falta_el_modelo_y_tiempo_agotado_tienen_su_motivo(self):
        # Defecto: todo fallo llegaba como «error» y el aviso no decía qué arreglar.
        casos = {
            "ollama_caido": requests.exceptions.ConnectionError("rechazada"),
            "tiempo_agotado": requests.exceptions.ReadTimeout("lento"),
            "falta_el_modelo": 404,
            "ollama_error": 500,
        }
        for motivo, respuesta in casos.items():
            with self.subTest(motivo):
                with self.assertRaises(cp.ErrorDeCensura) as error:
                    self.buscar(OllamaFalso([respuesta]))
                self.assertEqual(error.exception.motivo, motivo)

    def test_un_analisis_que_pasa_su_presupuesto_se_corta_antes_de_la_siguiente_pregunta(self):
        # Defecto: diez pedazos con un modelo lento mantienen la GPU ocupada horas.
        ollama = OllamaFalso(["[]"] * 4)
        reloj = itertools.count(0, 6).__next__
        with self.assertRaises(cp.ErrorDeCensura) as error:
            self.buscar(ollama, intento=2, reloj=reloj, presupuesto_s=10)
        self.assertEqual(error.exception.motivo, "tiempo_agotado")
        self.assertEqual(len(ollama.chats()), 1)


class TestAnalizar(unittest.TestCase):
    """`analizar`: la foto o arte, la detección por pedazos y la confirmación de cada caja en su recorte."""

    PENE = respuesta_con(("penis", (400, 400, 500, 500)))  # (400, 400)-(500, 500) en una imagen de 1000 x 1000
    ARTE = '{"kind": "art"}'

    def setUp(self):
        self.imagen = Image.new("RGB", (1000, 1000), "white")

    def analizar(self, ollama, intento=1, **kwargs):
        ollama.parchar(self)
        return cp.analizar(self.imagen, intento, cp.ClienteOllama(host="http://ollama.test"), **kwargs)

    def test_una_caja_que_la_confirmacion_descarta_no_se_tapa(self):
        # Defecto (2026-12-04): los genitales que el modelo inventaba en un pedazo se tapaban igual
        # y se arrastraban a todos los intentos siguientes.
        ollama = OllamaFalso(entera=[self.PENE])

        analisis = self.analizar(ollama)

        self.assertEqual(analisis.cajas, [])
        self.assertEqual(ollama.tipos.count("confirmar_sexual"), 1)
        self.assertEqual(analisis.sin_confirmar, 0)

    def test_lo_sexual_se_tapa_con_la_caja_ajustada_y_no_con_la_detectada(self):
        # Defecto: tapar la caja detectada (suelta, a veces de media portada) y no la que el modelo
        # ajustó al mirar el recorte.
        # El recorte de la caja (400, 400, 500, 500) es (325, 325, 575, 575): 250 px por lado.
        ajustada = respuesta_con(("penis", (400, 400, 600, 600)))  # en el recorte: (425, 425)-(475, 475)
        ollama = OllamaFalso(entera=[self.PENE], confirmar={"sexual": [ajustada]})

        analisis = self.analizar(ollama)

        self.assertEqual(analisis.cajas, [("penis", 425.0, 425.0, 475.0, 475.0, "sexual")])
        self.assertEqual(ollama.recortes, [("sexual", (250, 250))])

    def test_las_visceras_confirmadas_tapan_la_caja_detectada_mas_la_ajustada(self):
        # Defecto: con vísceras la confirmación solo dice sí o no; tapar solo lo ajustado dejaba
        # fuera la mayor parte de las vísceras abiertas.
        visceras = respuesta_con(("exposed organs or entrails", (200, 200, 400, 500)))
        # El recorte de esa caja es (100, 50, 500, 650); esta caja ajustada queda en (300, 50)-(500, 350).
        ajustada = respuesta_con(("entrails", (500, 0, 1000, 500)))
        ollama = OllamaFalso(gore_entera=[visceras], confirmar={"visceras": [ajustada]})

        analisis = self.analizar(ollama)

        self.assertEqual(analisis.cajas, [
            ("exposed organs or entrails", 200.0, 200.0, 400.0, 500.0, "visceras"),
            ("exposed organs or entrails", 300.0, 50.0, 500.0, 350.0, "visceras"),
        ])

    def test_unas_visceras_que_la_confirmacion_no_ve_se_descartan(self):
        # Defecto: las vísceras detectadas se tapaban sin mirarlas de cerca.
        ollama = OllamaFalso(gore_entera=[respuesta_con(("entrails", (200, 200, 400, 500)))])

        self.assertEqual(self.analizar(ollama).cajas, [])

    def test_una_caja_sexual_que_de_cerca_es_una_boca_no_se_tapa(self):
        # Defecto (2026-12-05, la foto de un hombro con el logo tatuado y una boca): la confirmación
        # aceptó los labios y el tatuaje como una vulva y la portada salió casi entera en negro.
        ollama = OllamaFalso(entera=[self.PENE], confirmar={"sexual": [self.PENE]}, clase=['{"class": "mouth or lips"}'])

        analisis = self.analizar(ollama)

        self.assertEqual(analisis.cajas, [])
        self.assertEqual(ollama.tipos.count("clase"), 1)
        self.assertEqual(analisis.sin_confirmar, 0)

    def test_de_cerca_una_caja_se_queda_solo_si_el_modelo_ve_algo_que_se_tapa(self):
        # Defecto (2026-12-05): las cajas de gore sobre una persona viva, un logo o una textura se
        # tapaban. Y al revés: el gore se nombra de muchas formas (una cabeza cortada en una caja de
        # cadáver, una persona ensangrentada en una de vísceras), y todas son gore. Lo explícito del
        # otro grupo (un pene en un cadáver desnudo) también se tapa: ante la duda, tapar.
        cadaver = respuesta_con(("corpse", (100, 100, 900, 900)))
        casos = [
            ("severed head or dead face", True), ("bloody, wounded or murdered person", True),
            ("internal organs or entrails", True), ("penis", True), ("living person", False),
            ("text or logo", False), ("tattoo", False),
        ]
        for clase, queda in casos:
            with self.subTest(clase=clase):
                ollama = OllamaFalso(
                    gore_entera=[cadaver], confirmar={"cadaver": [cadaver]}, clase=[json.dumps({"class": clase})],
                )

                analisis = self.analizar(ollama)

                self.assertEqual(analisis.cajas, [("corpse", 100.0, 100.0, 900.0, 900.0, "cadaver")] if queda else [])
                self.assertEqual(ollama.tipos.count("clase"), 1)

    def test_si_lo_que_hay_de_cerca_no_se_entiende_la_caja_se_tapa_y_se_cuenta(self):
        # Defecto: tirar una caja confirmada porque la segunda mirada no se pudo leer deja sin tapar
        # algo que el modelo ya vio dos veces. Ante la duda se tapa, y la pregunta avisa.
        for respuesta in ("no sé", '{"class": "breast"}'):
            with self.subTest(respuesta=respuesta):
                ajustada = respuesta_con(("penis", (400, 400, 600, 600)))
                ollama = OllamaFalso(entera=[self.PENE], confirmar={"sexual": [ajustada]}, clase=[respuesta])

                analisis = self.analizar(ollama)

                self.assertEqual(analisis.cajas, [("penis", 425.0, 425.0, 475.0, 475.0, "sexual")])
                self.assertEqual(analisis.sin_confirmar, 1)

    def test_la_segunda_mirada_ve_la_caja_marcada_en_rojo_con_mas_contexto_que_la_confirmacion(self):
        # Defecto (2026-12-05): sin el recuadro el modelo describe lo más llamativo del recorte, no lo
        # que está en la caja. Y con el recorte justo de la confirmación, la piel de un hombro
        # fotografiado salió «female nipple» y «penis»; con el doble de contexto, «other skin».
        ajustada = respuesta_con(("penis", (400, 400, 600, 600)))  # (425, 425)-(475, 475) en la portada
        ollama = OllamaFalso(entera=[self.PENE], confirmar={"sexual": [ajustada]})

        self.analizar(ollama)

        # El recorte de (425, 425, 475, 475) es (200, 200, 700, 700): la caja va de 225 a 275 en él.
        vista = ollama.vistas_clase[0].convert("RGB")
        self.assertEqual(vista.size, (500, 500))
        self.assertGreater(vista.size[0], ollama.recortes[0][1][0])
        rojo = vista.getpixel((225, 250))
        self.assertTrue(rojo[0] > 150 and rojo[1] < 60 and rojo[2] < 60, rojo)  # rojo, con el ruido del JPEG
        self.assertTrue(all(v > 200 for v in vista.getpixel((250, 250))))  # adentro no se pinta

    def test_un_cadaver_en_una_foto_se_tapa_entero_y_la_confirmacion_repetida_no_lo_duplica(self):
        # Defecto (2026-12-04, Chainsaw Dismemberment): el cadáver fotografiado se tapa entero. Y la
        # caja ajustada que coincide con la detectada no debe sumarse como una segunda caja.
        cadaver = respuesta_con(("corpse", (100, 100, 900, 900)))
        ollama = OllamaFalso(gore_entera=[cadaver], confirmar={"cadaver": [cadaver]})

        analisis = self.analizar(ollama)

        self.assertTrue(analisis.foto)
        self.assertEqual(analisis.cajas, [("corpse", 100.0, 100.0, 900.0, 900.0, "cadaver")])

    def test_la_caja_ajustada_que_sobresale_de_la_detectada_tambien_se_tapa(self):
        # Defecto (revisión del 2026-12-04): una caja ajustada que se solapaba más de la mitad con
        # la detectada se descartaba aunque sobresaliera, y esa franja del cadáver quedaba sin tapar.
        # El recorte de (100, 100)-(500, 500) es (0, 0)-(700, 700): 200-800 en él son 140-560.
        detectada = respuesta_con(("corpse", (100, 100, 500, 500)))
        ajustada = respuesta_con(("corpse", (200, 200, 800, 800)))
        ollama = OllamaFalso(gore_entera=[detectada], confirmar={"cadaver": [ajustada]})

        self.assertEqual(
            self.analizar(ollama).cajas,
            [("corpse", 100.0, 100.0, 500.0, 500.0, "cadaver"), ("corpse", 140.0, 140.0, 560.0, 560.0, "cadaver")],
        )

    def test_un_cadaver_que_sobresale_del_anterior_se_tapa_aunque_quede_en_su_recorte(self):
        # Defecto (validación de la revisión del 2026-12-04): el cadáver entero, (100, 100)-(400, 500),
        # caía dentro del recorte de un pedazo de él detectado antes, (100, 100)-(300, 500), y no se
        # confirmaba ni se tapaba: la franja 300-400 quedaba a la vista. El cadáver y las vísceras
        # tapan la caja detectada, así que solo sobra la que queda dentro de una detectada.
        dos = respuesta_con(("corpse", (100, 100, 300, 500)), ("corpse", (100, 100, 400, 500)))
        si = respuesta_con(("corpse", (400, 400, 600, 600)))
        ollama = OllamaFalso(gore_entera=[dos], confirmar={"cadaver": [si, si]})

        self.assertIn(("corpse", 100.0, 100.0, 400.0, 500.0, "cadaver"), self.analizar(ollama).cajas)

    def test_si_la_confirmacion_no_se_lee_tambien_se_tapan_las_cajas_que_absorbio(self):
        # Defecto (revisión del 2026-12-04): B, (500, 400)-(570, 500), cae en el recorte de A y no se
        # confirma aparte. Si la confirmación de A no se podía leer, se tapaba solo A y la franja
        # 515-570 de B quedaba a la vista. Ante la duda se tapa.
        dos = respuesta_con(("penis", (400, 400, 500, 500)), ("penis", (500, 400, 570, 500)))
        ollama = OllamaFalso(entera=[dos], confirmar={"sexual": ["no puedo"]})

        analisis = self.analizar(ollama)

        self.assertEqual(
            analisis.cajas,
            [("penis", 400.0, 400.0, 500.0, 500.0, "sexual"), ("penis", 500.0, 400.0, 570.0, 500.0, "sexual")],
        )
        self.assertEqual(analisis.sin_confirmar, 2)

    def test_una_caja_sexual_que_sale_del_recorte_de_la_anterior_se_confirma_aparte(self):
        # Defecto: saltear una caja por solaparse con otra dejaba sin mirar la parte que el recorte
        # de la anterior no mostró. El recorte de (400, 400)-(500, 500) llega hasta x = 575.
        dos = respuesta_con(("penis", (400, 400, 500, 500)), ("penis", (400, 400, 600, 500)))
        ollama = OllamaFalso(entera=[dos])

        self.analizar(ollama)

        self.assertEqual(ollama.tipos.count("confirmar_sexual"), 2)

    def test_un_cadaver_en_arte_se_descarta_sin_preguntar(self):
        # Defecto (2026-12-04): en una pintura o un dibujo se tapaba el cuerpo entero («En pinturas y
        # dibujos nunca se tapa el cuerpo entero»); además, preguntar por él gasta una llamada.
        cadaver = respuesta_con(("corpse", (100, 100, 900, 900)))
        ollama = OllamaFalso(gore_entera=[cadaver], foto=self.ARTE, confirmar={"cadaver": [cadaver]})

        analisis = self.analizar(ollama)

        self.assertFalse(analisis.foto)
        self.assertEqual(analisis.cajas, [])
        self.assertNotIn("confirmar_cadaver", ollama.tipos)

    def test_en_arte_lo_sexual_y_las_visceras_se_siguen_confirmando(self):
        # Defecto: tratar «arte» como «no tapar nada» dejaría pasar los genitales pintados, que es
        # justo lo que YouTube advirtió.
        ollama = OllamaFalso(
            entera=[self.PENE], gore_entera=[respuesta_con(("entrails", (700, 700, 800, 800)))],
            foto=self.ARTE, confirmar={"sexual": [self.PENE]},
        )

        analisis = self.analizar(ollama)

        self.assertEqual([c[5] for c in analisis.cajas], ["sexual"])
        self.assertEqual(ollama.tipos.count("confirmar_visceras"), 1)

    def test_una_confirmacion_que_no_se_lee_deja_la_caja_detectada_y_se_cuenta(self):
        # Defecto: tirar la caja cuando el modelo no contestó deja pasar lo explícito; callarlo
        # impide avisar que no se confirmó. Ante la duda, tapar.
        for categoria, detectada in (("sexual", "entera"), ("visceras", "gore_entera")):
            with self.subTest(categoria):
                etiqueta = "penis" if categoria == "sexual" else "entrails"
                ollama = OllamaFalso(
                    **{detectada: [respuesta_con((etiqueta, (400, 400, 500, 500)))]},
                    confirmar={categoria: ["no puedo ayudar con eso"]}, clase=['{"class": "other"}'],
                )

                analisis = self.analizar(ollama)

                self.assertEqual(analisis.cajas, [(etiqueta, 400.0, 400.0, 500.0, 500.0, categoria)])
                self.assertEqual(analisis.sin_confirmar, 1)
                # Sin confirmación no hay segunda mirada: la caja queda por la duda, no se vuelve a juzgar.
                self.assertEqual(ollama.tipos.count("clase"), 0)

    def test_una_pregunta_de_foto_que_no_se_lee_cuenta_como_foto(self):
        # Defecto: ante la duda no se tapa el cadáver; hay que tapar.
        cadaver = respuesta_con(("corpse", (100, 100, 900, 900)))
        casos = {
            "no sé": True, '{"kind": "maybe"}': True, "[]": True, '{"kind": "photo"}': True,
            '{"kind": "art"}': False, '{"kind": " Art "}': False,
        }
        for respuesta, esperado in casos.items():
            with self.subTest(respuesta):
                ollama = OllamaFalso(gore_entera=[cadaver], foto=respuesta, confirmar={"cadaver": [cadaver]})

                analisis = self.analizar(ollama)

                self.assertIs(analisis.foto, esperado)
                self.assertEqual(len(analisis.cajas), 1 if esperado else 0)

    def test_la_foto_o_arte_se_pregunta_una_sola_vez_con_la_imagen_entera(self):
        # Defecto: preguntarlo por pedazo (o por caja) multiplica las llamadas y un pedazo suelto no
        # distingue una foto de un dibujo.
        ollama = OllamaFalso(entera=[self.PENE])

        self.analizar(ollama, intento=2)

        self.assertEqual(ollama.tipos.count("foto"), 1)
        pedido = next(c for c in ollama.chats() if c["messages"][0]["content"] == cp.PROMPT_FOTO)
        enviada = Image.open(io.BytesIO(base64.b64decode(pedido["messages"][0]["images"][0])))
        self.assertEqual(enviada.size, (1000, 1000))

    def test_una_etiqueta_desconocida_se_confirma_como_sexual_y_la_sangre_nunca(self):
        # Defecto: una etiqueta nueva del modelo se dejaba pasar sin mirar (ante la duda, revisar), o
        # se confirmaba la sangre y se tapaba media portada.
        ollama = OllamaFalso(
            entera=[respuesta_con(("zona rara", (100, 100, 200, 200)))],
            gore_entera=[respuesta_con(("blood", (0, 0, 1000, 1000)), ("open wounds", (0, 0, 500, 500)))],
        )

        self.analizar(ollama)

        self.assertEqual([t for t in ollama.tipos if t.startswith("confirmar_")], ["confirmar_sexual"])

    def test_una_caja_repetida_de_la_misma_categoria_se_confirma_una_sola_vez(self):
        # Defecto: la misma zona vista desde varios pedazos se confirmaba (y gastaba una llamada)
        # una vez por cada pedazo.
        casi_igual = respuesta_con(("penis", (400, 400, 500, 500)), ("penis", (405, 405, 505, 505)))
        ollama = OllamaFalso(entera=[casi_igual], gore_entera=[respuesta_con(("entrails", (400, 400, 500, 500)))])

        self.analizar(ollama)

        # Lo sexual cuenta una vez; la misma zona como vísceras es otra categoría y se pregunta aparte.
        self.assertEqual(ollama.tipos.count("confirmar_sexual"), 1)
        self.assertEqual(ollama.tipos.count("confirmar_visceras"), 1)

    def test_dos_cajas_que_apenas_se_tocan_se_confirman_las_dos(self):
        # Defecto: descartar cajas por tocarse (y no por solaparse de verdad) perdía una de dos zonas distintas.
        dos = respuesta_con(("penis", (400, 400, 500, 500)), ("penis", (480, 400, 580, 500)))
        ollama = OllamaFalso(entera=[dos])

        self.analizar(ollama)

        self.assertEqual(ollama.tipos.count("confirmar_sexual"), 2)

    def test_una_caja_ajustada_que_ya_esta_tapada_no_se_suma_otra_vez(self):
        # Defecto: dos confirmaciones que devuelven la misma zona la pintaban dos veces y la contaban dos.
        dos = respuesta_con(("penis", (400, 400, 500, 500)), ("penis", (480, 400, 580, 500)))
        entera = respuesta_con(("penis", (0, 0, 1000, 1000)))  # el recorte entero
        adentro = respuesta_con(("penis", (60, 60, 620, 940)))
        ollama = OllamaFalso(entera=[dos], confirmar={"sexual": [entera, adentro]})

        analisis = self.analizar(ollama)

        # Los recortes son (325, 325)-(575, 575) y (405, 325)-(655, 575). La segunda caja ajustada,
        # (420, 340)-(560, 560), queda dentro de la primera: ya está tapada.
        self.assertEqual([c[1:5] for c in analisis.cajas], [(325.0, 325.0, 575.0, 575.0)])

    def test_el_resultado_dice_cuantos_pedazos_se_miraron_y_cuantos_no_se_leyeron(self):
        # Defecto: perder estos números en el paso a `analizar` daba por limpia una portada con pedazos sin leer.
        ollama = OllamaFalso(["no puedo"])

        analisis = self.analizar(ollama, intento=2)

        self.assertEqual((analisis.pedazos, analisis.sin_leer), (17, 1))

    def test_la_pregunta_de_foto_y_las_confirmaciones_miran_el_reloj_del_analisis(self):
        # Defecto: solo las preguntas de detección cortaban al pasar el presupuesto; una portada con
        # muchas cajas seguía confirmando con la GPU ocupada.
        ollama = OllamaFalso()
        relojes = iter([0, 100])
        with self.assertRaises(cp.ErrorDeCensura) as error:
            self.analizar(ollama, reloj=lambda: next(relojes), presupuesto_s=10)
        self.assertEqual(error.exception.motivo, "tiempo_agotado")
        self.assertEqual(ollama.chats(), [])

        ollama = OllamaFalso(entera=[self.PENE])
        # La foto y las 20 preguntas de los diez pedazos pasan (21 llamadas); la confirmación no.
        with self.assertRaises(cp.ErrorDeCensura) as error:
            self.analizar(ollama, reloj=lambda: 1000 if len(ollama.chats()) >= 21 else 0, presupuesto_s=10)
        self.assertEqual(error.exception.motivo, "tiempo_agotado")
        self.assertEqual(len(ollama.chats()), 21)
        self.assertNotIn("confirmar_sexual", ollama.tipos)

    def test_la_pregunta_por_el_texto_tambien_mira_el_reloj(self):
        # Defecto: la última llamada del análisis (el logo y el título) quedaba fuera del presupuesto.
        ollama = OllamaFalso().parchar(self)
        relojes = iter([0, 100])
        plazo = cp.Plazo(reloj=lambda: next(relojes), presupuesto_s=10)
        with self.assertRaises(cp.ErrorDeCensura) as error:
            cp.buscar_texto(self.imagen, cp.ClienteOllama(host="http://ollama.test"), plazo)
        self.assertEqual(error.exception.motivo, "tiempo_agotado")
        self.assertEqual(ollama.chats(), [])


class TestDescargarElModelo(unittest.TestCase):
    def descargar(self, ollama):
        ollama.parchar(self)
        pausas = []
        cliente = cp.ClienteOllama(host="http://ollama.test", pausa=pausas.append, espera_descarga_s=3)
        return cliente.descargar()

    def test_pide_la_descarga_y_confirma_que_ya_no_esta_en_la_gpu(self):
        # Defecto: dar por descargado el modelo sin mirar /api/ps deja 17 GB ocupados para el render.
        ollama = OllamaFalso()
        ollama.cargado = True

        self.assertIs(self.descargar(ollama), True)

        self.assertFalse(ollama.cargado)
        generar = [cuerpo for ruta, cuerpo, _ in ollama.pedidos if ruta == "/api/generate"]
        self.assertEqual(generar, [{"model": cp.MODELO_CENSURA, "keep_alive": 0}])
        self.assertEqual(ollama.apagado_a_la_fuerza, 0)

    def test_si_sigue_cargado_lo_descarga_a_la_fuerza(self):
        # Defecto: un Ollama que ignora keep_alive 0 dejaba el modelo en la GPU para siempre.
        ollama = OllamaFalso(ignora_la_descarga=True)
        ollama.cargado = True

        self.assertIs(self.descargar(ollama), True)

        self.assertEqual(ollama.apagado_a_la_fuerza, 1)

    def test_si_no_se_puede_descargar_dice_que_sigue_cargado(self):
        # Defecto: ocultar que el modelo sigue en la GPU hace fallar el próximo render por memoria sin aviso.
        ollama = OllamaFalso(ignora_la_descarga=True)
        ollama.cargado = True
        ollama.parchar(self)
        with mock.patch.object(cp.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
            cliente = cp.ClienteOllama(host="http://ollama.test", pausa=lambda s: None, espera_descarga_s=3)
            self.assertIs(cliente.descargar(), False)

    def test_con_ollama_caido_no_hay_nada_cargado(self):
        ollama = OllamaFalso()
        ollama.parchar(self)
        error = requests.exceptions.ConnectionError("rechazada")
        with mock.patch.object(requests, "post", side_effect=error), mock.patch.object(
            requests, "get", side_effect=error
        ):
            cliente = cp.ClienteOllama(host="http://ollama.test", pausa=lambda s: None, espera_descarga_s=3)
            self.assertIs(cliente.descargar(), True)


class TestPintar(unittest.TestCase):
    def test_el_relleno_es_negro_opaco_y_no_toca_lo_que_esta_fuera_de_la_caja(self):
        # Defecto: un desenfoque o un pixelado dejan el cuerpo reconocible para un clasificador.
        imagen = Image.new("RGB", (100, 100), (200, 100, 50))

        pintada = cp.pintar_cajas(imagen, [(20, 20, 60, 60)])

        self.assertEqual(pintada.getpixel((20, 20)), (0, 0, 0))
        self.assertEqual(pintada.getpixel((59, 59)), (0, 0, 0))
        self.assertEqual(pintada.getpixel((40, 40)), (0, 0, 0))
        for fuera in ((19, 20), (60, 60), (20, 19), (99, 99)):
            self.assertEqual(pintada.getpixel(fuera), (200, 100, 50), fuera)
        # La imagen que se pasa no se modifica: es la original de la portada.
        self.assertEqual(imagen.getpixel((40, 40)), (200, 100, 50))

    def test_el_margen_no_tapa_el_texto_pero_lo_que_marco_el_modelo_si(self):
        # Defecto: el margen de la caja del cadáver subía sobre el título de Chainsaw Dismemberment
        # (2026-12-04). Y respetar el texto no puede destapar lo que el modelo marcó bajo una letra.
        imagen = Image.new("RGB", (100, 100), (200, 100, 50))
        titulo, letra = (0, 30, 100, 45), (55, 60, 65, 65)

        pintada = cp.pintar_cajas(imagen, [(30, 40, 70, 80)], texto=[titulo, letra], marcadas=[(40, 50, 60, 70)])

        self.assertEqual(pintada.getpixel((50, 42)), (200, 100, 50))  # el margen, dentro del título
        self.assertEqual(pintada.getpixel((50, 46)), (0, 0, 0))  # el margen, fuera del texto
        self.assertEqual(pintada.getpixel((58, 62)), (0, 0, 0))  # lo marcado, bajo la letra
        self.assertEqual(pintada.getpixel((62, 62)), (200, 100, 50))  # la letra, fuera de lo marcado


if __name__ == "__main__":
    unittest.main()
