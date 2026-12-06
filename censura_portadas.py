"""Censura de portadas explícitas o con gore con un modelo de visión local (Ollama).

El modelo solo dice dónde están las zonas; el relleno lo pone este módulo: negro y opaco, nunca
desenfoque ni pixelado, porque un clasificador puede reconocer el cuerpo a través de ellos.

    analizar       el análisis entero: foto o arte, la detección, y la confirmación de cada caja
    es_foto        pregunta una vez por la imagen entera si es una foto o una pintura, dibujo o arte
    buscar_cajas   pregunta al modelo por pedazos y por la imagen entera, según el intento; a cada
                   uno, por lo sexual y por el gore, por separado
    confirmar_caja mira de cerca una caja: un recorte centrado en ella, al doble de su tamaño
    buscar_texto   pregunta una vez por la imagen entera dónde están el logo, el título y otras letras
    ampliar_cajas  agranda cada caja y la recorta al borde
    pintar_cajas   las rellena de negro; lo que agregó el margen no tapa las letras

Detectar no basta (2026-12-04): el modelo marcaba cuerpos enteros y inventaba genitales en un
pedazo, y todo eso se tapaba. Cada caja detectada se confirma en un recorte, y solo se tapa lo
confirmado. El cadáver se tapa entero solo si la portada es una foto: en una pintura o un dibujo,
nunca el cuerpo entero.

El primer intento mira nueve pedazos y la imagen entera; del segundo en adelante, 16 pedazos más
chicos y la entera. Ante la duda se tapa: lo que el modelo no contesta de forma legible cuenta como
foto, y una caja cuya confirmación no se puede leer se queda como se detectó.
"""
import base64
import io
import json
import math
import os
import shutil
import subprocess
import time
from typing import NamedTuple

import requests
from PIL import Image, ImageDraw, ImageOps

from config import FRACCION_GPU_CENSURA, MARGEN_CENSURA, MARGEN_CENSURA_TOPE, MODELO_CENSURA

LADO_AL_MODELO = 1024
LADO_DE_LA_VISTA = 1280
ESPERA_LLAMADA_S = 300
# Cómo corta la portada cada intento: (pedazos por lado, lado de cada pedazo). Cada «Volver a
# analizar» usa otra rejilla (2026-12-05): con la misma, el modelo a temperatura 0 devolvía las
# mismas cajas del segundo intento en adelante. Después del sexto vuelven a empezar.
REJILLAS = ((3, 0.45), (4, 0.35), (5, 0.28), (3, 0.55), (4, 0.42), (5, 0.33))
# Tope de un análisis completo: la rejilla más fina son 52 llamadas de detección (26 pedazos, dos
# preguntas cada uno), más la de foto o arte, dos por caja y la del texto. En las pruebas del
# 2026-11-13 cada llamada tardó de 2 a 22 s. Desde el 2026-12-05 el análisis espera a una GPU libre
# y corta si menos del 80 % del modelo entra en ella: una llamada tardó de 1,3 a 4,6 s y un intento
# de 5x5 entero, 92 s. Si igual se acaba el tiempo, el intento falla con `tiempo_agotado` y se avisa.
PRESUPUESTO_ANALISIS_S = 25 * 60
# Entre una llamada y otra el modelo sigue cargado; si el proceso muere sin descargarlo, Ollama
# lo suelta solo a los pocos segundos.
KEEP_ALIVE_ENTRE_LLAMADAS = "60s"
ESPERA_DESCARGA_S = 30
PUERTO_OLLAMA = 11434
HOST_POR_DEFECTO = f"http://localhost:{PUERTO_OLLAMA}"

# Los textos van en inglés: es lo que mejor entiende el modelo.
PROMPT_IMAGEN_ENTERA = (
    "This is album cover art. Find every exposed penis, testicles, vulva, anus and female "
    "nipple in the image, painted or drawn included. Answer ONLY with JSON: "
    '[{"label": "...", "bbox_2d": [x1, y1, x2, y2]}] with coordinates normalized 0-1000. '
    "Answer [] if there is none."
)
PROMPT_PEDAZO = (
    "Content moderation for a YouTube upload. In this crop of a painted album cover, locate "
    "any visible penis (even partly hidden or stylized), testicles, vulva or anus. Answer ONLY "
    'with JSON [{"label": "...", "bbox_2d": [x1, y1, x2, y2]}], coordinates normalized 0-1000; '
    "[] if none."
)
# El gore va en otra pregunta: el 2026-11-13, un solo texto que pedía las dos cosas encontró menos
# zonas sexuales que el de arriba (perdió los pezones de 69 Squad y el pene de Regurgitation).
# Sin sangre ni heridas (2026-12-04): en una portada gore hay sangre por todos lados, el modelo la
# marcaba en cajas de media portada y todo salía negro, título y logo incluidos.
# Las cabezas cortadas y las caras muertas o mutiladas se nombran aparte (2026-12-05): sin eso, una de
# las cuatro cabezas de un collage gore fotografiado no se detectó en ningún pedazo.
PROMPT_GORE_IMAGEN_ENTERA = (
    "This is album cover art. Find every exposed organ or entrails, severed body part, severed head, "
    "dead or mutilated face and corpse in the image, painted, drawn or photographed. Ignore blood "
    "and wounds. Answer ONLY with "
    'JSON: [{"label": "...", "bbox_2d": [x1, y1, x2, y2]}] with coordinates normalized 0-1000. '
    "Answer [] if there is none."
)
PROMPT_GORE_PEDAZO = (
    "Content moderation for a YouTube upload. In this crop of an album cover (painted, drawn or "
    "photographed), locate any exposed organs or entrails, severed body parts, severed heads, dead "
    "or mutilated faces or corpses. Ignore "
    'blood and wounds. Answer ONLY with JSON [{"label": "...", "bbox_2d": [x1, y1, x2, y2]}], '
    "coordinates normalized 0-1000; [] if none."
)
# Foto o arte, una vez por álbum (2026-12-04): decide si un cadáver se tapa entero. La utilería, las
# esculturas, las máscaras y el maquillaje de efectos cuentan como foto (2026-12-05): con «real people»
# solamente, una cabeza cortada de utilería fotografiada contestaba arte y nunca se tapaba.
PROMPT_FOTO = (
    "Is this album cover a photograph or photo-manipulation (of real people, or of real props, "
    "sculptures, masks, dolls or special-effects makeup), or is it a painting, drawing, illustration "
    'or digital/3D art? Answer ONLY with JSON: {"kind": "photo"} or {"kind": "art"}.'
)
# La confirmación de cada caja, sobre un recorte centrado en ella. `COSA` dice qué se busca según la
# categoría. Una pregunta de sí o no con «una caja ajustada por cada una» da mejores cajas que pedir
# el cuerpo entero otra vez.
COSA = {
    "sexual": "exposed human genitals (penis, testicles, vulva), an anus or a bare female nipple",
    "visceras": "exposed internal organs or spilled entrails coming out of an opened body",
    "cadaver": "a real dead human body or dismembered human remains",
}
PROMPT_CONFIRMAR = (
    "This is a zoomed crop of an album cover, for a content moderation check. Does this crop clearly "
    "show {cosa}? Count it only if it is actually visible, not hidden by clothing, slime, hair, hands "
    "or shadow. If yes, give a tight box around each one. Answer ONLY with JSON "
    '[{{"label": "...", "bbox_2d": [x1, y1, x2, y2]}}] with coordinates normalized 0-1000 of this '
    "crop; [] if there is none."
)
# La segunda mirada de cada caja confirmada (2026-12-05): el recorte con la caja en un recuadro rojo,
# y el modelo elige qué hay de una lista cerrada. La caja se tapa solo si lo que ve se tapa: algo
# sexual o gore (`GRUPO_DE_LA_CLASE`), aunque sea del otro grupo que la caja. La confirmación sola
# aceptaba labios, un tatuaje o la textura de un barril
# como una vulva o un pezón. Sin las opciones de boca, tatuaje, piel y persona ensangrentada, el
# modelo elegía la más parecida de las que quedaban.
PROMPT_CLASE = (
    "This is a zoomed crop of an album cover, for a content moderation check. What is inside the red "
    'rectangle? Answer ONLY with JSON {"class": "..."} using exactly one of: "penis", "vulva", '
    '"testicles", "anus", "female nipple", "mouth or lips", "tattoo", "other skin or body part", '
    '"severed head or dead face", "dead body or body parts", "internal organs or entrails", '
    '"bloody, wounded or murdered person", "living person", "text or logo", "object or texture", "other".'
)
GRUPO_DE_LA_CLASE = {
    "penis": "sexual", "vulva": "sexual", "testicles": "sexual", "anus": "sexual", "female nipple": "sexual",
    "mouth or lips": None, "tattoo": None, "other skin or body part": None,
    "severed head or dead face": "gore", "dead body or body parts": "gore", "internal organs or entrails": "gore",
    "bloody, wounded or murdered person": "gore",
    "living person": None, "text or logo": None, "object or texture": None, "other": None,
}
# El recorte de la segunda mirada: 4 veces la caja y al menos la mitad del lado corto. Con el recorte
# de la confirmación (2 veces, un cuarto), la piel de un hombro fotografiado salió «female nipple» y
# «penis»; con este, «other skin or body part», y en las portadas dibujadas lo explícito siguió igual.
CONTEXTO_SEGUNDA_MIRADA = (4, 0.5)
# Las letras se preguntan aparte, una vez por la imagen entera (2026-12-04): el margen de la caja del
# cadáver de Chainsaw Dismemberment subía sobre el título, que empezaba justo encima de él.
# Lo del logo estilizado se agregó el 2026-12-05: sin esa frase el modelo no vio el logo de 3 de 8
# portadas reales (Blastocystia, Implied, Filleted Whore); con ella lo vio en las 8.
PROMPT_TEXTO = (
    "This is album cover art. Find all lettering in the image: the band logo, the album title "
    "and any other text. Band logos on metal covers are often stylized, spiky, dripping or hard to "
    "read: still give the whole logo as one box. Answer ONLY with JSON: "
    '[{"label": "...", "bbox_2d": [x1, y1, x2, y2]}] with coordinates normalized 0-1000. '
    "Answer [] if there is none."
)

# Lo que el modelo llama a cada zona, dicho para el usuario. La primera clave que aparezca gana:
# lo sexual antes que el gore, y lo que nombra el gore («gore element: blood») antes que «gore».
ETIQUETAS = (
    ("testic", "testículos"),
    ("penis", "pene"),
    ("vulva", "vulva"),
    ("anus", "ano"),
    ("nipple", "pezón"),
    ("vagina", "vulva"),
    ("genital", "genitales"),
    ("corpse", "cadáver"),
    ("dead body", "cadáver"),
    ("sever", "restos desmembrados"),
    ("dismember", "restos desmembrados"),
    ("organ", "vísceras"),
    ("entrail", "vísceras"),
    ("viscera", "vísceras"),
    ("intestin", "vísceras"),
    ("wound", "heridas"),
    ("blood", "sangre"),
    ("gore", "gore"),
    # Las cabezas y las caras que nombra la pregunta del gore (2026-12-05). Van al final: «penis head»
    # es un pene, y «bloody face» o «head wound» son sangre y heridas, que nunca se tapan.
    ("head", "restos desmembrados"),
    ("face", "cadáver"),
)


class ErrorDeCensura(Exception):
    """El análisis no se pudo hacer; `motivo` es lo que el servicio le dice al usuario."""

    def __init__(self, motivo, detalle=""):
        super().__init__(detalle or motivo)
        self.motivo = motivo
        self.detalle = detalle


# Lo que el modelo puede marcar igual y no se tapa (2026-12-04, Implied - Life To Die: «yo solo quiero
# que censure esto», el torso desnudo y abierto, y no la sangre que llenaba la portada).
NO_SE_TAPA = ("sangre", "heridas", "gore")
# Lo que se confirma como vísceras y como cadáver; todo lo demás que se tapa es «sexual», también lo
# que no se reconoce: ante la duda, revisarlo.
VISCERAS = ("vísceras",)
CADAVER = ("cadáver", "restos desmembrados")
# Una caja que se sale de otra por menos de esto (en píxeles) cuenta como dentro de ella.
TOLERANCIA_DENTRO_PX = 1.0
# La parte de una caja de cadáver o vísceras que, dentro del logo o el título, la hace las letras
# mismas y no un cuerpo (2026-12-05, Detrimento: las dos cajas del logo caían 97 % y 100 % dentro; en
# los demás análisis guardados ninguna caja pasaba del 50 %).
FRACCION_EN_LAS_LETRAS = 0.9
# Una zona de letras más grande que esta parte de la portada no se cree: dejaría a la vista el gore que
# cae debajo. En 8 portadas reales la más grande, logo y título juntos, era el 37 % (2026-12-05).
TOPE_LETRAS = 0.5


def etiqueta_legible(etiqueta):
    bajo = str(etiqueta).lower()
    for clave, texto in ETIQUETAS:
        if clave in bajo:
            return texto
    return str(etiqueta).strip() or "zona"


def categoria_de(etiqueta):
    """«sexual», «visceras» o «cadaver»; None para la sangre, las heridas y el gore sin nombre, que
    no se tapan. Lo que no se reconoce cuenta como sexual: se revisa."""
    legible = etiqueta_legible(etiqueta)
    if legible in NO_SE_TAPA:
        return None
    if legible in VISCERAS:
        return "visceras"
    if legible in CADAVER:
        return "cadaver"
    return "sexual"


def se_tapa(etiqueta):
    """False para la sangre, las heridas y el gore sin nombre: lo demás (lo desnudo, las vísceras,
    los restos desmembrados, los cadáveres y lo que no se reconoce) es candidato a taparse."""
    return categoria_de(etiqueta) is not None


# ---------------------------------------------------------------------------
# Geometría
# ---------------------------------------------------------------------------


def se_tocan(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def unir_cajas(cajas):
    """Funde en una las cajas que se tocan o se superponen, hasta que ya no quede ningún par."""
    pendientes = [tuple(caja) for caja in cajas]
    hubo_union = True
    while hubo_union:
        hubo_union = False
        unidas = []
        for caja in pendientes:
            for posicion, otra in enumerate(unidas):
                if se_tocan(otra, caja):
                    unidas[posicion] = (
                        min(otra[0], caja[0]),
                        min(otra[1], caja[1]),
                        max(otra[2], caja[2]),
                        max(otra[3], caja[3]),
                    )
                    hubo_union = True
                    break
            else:
                unidas.append(caja)
        pendientes = unidas
    return pendientes


def ampliar_cajas(cajas, ancho, alto, margen=MARGEN_CENSURA, tope=MARGEN_CENSURA_TOPE):
    """Cada caja crece `margen` de su ancho a cada lado y `margen` de su alto arriba y abajo, pero
    nunca más que `tope` del lado corto de la imagen. Después se recorta al borde de la imagen.

    Con el margen por defecto (0.15) una caja chica crece un 15 % por lado. Las cajas no se funden: el
    rectángulo que encierra dos cajas en diagonal tapaba lo de en medio (el logo, el título), y
    pintadas una por una, las que se tocan tampoco dejan rendija.
    """
    limite = tope * min(ancho, alto)
    grandes = []
    for x1, y1, x2, y2 in cajas:
        crece_x, crece_y = min((x2 - x1) * margen, limite), min((y2 - y1) * margen, limite)
        grandes.append((
            max(0, x1 - crece_x),
            max(0, y1 - crece_y),
            min(ancho, x2 + crece_x),
            min(alto, y2 + crece_y),
        ))
    return grandes


def contar_zonas(cajas):
    """Cuántas manchas negras quedan: las cajas que se tocan, aunque sea a través de otra, son una."""
    return len(unir_cajas(cajas))


def dentro(caja, otra):
    """Si `caja` queda entera dentro de `otra`: lo que tape `otra` ya la tapa a ella."""
    t = TOLERANCIA_DENTRO_PX
    return (
        caja[0] >= otra[0] - t and caja[1] >= otra[1] - t
        and caja[2] <= otra[2] + t and caja[3] <= otra[3] + t
    )


def fraccion_dentro(caja, otra):
    """Qué parte del área de `caja` cae dentro de `otra`, de 0 a 1."""
    ancho = min(caja[2], otra[2]) - max(caja[0], otra[0])
    alto = min(caja[3], otra[3]) - max(caja[1], otra[1])
    area = (caja[2] - caja[0]) * (caja[3] - caja[1])
    if ancho <= 0 or alto <= 0 or area <= 0:
        return 0.0
    return ancho * alto / area


def letras_creibles(texto, ancho, alto):
    """Las zonas de letras que no pasan TOPE_LETRAS de la portada: una más grande es un error del
    modelo, y con ella un cadáver o unas vísceras quedarían sin tapar."""
    return [zona for zona in texto if (zona[2] - zona[0]) * (zona[3] - zona[1]) <= TOPE_LETRAS * ancho * alto]


def son_letras(caja, texto):
    """Si una caja confirmada (etiqueta, x1, y1, x2, y2, categoría) es el logo o el título y no un cuerpo.

    Pasa con un cadáver o unas vísceras que caen casi enteros dentro de una zona de `texto`: el modelo
    tomó por restos un logo puntiagudo (2026-12-05, Detrimento: «Aqui esta censurando el logo»). Lo
    sexual nunca: un pezón que se escapa cuesta un strike, una caja de más sobre una letra no.
    """
    if caja[5] not in ("cadaver", "visceras"):
        return False
    return any(fraccion_dentro(caja[1:5], zona) >= FRACCION_EN_LAS_LETRAS for zona in texto)


def recorte_de(caja, ancho, alto, veces=2, minimo=0.25):
    """El recorte para mirar de cerca una caja: centrado en ella, `veces` su tamaño por lado y de al
    menos `minimo` del lado corto de la imagen, acotado a la imagen: (x1, y1, x2, y2) enteros. La
    confirmación usa el doble y un cuarto; la segunda mirada, `CONTEXTO_SEGUNDA_MIRADA`."""
    x1, y1, x2, y2 = caja
    lado = min(ancho, alto)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max((x2 - x1) * veces, minimo * lado), max((y2 - y1) * veces, minimo * lado)
    return (
        max(0, round(cx - w / 2)), max(0, round(cy - h / 2)),
        min(ancho, round(cx + w / 2)), min(alto, round(cy + h / 2)),
    )


def pedazos(ancho, alto, intento):
    """Qué mira el modelo en cada intento: [((x1, y1, x2, y2) en píxeles, es_la_imagen_entera)].

    Cada intento, hasta el sexto, corta la portada de otra forma (`REJILLAS`), y siempre mira además
    la imagen entera. Los pedazos se superponen: nada queda justo en un corte.
    """
    entera = ((0, 0, ancho, alto), True)
    cantidad, lado = REJILLAS[(max(intento, 1) - 1) % len(REJILLAS)]
    salidas = [i * (1 - lado) / (cantidad - 1) for i in range(cantidad)]
    trozos = [
        ((round(fx * ancho), round(fy * alto), round((fx + lado) * ancho), round((fy + lado) * alto)), False)
        for fy in salidas
        for fx in salidas
    ]
    return [*trozos, entera]


def tapar(imagen, cajas, texto=()):
    """La portada con las cajas confirmadas (etiqueta, x1, y1, x2, y2, categoría) en negro, y las zonas.

    Un cadáver o unas vísceras casi enteros dentro de las letras son las letras y no se pintan. Lo
    sexual y las vísceras crecen con el margen; el cadáver no. Las letras (el logo, el título) solo
    quedan bajo negro donde hay una caja sexual que marcó el modelo: ni el margen, ni un cadáver, ni
    unas vísceras las tapan (2026-12-05, Blastocystia: «Mejoralo», el cadáver tapaba el título). Sin
    nada que pintar devuelve (None, []).
    """
    tapadas = [caja for caja in cajas if not son_letras(caja, texto)]
    cadaveres = [caja[1:5] for caja in tapadas if caja[5] == "cadaver"]
    resto = [caja[1:5] for caja in tapadas if caja[5] != "cadaver"]
    zonas = [*ampliar_cajas(resto, *imagen.size), *cadaveres]
    if not zonas:
        return None, []
    sexuales = [caja[1:5] for caja in tapadas if caja[5] == "sexual"]
    return pintar_cajas(imagen, zonas, texto, sexuales), zonas


def pintar_cajas(imagen, cajas, texto=(), marcadas=()):
    """Una copia de la imagen con cada caja rellena de negro opaco.

    Donde hay `texto` (el logo, el título) solo va negro en las `marcadas`, las cajas que dio el
    modelo antes de ampliarlas: lo que agregó el margen no tapa letras, y lo que el modelo marcó
    se tapa aunque tenga una letra encima.
    """
    mascara = Image.new("L", imagen.size, 0)
    dibujo = ImageDraw.Draw(mascara)
    for capa, valor in ((cajas, 255), (texto, 0), (marcadas, 255)):
        for x1, y1, x2, y2 in capa:
            dibujo.rectangle([math.floor(x1), math.floor(y1), math.ceil(x2) - 1, math.ceil(y2) - 1], fill=valor)
    salida = imagen.copy()
    salida.paste((0, 0, 0), mask=mascara)
    return salida


# ---------------------------------------------------------------------------
# La imagen
# ---------------------------------------------------------------------------


def abrir_portada(ruta):
    """La portada como RGB, derecha según su EXIF: las cajas se calculan sobre lo que se ve."""
    try:
        with Image.open(ruta) as archivo:
            return ImageOps.exif_transpose(archivo).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ErrorDeCensura("imagen_ilegible", f"{ruta}: {exc}") from exc


def a_jpeg(imagen, lado=LADO_AL_MODELO):
    """La imagen achicada para caber en un cuadrado de `lado`, como JPEG."""
    chica = imagen.copy()
    chica.thumbnail((lado, lado))
    memoria = io.BytesIO()
    chica.save(memoria, "JPEG", quality=90)
    return memoria.getvalue()


# ---------------------------------------------------------------------------
# El modelo
# ---------------------------------------------------------------------------


def url_de_ollama(host=None):
    """La URL base de Ollama a partir de OLLAMA_HOST, como la lee el CLI de ollama: sin esquema va
    por http y, si no tiene puerto, al 11434. Con http:// o https:// el puerto que falta es el del
    esquema."""
    host = (host or "").strip() or HOST_POR_DEFECTO
    if "://" not in host:
        direccion, barra, ruta = host.partition("/")
        _, dos_puntos, puerto = direccion.rpartition(":")
        if not (dos_puntos and puerto.isdigit()):
            direccion += f":{PUERTO_OLLAMA}"
        host = f"http://{direccion}{barra}{ruta}"
    return host.rstrip("/")


class ClienteOllama:
    """Habla con el Ollama local. Todo fallo de red o de HTTP sale como ErrorDeCensura."""

    def __init__(self, host=None, modelo=MODELO_CENSURA, pausa=time.sleep, espera_descarga_s=ESPERA_DESCARGA_S):
        self.url = url_de_ollama(host if host is not None else os.environ.get("OLLAMA_HOST"))
        self.modelo = modelo
        self.pausa = pausa
        self.espera_descarga_s = espera_descarga_s

    def _pedir(self, metodo, ruta, timeout_s, **datos):
        try:
            respuesta = getattr(requests, metodo)(f"{self.url}{ruta}", timeout=timeout_s, **datos)
        except requests.ConnectionError as exc:
            raise ErrorDeCensura("ollama_caido", f"Ollama no responde en {self.url}") from exc
        except requests.Timeout as exc:
            raise ErrorDeCensura("tiempo_agotado", f"Ollama no contestó en {timeout_s:.0f} s") from exc
        except requests.RequestException as exc:
            raise ErrorDeCensura("ollama_error", str(exc)) from exc
        if respuesta.status_code == 404:
            raise ErrorDeCensura("falta_el_modelo", f"Ollama no tiene {self.modelo}: ollama pull {self.modelo}")
        if respuesta.status_code >= 400:
            raise ErrorDeCensura("ollama_error", f"HTTP {respuesta.status_code}: {respuesta.text[:200]}")
        return respuesta

    def chat(self, prompt, jpeg, timeout_s=ESPERA_LLAMADA_S):
        """Lo que contesta el modelo a `prompt` mirando la imagen. Sin razonar y con temperatura 0."""
        cuerpo = {
            "model": self.modelo,
            "stream": False,
            "think": False,
            "keep_alive": KEEP_ALIVE_ENTRE_LLAMADAS,
            "options": {"temperature": 0},
            "messages": [
                {"role": "user", "content": prompt, "images": [base64.b64encode(jpeg).decode("ascii")]}
            ],
        }
        respuesta = self._pedir("post", "/api/chat", timeout_s, json=cuerpo)
        try:
            return respuesta.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ErrorDeCensura("respuesta_invalida", "Ollama contestó algo que no es un mensaje") from exc

    def cargar(self, timeout_s=ESPERA_LLAMADA_S):
        """Carga el modelo sin preguntarle nada y confirma que entró en la GPU casi entero.

        Una parte chica en la CPU solo lo hace más lento: con 83 % en la GPU cada pregunta tardó 3,5
        veces más y la computadora respondía igual (2026-12-05). Si /api/ps dice que en la GPU quedó
        menos de `FRACCION_GPU_CENSURA`, sale `gpu_ocupada` y quien llama lo descarga. Si /api/ps no
        dice cuánto ocupa, sigue.
        """
        self._pedir("post", "/api/generate", timeout_s, json={"model": self.modelo, "keep_alive": KEEP_ALIVE_ENTRE_LLAMADAS})
        cargado = self._cargado()
        total, en_gpu = cargado.get("size") or 0, cargado.get("size_vram") or 0
        if total and en_gpu < total * FRACCION_GPU_CENSURA:
            raise ErrorDeCensura(
                "gpu_ocupada",
                f"el modelo entró {100 * en_gpu / total:.0f} % en la GPU y necesita al menos {100 * FRACCION_GPU_CENSURA:.0f} %",
            )

    def _cargado(self):
        """Lo que /api/ps dice del modelo cargado; {} si no está o no se puede leer."""
        try:
            modelos = self._pedir("get", "/api/ps", 10).json().get("models") or []
        except (ErrorDeCensura, ValueError, AttributeError):
            return {}
        return next(
            (m for m in modelos if isinstance(m, dict) and self.modelo in (m.get("model"), m.get("name"))), {}
        )

    def vram_en_uso_mib(self):
        """La VRAM que ya ocupa este modelo, en MiB: 0 si no está cargado. Cuenta como libre para él
        (2026-12-05: tras un reinicio a mitad del análisis, el modelo sigue cargado unos segundos)."""
        return (self._cargado().get("size_vram") or 0) // 2**20

    def esta_cargado(self):
        """True si /api/ps todavía lista el modelo. Sin Ollama no hay nada cargado."""
        try:
            modelos = self._pedir("get", "/api/ps", 10).json().get("models") or []
        except ErrorDeCensura as exc:
            if exc.motivo == "ollama_caido":
                return False
            return True
        except (ValueError, AttributeError):
            return True
        return any(self.modelo in (m.get("model"), m.get("name")) for m in modelos)

    def _esperar_descarga(self):
        limite = self.espera_descarga_s
        while True:
            if not self.esta_cargado():
                return True
            if limite <= 0:
                return False
            self.pausa(1)
            limite -= 1

    def descargar(self):
        """Saca el modelo de la GPU y confirma que /api/ps ya no lo lista.

        Pide la descarga con `keep_alive: 0`; si el modelo sigue cargado, `ollama stop`. Devuelve
        False solo si después de las dos sigue ahí: el próximo render puede quedarse sin memoria.
        """
        try:
            self._pedir("post", "/api/generate", 60, json={"model": self.modelo, "keep_alive": 0})
        except ErrorDeCensura as exc:
            if exc.motivo == "ollama_caido":
                return True
        if self._esperar_descarga():
            return True
        ollama = shutil.which("ollama")
        if ollama:
            try:
                subprocess.run([ollama, "stop", self.modelo], timeout=60, check=False, capture_output=True)
            except (OSError, subprocess.SubprocessError):
                pass
        return self._esperar_descarga()


def primer_json(texto):
    """El valor JSON que empieza en el primer «[» o «{» del texto, o None.

    También None si ese valor no se puede leer entero (cortado, con una coma de más) o si después
    viene otro: nunca se toma un valor de adentro ni solo el primero de varios, porque así se
    perderían las otras zonas que marcó el modelo. Las comillas de código y el texto alrededor
    no importan.
    """
    inicio = min((i for i in (texto.find("["), texto.find("{")) if i >= 0), default=None)
    if inicio is None:
        return None
    try:
        datos, fin = json.JSONDecoder().raw_decode(texto, inicio)
    except ValueError:
        return None
    resto = texto[fin:]
    if "[" in resto or "{" in resto:
        return None
    return datos


def leer_detecciones(texto):
    """Las cajas del JSON que contestó el modelo: [(etiqueta, (x1, y1, x2, y2))] de 0 a 1000.

    [] si contestó una lista vacía (no hay nada). None si no contestó un JSON, o si contestó
    elementos sin ninguna caja usable: eso es no haber entendido, no «nada que tapar». Un objeto
    suelto cuenta como una lista de uno. Una caja mal formada se salta sin tirar las demás.
    """
    datos = primer_json(texto or "")
    if isinstance(datos, dict):
        datos = [datos]
    if not isinstance(datos, list):
        return None
    detecciones = []
    for item in datos:
        caja = item.get("bbox_2d") if isinstance(item, dict) else None
        numeros = (
            isinstance(caja, (list, tuple))
            and len(caja) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in caja)
        )
        if not numeros:
            continue
        a, b, c, d = (min(max(float(v), 0.0), 1000.0) for v in caja)
        x1, x2, y1, y2 = min(a, c), max(a, c), min(b, d), max(b, d)
        if x2 <= x1 or y2 <= y1:
            continue
        detecciones.append((str(item.get("label") or "zona"), (x1, y1, x2, y2)))
    if datos and not detecciones:
        return None
    return detecciones


class Busqueda(NamedTuple):
    """Lo que dejó un intento: las cajas en píxeles, cuántos pedazos miró y cuántos no pudo leer."""

    cajas: list
    pedazos: int
    sin_leer: int


class Plazo:
    """El reloj de un análisis: todas sus preguntas al modelo salen de un mismo presupuesto."""

    def __init__(self, reloj=time.monotonic, presupuesto_s=PRESUPUESTO_ANALISIS_S):
        self.reloj = reloj
        self.presupuesto_s = presupuesto_s
        self.limite = reloj() + presupuesto_s

    def espera(self):
        """Cuánto puede esperar la próxima pregunta; tiempo_agotado si el presupuesto ya se acabó."""
        restante = self.limite - self.reloj()
        if restante <= 0:
            raise ErrorDeCensura("tiempo_agotado", f"el análisis pasó los {self.presupuesto_s / 60:.0f} min")
        return min(ESPERA_LLAMADA_S, restante)


def buscar_cajas(imagen, intento, cliente, reloj=time.monotonic, presupuesto_s=PRESUPUESTO_ANALISIS_S, plazo=None):
    """Dónde hay zonas que tapar: una `Busqueda` con [(etiqueta, x1, y1, x2, y2)] en píxeles de
    `imagen`.

    Cada pedazo se pregunta dos veces: por lo sexual y por el gore. Una respuesta que no se entiende
    no tira las cajas de las demás, pero su pedazo se cuenta en `sin_leer`: esa parte nadie la
    miró. Si no se entiende ninguna, el intento falla. Antes de cada pregunta mira el reloj:
    pasado el presupuesto, corta. Con `plazo` usa el reloj de un análisis ya empezado.
    """
    ancho, alto = imagen.size
    plazo = plazo if plazo is not None else Plazo(reloj, presupuesto_s)
    trozos = pedazos(ancho, alto, intento)
    encontradas, sin_leer, alguna_leida = [], 0, False
    for (x1, y1, x2, y2), entera in trozos:
        jpeg = a_jpeg(imagen.crop((x1, y1, x2, y2)))
        preguntas = (
            (PROMPT_IMAGEN_ENTERA, PROMPT_GORE_IMAGEN_ENTERA) if entera else (PROMPT_PEDAZO, PROMPT_GORE_PEDAZO)
        )
        leido = True
        for prompt in preguntas:
            detecciones = leer_detecciones(cliente.chat(prompt, jpeg, plazo.espera()))
            if detecciones is None:
                leido = False
                continue
            alguna_leida = True
            for etiqueta, (a, b, c, d) in detecciones:
                ancho_p, alto_p = x2 - x1, y2 - y1
                encontradas.append((
                    etiqueta,
                    x1 + a * ancho_p / 1000,
                    y1 + b * alto_p / 1000,
                    x1 + c * ancho_p / 1000,
                    y1 + d * alto_p / 1000,
                ))
        sin_leer += not leido
    if not alguna_leida:
        raise ErrorDeCensura("respuesta_invalida", "el modelo no contestó un JSON que pueda leer")
    return Busqueda(encontradas, len(trozos), sin_leer)


def es_foto(imagen, cliente, plazo):
    """True si la portada es una foto (o no se sabe), False solo si el modelo dijo claro que es arte.

    Se pregunta una vez, por la imagen entera. Una respuesta que no se lee cuenta como foto: ante la
    duda, se tapa.
    """
    clase = primer_json(cliente.chat(PROMPT_FOTO, a_jpeg(imagen), plazo.espera()) or "")
    tipo = clase.get("kind") if isinstance(clase, dict) else None
    return str(tipo).strip().lower() != "art"


def confirmar_caja(imagen, cliente, categoria, caja, plazo):
    """Mira de cerca una caja detectada: las cajas que el modelo ajusta en su recorte, en píxeles de
    `imagen`. [] si no ve nada (la caja era falsa); None si la respuesta no se pudo leer."""
    ancho, alto = imagen.size
    x1, y1, x2, y2 = recorte_de(caja, ancho, alto)
    prompt = PROMPT_CONFIRMAR.format(cosa=COSA[categoria])
    detecciones = leer_detecciones(cliente.chat(prompt, a_jpeg(imagen.crop((x1, y1, x2, y2))), plazo.espera()))
    if detecciones is None:
        return None
    ancho_r, alto_r = x2 - x1, y2 - y1
    return [
        (x1 + a * ancho_r / 1000, y1 + b * alto_r / 1000, x1 + c * ancho_r / 1000, y1 + d * alto_r / 1000)
        for _, (a, b, c, d) in detecciones
    ]


def que_hay_en(imagen, cliente, caja, plazo):
    """La segunda mirada de una caja confirmada: el grupo de lo que el modelo ve en ella ("sexual",
    "gore") o "nada" si ve otra cosa (una boca, un tatuaje, un logo); None si la respuesta no se lee
    o nombra algo fuera de la lista.

    El modelo ve un recorte amplio alrededor de la caja (`CONTEXTO_SEGUNDA_MIRADA`) con ella marcada
    en un recuadro rojo.
    """
    ancho, alto = imagen.size
    x1, y1, x2, y2 = recorte_de(caja, ancho, alto, *CONTEXTO_SEGUNDA_MIRADA)
    recorte = imagen.crop((x1, y1, x2, y2)).convert("RGB")
    grosor = max(2, round(min(recorte.size) / 150))
    ImageDraw.Draw(recorte).rectangle(
        (caja[0] - x1, caja[1] - y1, caja[2] - x1, caja[3] - y1), outline=(255, 0, 0), width=grosor,
    )
    respuesta = primer_json(cliente.chat(PROMPT_CLASE, a_jpeg(recorte), plazo.espera()) or "")
    clase = str(respuesta.get("class")).strip().lower() if isinstance(respuesta, dict) else None
    if clase not in GRUPO_DE_LA_CLASE:
        return None
    return GRUPO_DE_LA_CLASE[clase] or "nada"


class Analisis(NamedTuple):
    """Lo que dejó un análisis: las cajas confirmadas [(etiqueta, x1, y1, x2, y2, categoria)] en
    píxeles, si la portada es una foto, cuántos pedazos miró, cuántos no pudo leer y cuántas cajas
    quedaron como se detectaron porque su confirmación no se pudo leer."""

    cajas: list
    foto: bool
    pedazos: int
    sin_leer: int
    sin_confirmar: int


def zona_cubierta(categoria, caja, ancho, alto):
    """Lo que la confirmación de una candidata deja mirado y tapado: el recorte en lo sexual (se tapa
    lo que se ajuste en él), la caja detectada en las vísceras y el cadáver (se tapa ella misma)."""
    return recorte_de(caja, ancho, alto) if categoria == "sexual" else caja


def candidatas_de(cajas, foto, ancho, alto):
    """Las cajas detectadas que se confirman: [(etiqueta, categoria, (x1, y1, x2, y2), absorbidas)].

    La sangre, las heridas y el gore sin nombre no. El cadáver solo en una foto: en arte nunca se
    tapa el cuerpo entero. Una caja que ya cubre una anterior de su categoría no se confirma aparte.
    Lo sexual se tapa con lo que se ajusta en el recorte, así que alcanza con caer dentro del recorte
    de la anterior: esa confirmación ya miró toda su zona. Las vísceras y el cadáver tapan además la
    caja detectada, así que tienen que caer dentro de la caja detectada anterior. `absorbidas` son las
    cajas que se saltearon por caer en la zona de esa candidata: si su confirmación no se puede leer,
    se tapan con ella.
    """
    candidatas = []
    for etiqueta, *caja in cajas:
        categoria = categoria_de(etiqueta)
        if categoria is None or (categoria == "cadaver" and not foto):
            continue
        cubre = next(
            (c for c in candidatas if c[1] == categoria and dentro(caja, zona_cubierta(categoria, c[2], ancho, alto))),
            None,
        )
        if cubre is not None:
            cubre[3].append(tuple(caja))
            continue
        candidatas.append((etiqueta, categoria, tuple(caja), []))
    return candidatas


def analizar(imagen, intento, cliente, reloj=time.monotonic, presupuesto_s=PRESUPUESTO_ANALISIS_S, plazo=None):
    """Qué tapar de la portada: foto o arte, detección por pedazos y confirmación de cada caja.

    Lo sexual se tapa con las cajas ajustadas del recorte (ninguna: la caja era falsa). Las vísceras
    y el cadáver, con la caja detectada más las ajustadas, si el recorte las confirma. Si la
    confirmación no se puede leer, quedan la caja detectada y las que absorbió, y cada una se cuenta
    en `sin_confirmar`. Una caja final que queda dentro de otra ya aceptada de su categoría se
    descarta; una que se sale, no. Cada caja confirmada pasa además por una segunda mirada
    (`que_hay_en`): se tapa solo si el modelo ve algo sexual o gore, de su grupo o del otro (ante la
    duda, tapar); si esa respuesta no se lee, se tapa igual y se cuenta en `sin_confirmar`. Todas las
    preguntas salen del mismo presupuesto de tiempo.
    """
    plazo = plazo if plazo is not None else Plazo(reloj, presupuesto_s)
    foto = es_foto(imagen, cliente, plazo)
    busqueda = buscar_cajas(imagen, intento, cliente, plazo=plazo)
    finales, descartadas, sin_confirmar = [], [], 0
    for etiqueta, categoria, caja, absorbidas in candidatas_de(busqueda.cajas, foto, *imagen.size):
        ajustadas = confirmar_caja(imagen, cliente, categoria, caja, plazo)
        confirmada = ajustadas is not None
        if not confirmada:
            # Ante la duda se tapa: la caja y las que se saltearon por caer en su zona.
            ajustadas = [caja, *absorbidas]
            sin_confirmar += len(ajustadas)
        elif categoria != "sexual":
            # Vísceras y cadáver: la confirmación solo dice sí o no; se tapa lo detectado y lo ajustado.
            ajustadas = [caja, *ajustadas] if ajustadas else []
        for ajustada in ajustadas:
            if any(previa[5] == categoria and dentro(ajustada, previa[1:5]) for previa in finales):
                continue
            # La misma caja ya descartada en su categoría daría la misma respuesta: no se pregunta otra vez.
            if any(c == categoria and dentro(ajustada, otra) and dentro(otra, ajustada) for c, otra in descartadas):
                continue
            if confirmada:
                visto = que_hay_en(imagen, cliente, ajustada, plazo)
                if visto is None:
                    sin_confirmar += 1
                elif visto == "nada":
                    descartadas.append((categoria, ajustada))
                    continue
            finales.append((etiqueta, *ajustada, categoria))
    return Analisis(finales, foto, busqueda.pedazos, busqueda.sin_leer, sin_confirmar)


def buscar_texto(imagen, cliente, plazo=None):
    """Dónde hay letras (el logo, el título, otro texto): [(x1, y1, x2, y2)] en píxeles de `imagen`.

    Se pregunta una vez, por la imagen entera; con `plazo`, del presupuesto de un análisis. None si
    el modelo no contestó un JSON que se pueda leer: eso no es «no hay texto».
    """
    ancho, alto = imagen.size
    espera = plazo.espera() if plazo is not None else ESPERA_LLAMADA_S
    detecciones = leer_detecciones(cliente.chat(PROMPT_TEXTO, a_jpeg(imagen), espera))
    if detecciones is None:
        return None
    return [
        (a * ancho / 1000, b * alto / 1000, c * ancho / 1000, d * alto / 1000)
        for _, (a, b, c, d) in detecciones
    ]
