#!/usr/bin/env python3
"""Servicio que publica los álbumes de a uno, con aprobación por Telegram.

Corre siempre en segundo plano (systemd/publicar-albumes.service):

1. Renderiza el próximo álbum, o toma uno que ya esté en Renderizando/.
2. Lo verifica y manda UN mensaje con la captura y los botones Subir / Rechazar.
3. No sube nada ni renderiza otro hasta que el usuario aprieta un botón.
4. Con Subir: lo sube como privado, borra la carpeta y sigue con el próximo.
   En paralelo espera el procesado, revisa reclamos, activa la monetización y
   lo publica en el acto o lo programa (siempre a una hora de otro video).
5. Si un reclamante está en la lista negra, pregunta si elimina el video de YouTube.
   Si el video tiene reclamo y ninguno es de la lista negra, pregunta si lo impugna.
6. Una vez por día apela en hebreo la restricción de edad y los anuncios limitados de los
   videos del canal, sin preguntar, y después avisa qué mandó.
7. Aparte de los álbumes, de a una pregunta por vez, ofrece subir un video propio terminado (lyric
   video o letra vieja). Con Subir lo sube, lo programa como un álbum y, ya procesado por YouTube,
   lo pasa 24 h a la papelera; con «No subir» no vuelve a preguntar por él. No frena a los álbumes.
8. Un turno de cada tres, `buscar` ofrece un estreno de metal-tracker que todavía no se bajó: pregunta con
   su portada, sus datos y la búsqueda en YouTube, con ⬇️ Descargar / ⏭️ Saltar. Descargar baja el
   álbum (`descargar_metal_tracker`) y, bajado, sigue como un álbum aprobado: lo renderiza y lo sube sin
   preguntar otra vez. Saltar lo anota (`saltar_metal_tracker`) y sigue con el próximo.

Cada paso lo hace pipeline_agente.py en un proceso aparte. Las preguntas
abiertas y los álbumes rechazados viven en data/agente/servicio.json, así un
reinicio no pierde nada.

Necesita en .env:
    PUBLICAR_TELEGRAM_TOKEN     token del bot (de @BotFather)
    PUBLICAR_TELEGRAM_CHAT_ID   chat del usuario: solo él puede apretar los botones
"""
import json
import logging
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import requests

import pipeline_agente as pa
import registro_publicados
from config import PROJECT_ROOT

ESTADO_JSON = pa.DIR_AGENTE / "servicio.json"
ESPERA_TELEGRAM_S = 20
# Con un paso corriendo: el servicio mira los pasos recién cuando vuelve de esperar mensajes, y con la
# espera larga un paso de 0 s se veía a los 20 s. Un ⏭️ Saltar tardaba ~40 s en traer la oferta (2026-12-05).
ESPERA_TELEGRAM_CON_PASOS_S = 1
# La espera corta vale solo para los pasos de segundos (saltar, eliminar, buscar): mientras alguno se lanzó
# hace menos de esto. Un render, una subida o un `programar` duran de minutos a horas y con 1 s el servicio
# le preguntaba a Telegram 20 veces más y repetía el ciclo entero cada segundo durante horas (revisión del
# 2026-12-05). Pasado ese tiempo, un paso que sigue corriendo ya no es de los cortos: vuelve la espera larga.
ESPERA_CORTA_DURANTE_S = 120
# Tope de la espera creciente con Telegram caído: la espera frena todo el ciclo,
# y las tareas terminadas se atienden recién al volver.
PAUSA_TELEGRAM_MAX_S = 60
REINTENTO_S = 30 * 60
# Cada cuánto se vuelve a probar un análisis de portada que no entró en la GPU (`gpu_ocupada`).
# Sin espera, el servicio lo relanzaría en cada vuelta: con VRAM justa cargaría y descargaría el
# modelo sin parar.
ESPERA_GPU_CENSURA_S = 5 * 60
# Entre dos avisos de «el modelo sigue cargado en la GPU». Si la descarga falla en cada reintento por
# GPU ocupada, avisaría cada 5 minutos; con una marca sin fecha, una falla de días después no avisaría.
AVISO_MODELO_CARGADO_S = 3600
# YouTube cuenta las subidas del canal de las últimas 24 horas. Con el límite, el primer
# reintento es cuando la subida más vieja de esas 24 h las cumple (más un margen); los que
# siguen, cada hora hasta que entre.
VENTANA_LIMITE_S = 24 * 3600
MARGEN_LIMITE_S = 60
REINTENTO_LIMITE_S = 3600
INTENTOS_PROGRAMAR = 3  # fallos seguidos de `programar` antes de preguntar
# Veces que Telegram puede rechazar un aviso de resultado, con Telegram respondiendo, antes de
# descartarlo: un texto que nunca acepta no puede frenar los avisos que vienen detrás.
INTENTOS_AVISO = 5
INTERVALO_APELACIONES_S = 24 * 3600
# Cada cuánto se lanza `vaciar_papelera`, que borra lo que `eliminar` apartó hace más de 24 h.
INTERVALO_PAPELERA_S = 3600
# Sin videos propios para ofrecer (o con un fallo al buscarlos), se vuelve a mirar pasado este tiempo.
INTERVALO_ORIGINALES_S = 3600
# Por qué no se pudo devolver un álbum de la papelera (`restaurar`).
MOTIVOS_RESTAURAR = {
    "ya_no_esta": "ya no está en la papelera (se vacía a las 24 h)",
    "ya_existe": "ya hay una carpeta con ese nombre en su lugar y no la piso; sigue en la papelera",
    "carpeta_fuera_de_raiz": "su lugar de antes ya no es una carpeta mía; sigue en la papelera",
    "no_se_pudo_mover": "no se pudo mover; sigue en la papelera",
}
# Por qué `descargar_metal_tracker` no bajó un estreno, dicho para el usuario.
MOTIVOS_DESCARGA_METAL_TRACKER = {
    "sin_credenciales_metal_tracker": "faltan METAL_TRACKER_USUARIO y METAL_TRACKER_CLAVE en el .env",
    "login_fallido": "metal-tracker no aceptó el usuario o la clave",
    "torrent_invalido": "el .torrent que dio metal-tracker no es válido",
    "qbittorrent_caido": "qBittorrent no responde (¿está corriendo el contenedor?)",
    "qbittorrent_rechazo": "qBittorrent rechazó el torrent",
    "error_qbittorrent": "qBittorrent dio un error al bajarlo",
    "torrent_perdido": "el torrent desapareció de qBittorrent",
    "sin_semillas": "no tiene semillas y no avanzó en 30 min",
    "tiempo_agotado": "se acabó el tiempo y no terminó de bajar",
    "sin_archivos": "la descarga no trajo archivos",
    "no_se_pudo_mover": "se bajó pero no pude moverlo a la carpeta de render",
    "ya_existe": "ya hay una carpeta con ese nombre en la carpeta de render y no la piso",
    "sin_conexion": "no hay conexión a internet",
    "lanzamiento_no_existe": "el lanzamiento ya no existe en metal-tracker",
    "pagina_ilegible": "no pude leer la página del lanzamiento",
    "lanzamiento_incompleto": "a la página del lanzamiento le faltan datos",
    "configuracion_invalida": "la carpeta de metal-tracker no está dentro de QBITTORRENT_RUTA_HOST (config.py)",
    "no_se_pudo_preparar": "no pude crear la carpeta donde baja qBittorrent (¿disco lleno o sin permiso?)",
}
# Por qué `papelera_original` no apartó un video propio, cuando el código solo no se entiende.
MOTIVOS_PAPELERA_ORIGINAL = {
    "archivo_cambiado": "cambió desde que lo subí, ¿lo volviste a renderizar?; en YouTube quedó la versión anterior",
}
# Lo mismo para un video propio (`papelera_original`): es un archivo, no una carpeta.
MOTIVOS_RESTAURAR_ORIGINAL = {
    **MOTIVOS_RESTAURAR,
    "ya_existe": "ya hay un archivo con ese nombre en su lugar y no lo piso; sigue en la papelera",
}
# Cuántos álbumes apartados (ya publicados o de la lista negra) lista un aviso; del resto, cuántos más.
MAX_APARTADOS_EN_AVISO = 10
ORIGEN_PUBLICADO = {"canal": "en el canal", "eliminar": "lo eliminaste", "subir": "lo subiste"}
LIMITE_LEYENDA = 1024
LIMITE_TEXTO = 4096
SIN_CONFIGURACION = 78  # EX_CONFIG: el unit de systemd no reinicia con este código

# Filas de botones. Eliminar va en su propia fila, lejos de Subir, para no apretarlo sin querer.
BOTONES = {
    # 🔞 Censurar aparta el álbum en Censura/ y analiza su portada sin frenar las preguntas.
    "renderizar": [
        [("✅ Renderizar y subir", "renderizar")],
        [("🔞 Censurar", "censurar")],
        [("🗑 Eliminar (ya está publicado)", "eliminar")],
    ],
    # La del modo lista: ➕ guarda el álbum sin renderizarlo y ▶️ renderiza la lista entera.
    # {n} es cuántos álbumes hay en la lista.
    "lista": [
        [("➕ A la lista", "a_la_lista")],
        [("🔞 Censurar", "censurar")],
        [("🗑 Eliminar (ya está publicado)", "eliminar")],
        [("▶️ Renderizar la lista ({n})", "renderizar_lista")],
    ],
    # El resultado del análisis de una portada: la censurada (la original va antes, sin botones).
    "censura": [
        [("✅ Aceptar", "aceptar")],
        [("🔁 Volver a analizar", "volver_a_analizar")],
        [("🗑 Eliminar", "eliminar")],
    ],
    # El análisis o el Aceptar fallaron: el álbum sigue en Censura/.
    "censura_fallida": [[("🔁 Volver a analizar", "volver_a_analizar")], [("🗑 Eliminar", "eliminar")]],
    # Lo mismo, con un análisis anterior que salió bien todavía en disco: se puede aceptar ese.
    "censura_reintentar": [
        [("✅ Aceptar", "aceptar")],
        [("🔁 Volver a analizar", "volver_a_analizar")],
        [("🗑 Eliminar", "eliminar")],
    ],
    # No quedan álbumes para sumar: solo queda renderizar la lista.
    "fin_lista": [[("▶️ Renderizar la lista ({n})", "renderizar_lista")]],
    "subir": [
        [("✅ Subir", "subir"), ("❌ Rechazar", "rechazar")],
        [("🗑 Eliminar (ya está publicado)", "eliminar")],
    ],
    "reclamo": [[("Sí, tiene reclamo", "si"), ("No tiene", "no")]],
    "reintentar": [[("🔁 Reintentar", "reintentar")]],
    "reprogramar": [[("🔁 Reintentar", "reintentar")]],
    # Borrar el video no se deshace: va en su propia fila, debajo de Conservar.
    "lista_negra": [[("Conservar", "conservar")], [("🗑️ Eliminar video", "eliminar_video")]],
    # Impugnar es una declaración legal a nombre del usuario y borrar no se deshace: cada
    # botón en su fila. Conservar solo cierra la pregunta.
    "impugnar": [
        [("⚖️ Impugnar", "impugnar")],
        [("Conservar", "conservar")],
        [("🗑️ Eliminar video", "eliminar_video")],
    ],
    # Una copia retirada nunca se va a poder publicar: no hay nada que conservar ni reintentar.
    "copia_retirada": [[("🗑️ Eliminar video", "eliminar_video")]],
    "impugnacion_rechazada": [[("Conservar", "conservar")], [("🗑️ Eliminar video", "eliminar_video")]],
    # Un video privado sin fecha de publicación y fuera de pendientes.json: nada lo publicaría
    # nunca. Programar lo trata como uno recién subido; borrar no se deshace, en su propia fila.
    "privado_sin_programar": [
        [("▶️ Programar", "programar"), ("Conservar", "conservar")],
        [("🗑️ Eliminar video", "eliminar_video")],
    ],
    # El resumen de /mapear_canal: impugna de a uno los videos de la lista. {n} es cuántos son.
    "impugnar_todos": [[("⚖️ Impugnar todos ({n})", "impugnar_todos")]],
    # Studio pidió "Verifica que eres tú": abre Brave visible en la PC para pasarla ahí.
    "impugnar_ventana": [[("🖥 Impugnar con ventana", "impugnar_ventana")]],
    # El aviso de un álbum eliminado: hasta que se vacía la papelera, lo devuelve a su carpeta.
    "deshacer": [[("↩️ Deshacer", "deshacer")]],
    # Un video propio terminado (lyric video o letra vieja): subirlo o no preguntar más por él.
    "original": [[("⬆️ Subir", "subir_original"), ("🚫 No subir", "descartar_original")]],
    # Un estreno de metal-tracker: todavía no hay carpeta, así que no lleva ningún botón de la cola.
    "metal_tracker": [[("⬇️ Descargar", "descargar"), ("⏭️ Saltar", "saltar")]],
}
AVISO_BOTON = {
    "descargar": "Lo descargo…",
    "saltar": "Lo salto",
    "deshacer": "Lo devuelvo a su carpeta…",
    "subir_original": "Lo subo…",
    "descartar_original": "No te lo vuelvo a preguntar",
    "renderizar": "Lo renderizo y lo subo",
    "a_la_lista": "Va a la lista",
    "renderizar_lista": "Renderizo la lista",
    "censurar": "Analizo la portada; te aviso cuando esté",
    "aceptar": "Pongo la portada censurada",
    "volver_a_analizar": "La vuelvo a analizar",
    "subir": "Subiendo…",
    "rechazar": "No lo subo",
    "eliminar": "Borrando…",
    "si": "Programando…",
    "no": "Programando…",
    "reintentar": "Reintentando…",
    "conservar": "Lo conservo",
    "eliminar_video": "Borrando el video…",
    "programar": "Programando…",
    "impugnar": "Impugnando…",
    "impugnar_todos": "Los impugno de a uno; aviso al final",
    # Puede esperar el candado de Studio (`apelar` lo tiene hasta 90 min): la espera de 10 min
    # por reclamo empieza recién con el formulario abierto.
    "impugnar_ventana": "Abro Brave en la PC apenas Studio esté libre: pasá la verificación ahí",
}
# El menú de comandos del bot.
COMANDOS = [
    {"command": "aleatorio", "description": "Prende o apaga la elección al azar del próximo álbum"},
    {"command": "crear_lista", "description": "Junta los álbumes que apruebes y los renderiza todos juntos"},
    {"command": "mapear_canal", "description": "Junta los videos con reclamo que falta impugnar y revisa los privados sin fecha"},
]
# Mientras haya una de estas preguntas abiertas no se renderiza otro álbum.
# "reprogramar" no frena: el video ya está subido y no depende del render.
# La del estreno de metal-tracker también: con una oferta sin contestar no se pregunta por otra.
PREGUNTAS_QUE_FRENAN = ("renderizar", "subir", "reintentar", "lista", "fin_lista", "metal_tracker")
# Las ofertas de un álbum o de un estreno de metal-tracker: detrás de una de estas ya se busca la
# siguiente (`adelantar_busqueda`). Las demás preguntas que frenan lo hacen por su cuenta.
PREGUNTAS_DE_OFERTA = ("renderizar", "lista", "metal_tracker")
# Lo que `tras_buscar` ya avisó al llegar el resultado: no hace falta guardarlo con la oferta adelantada.
AVISOS_DE_BUSCAR = ("ya_publicados", "lista_negra_bandas", "ya_en_youtube")
# `a_censura` y `aceptar_censura` mueven el álbum entre su carpeta de origen y Censura/: mientras
# corren, `buscar` podría volver a elegirlo. `censurar` no está: el análisis no frena las preguntas.
# `descargar_metal_tracker` ocupa el lugar del álbum mientras baja: al terminar sigue como un álbum
# aprobado. `saltar_metal_tracker` también, para que el próximo `buscar` salga después de anotarlo.
PASOS_DEL_ALBUM = (
    "buscar", "renderizar", "verificar", "subir", "eliminar", "a_censura", "aceptar_censura",
    "descargar_metal_tracker", "saltar_metal_tracker",
)
# Tiempo máximo de cada paso. Los cortables son idempotentes; los demás mueven o
# borran carpetas y cortarlos a medias dejaría un álbum a medio mover: solo se avisa.
LIMITE_PASO_S = 30 * 60  # verificar, eliminar y cualquier paso que no esté abajo
LIMITES_PASO_S = {
    "renderizar": pa.ESPERA_RENDER_MAX_S,
    "subir": 4 * 3600,
    # qBittorrent espera hasta 6 h a que el torrent termine; mueve la carpeta al final: no se corta.
    "descargar_metal_tracker": 7 * 3600,
    "subir_original": 4 * 3600,  # un video de más de un giga: no se corta, solo se avisa
    "programar": 8 * 3600,  # espera el procesado de YouTube y el margen del reclamo
    "apelar": 90 * 60,  # tiene el candado de Studio: colgado, frenaría a `programar`
    "seguir_impugnaciones": 45 * 60,  # también; corta solo a los 30 min y sigue al otro día
    # También: corta a los 30 min de tener el candado, que puede esperar a `apelar` (90 min),
    # más un video que ya estaba leyendo.
    "mapear_canal": 150 * 60,
    # Cada reclamo espera hasta 10 min a que pases la verificación. Manda declaraciones
    # legales: no se corta, solo se avisa.
    "impugnar_con_ventana": 4 * 3600,
    # El análisis de una portada se corta solo a los 25 min; esto es por si ollama se cuelga.
    "censurar": 40 * 60,
}
# `apelar` anota cada video antes de pulsar el envío: cortarlo nunca hace que se repita uno.
# `seguir_impugnaciones` y `mapear_canal` solo leen Studio. `buscar` aparta los publicados con
# un rename, que no queda a medias. `censurar` solo lee la portada y escribe la candidata fuera
# del álbum.
PASOS_CORTABLES = (
    "buscar", "verificar", "programar", "apelar", "seguir_impugnaciones", "mapear_canal", "censurar",
    "siguiente_original",
)
# Lo que se le dice al usuario cuando el análisis de una portada o su Aceptar fallan; el resto
# muestra el detalle que trae el paso.
MOTIVOS_CENSURA = {
    "tiempo_agotado": "el análisis tardó demasiado y lo corté",
    "sin_portada": "el álbum no tiene portada",
    "ya_existe": "ya hay una carpeta con ese nombre donde estaba y no la piso",
    "sin_analisis": "no hay un análisis terminado",
}
# Frenan el lote de «Impugnar todos»: con ellos, los demás videos fallarían igual.
FRENAN_EL_LOTE = ("verificacion_de_identidad", "sin_sesion_en_studio", "canal_no_disponible")
# Lo que acompaña al botón «🖥 Impugnar con ventana».
INSTRUCCIONES_VENTANA = (
    "Tocá «🖥 Impugnar con ventana» cuando estés en la PC: se abre Brave en el escritorio. Pasá "
    "ahí «Verifica que eres tú» y no toques nada más; espero 10 minutos por reclamo e impugno "
    "todo en esa ventana."
)
GRACIA_CORTE_S = 10  # entre SIGTERM y SIGKILL
MOTIVOS_SUBIDA = {
    "limite_canal": "YouTube no deja subir más videos por hoy",
    "sin_credenciales": "no hay credenciales con cuota",
    "sin_conexion": "no hay conexión a internet",
    "sin_metadata": "no se pudo armar la descripción",
    "no_es_candidato": "ya no es un video de los que ofrezco (¿lo moviste, o le falta la descripción?)",
}
MOTIVOS_MONETIZACION = {
    "cuestionario_ya_enviado": (
        "ya envié el cuestionario de anuncios (no se puede deshacer) pero la monetización no quedó activa"
    ),
    "calificacion_no_adecuada": "el cuestionario no dio «Adecuado para anuncios», no lo envié",
    "no_se_encontro_nada_de_lo_anterior": "no encontré «Nada de lo anterior» en el cuestionario, no lo envié",
    "sin_sesion_en_studio": "Studio no tiene la sesión iniciada",
    "canal_no_disponible": "YouTube pidió elegir canal y no pude entrar con «Daniel Banariba»",
    "no_se_guardo": "Studio no guardó el cambio",
    "no_se_pudo_guardar": "Studio no dejó guardar el cambio",
    "estado_desconocido": "la página de monetización no se parece a la esperada",
    "error_navegador": "falló el navegador",
}

MOTIVOS_IMPUGNACION = {
    "verificacion_de_identidad": "YouTube pidió verificar tu identidad y el servicio no puede pasar ese paso",
    "formulario_no_disponible": "el formulario de Studio no se parece al esperado",
    "no_confirmado": "Studio no mostró el reclamo como impugnado y no sé si salió",
    "lista_de_reclamos_no_disponible": "Studio no mostró la lista de reclamos; no se envió nada",
    "sin_sesion_en_studio": "Studio no tiene la sesión iniciada",
    "canal_no_disponible": "YouTube pidió elegir canal y no pude entrar con «Daniel Banariba»",
    "error_navegador": "falló el navegador",
    "reclamantes_no_disponibles": "no pude leer quién reclama, y sin eso no sé si está en la lista negra",
    "interrumpido": "el servicio se reinició a mitad de la impugnación; revisa en Studio qué salió "
    "(/mapear_canal lo vuelve a encontrar si le falta algo)",
}

MOTIVOS_APELACION = {
    "aviso_no_disponible": "no se abrió el aviso del video",
    "dialogo_desconocido": "el aviso de Studio no se parece al esperado",
    "formulario_no_disponible": "el formulario de Studio no se parece al esperado",
    "lista_no_disponible": "la lista de contenido de Studio no terminó de cargar",
    "dialogo_abierto": "Studio dejó un diálogo abierto y no seguí",
    "demasiados_fallos": "fallaron varios videos seguidos y lo dejé para mañana",
    "tiempo_agotado": "tardó demasiado y lo corté",
    "sin_sesion_en_studio": "Studio no tiene la sesión iniciada",
    "canal_no_disponible": "YouTube pidió elegir canal y no pude entrar con «Daniel Banariba»",
    "error_navegador": "falló el navegador",
}
TIPOS_APELACION = {"edad": "restricción de edad", "anuncios": "anuncios limitados"}

log = logging.getLogger("servicio_publicar")


def causa_legible(motivo):
    """El motivo de un paso de Studio o de la API, dicho para el usuario."""
    return (
        MOTIVOS_IMPUGNACION.get(motivo) or MOTIVOS_APELACION.get(motivo)
        or MOTIVOS_SUBIDA.get(motivo) or motivo
    )


def lineas_de_impugnacion(hechos):
    """Una línea por video del informe de un lote o de una ventana: lo impugnado y los fallos."""
    lineas = []
    for hecho in hechos:
        titulo = hecho.get("titulo") or hecho["video_id"]
        enlace = f"https://studio.youtube.com/video/{hecho['video_id']}/claims"
        if hecho.get("motivo") == "sin_reclamos_impugnables":
            lineas.append(f"• \"{titulo}\": no tenía reclamos que se pudieran impugnar")
            continue
        if hecho.get("motivo") == "interrumpido":
            lineas.append(f"• \"{titulo}\": {causa_legible('interrumpido')}\n  {enlace}")
            continue
        if hecho.get("reclamos"):
            linea = f"• \"{titulo}\": {hecho.get('impugnados', 0)} de {hecho['reclamos']} reclamos"
        else:
            linea = f"• \"{titulo}\": no pude impugnar"
        for fallo in hecho.get("fallos") or []:
            detalle = f" ({fallo['detalle']})" if fallo.get("detalle") else ""
            linea += f"\n  {causa_legible(fallo.get('motivo'))}{detalle}"
        if hecho.get("fallos"):
            linea += f"\n  {enlace}"
        lineas.append(linea)
    return lineas


def pidio_verificacion(hecho):
    return any(fallo.get("motivo") == "verificacion_de_identidad" for fallo in hecho.get("fallos") or [])


def partir_en_mensajes(lineas, limite=LIMITE_TEXTO):
    """Las líneas en textos de hasta `limite` caracteres, sin cortar ninguna: Telegram corta
    el resto de un mensaje más largo."""
    partes, actual = [], ""
    for linea in lineas:
        if actual and len(actual) + 1 + len(linea) > limite:
            partes.append(actual)
            actual = linea
        else:
            actual = f"{actual}\n{linea}" if actual else linea
    return [*partes, actual]


def limite_del_paso(paso):
    return LIMITES_PASO_S.get(paso, LIMITE_PASO_S)


def duracion_legible(segundos):
    horas, minutos = divmod(int(segundos) // 60, 60)
    if not horas:
        return f"{minutos} min"
    return f"{horas} h {minutos} min" if minutos else f"{horas} h"


def acciones(tipo):
    return [accion for fila in BOTONES[tipo] for _, accion in fila]


class ErrorTelegram(Exception):
    pass


ERRORES_TELEGRAM = (ErrorTelegram, ValueError)


class Telegram:
    def __init__(self, token, chat_id):
        self.token = token
        self.chat_id = str(chat_id)

    def llamar(self, metodo, limite_s=30, archivos=None, **datos):
        datos = {
            clave: json.dumps(valor) if isinstance(valor, (dict, list)) else valor
            for clave, valor in datos.items()
        }
        try:
            respuesta = requests.post(
                f"https://api.telegram.org/bot{self.token}/{metodo}",
                data=datos,
                files=archivos,
                timeout=limite_s,
            )
        except requests.RequestException as exc:
            # El mensaje de requests trae la URL, y la URL trae el token.
            raise ErrorTelegram(str(exc).replace(self.token, "<token>")) from None
        cuerpo = respuesta.json()
        if not cuerpo.get("ok"):
            raise ErrorTelegram(f"{metodo}: {cuerpo.get('description')}")
        return cuerpo["result"]

    def actualizaciones(self, offset, espera):
        return self.llamar(
            "getUpdates",
            limite_s=espera + 15,
            offset=offset,
            timeout=espera,
            allowed_updates=["callback_query", "message"],
        )

    def registrar_comandos(self):
        self.llamar("setMyCommands", commands=COMANDOS)

    def mandar(self, texto, botones=None, foto=None):
        datos = {"chat_id": self.chat_id}
        if botones:
            datos["reply_markup"] = {
                "inline_keyboard": [
                    [{"text": t, "callback_data": d} for t, d in fila] for fila in botones
                ]
            }
        if foto and Path(foto).is_file():
            try:
                with open(foto, "rb") as archivo:
                    return self.llamar(
                        "sendPhoto",
                        limite_s=120,
                        archivos={"photo": archivo},
                        caption=texto[:LIMITE_LEYENDA],
                        **datos,
                    )["message_id"]
            except ErrorTelegram as exc:
                # Una foto que Telegram rechaza no puede frenar la pregunta: va sin foto.
                log.warning("No se pudo mandar la foto, va solo el texto: %s", exc)
        return self.llamar("sendMessage", text=texto[:LIMITE_TEXTO], **datos)["message_id"]

    def quitar_botones(self, message_id):
        self.llamar(
            "editMessageReplyMarkup",
            chat_id=self.chat_id,
            message_id=message_id,
            reply_markup={"inline_keyboard": []},
        )

    def responder_boton(self, consulta_id, texto):
        self.llamar("answerCallbackQuery", callback_query_id=consulta_id, text=texto)


def ultimo_json(ruta):
    with open(ruta, "r", encoding="utf-8", errors="replace") as archivo:
        lineas = archivo.read().splitlines()
    for linea in reversed(lineas):
        if linea.startswith("{"):
            try:
                return json.loads(linea)
            except json.JSONDecodeError:
                continue
    return None


def argumentos_del_paso(argumentos):
    """Pega a `--video-id` un id que empieza con «-» (YouTube los da): suelto, argparse lo toma
    por otra opción y el paso termina con «expected one argument». Los demás quedan igual."""
    salida = []
    for argumento in argumentos:
        if salida and salida[-1] == "--video-id" and argumento.startswith("-"):
            salida[-1] = f"--video-id={argumento}"
        else:
            salida.append(argumento)
    return salida


class Proceso:
    """Un paso de pipeline_agente.py corriendo aparte; su JSON final es el resultado."""

    def __init__(self, argumentos, comando=None):
        pa.DIR_LOGS.mkdir(parents=True, exist_ok=True)
        marca = f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.salida = pa.DIR_LOGS / f"servicio_{argumentos[0]}_{marca}.out"
        with open(self.salida, "w", encoding="utf-8") as archivo:
            self.popen = subprocess.Popen(
                comando or [sys.executable, "pipeline_agente.py", *argumentos_del_paso(argumentos)],
                cwd=PROJECT_ROOT,
                stdout=archivo,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # grupo propio: cortarlo alcanza a Playwright y Chromium
            )

    def cortar(self):
        """Mata el paso y todo lo que lanzó: SIGTERM al grupo y, si sigue vivo, SIGKILL."""
        grupo = self.popen.pid
        try:
            os.killpg(grupo, signal.SIGTERM)
            self.popen.wait(timeout=GRACIA_CORTE_S)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        try:
            os.killpg(grupo, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.popen.wait()

    def resultado(self):
        if self.popen.poll() is None:
            return None
        return ultimo_json(self.salida) or {
            "ok": False,
            "motivo": "sin_respuesta",
            "codigo": self.popen.returncode,
            "log": str(self.salida),
        }


def valor(argumentos, opcion):
    return argumentos[list(argumentos).index(opcion) + 1]


def id_metal_tracker_de(argumentos):
    """El N de `--id=N` de los pasos de metal-tracker, o None si no está."""
    for argumento in argumentos:
        if argumento.startswith("--id="):
            return argumento.split("=", 1)[1]
    return None


def busqueda_en_youtube(resultado):
    """La captura de la búsqueda va en un mensaje antes de la pregunta; sin captura, el enlace."""
    busqueda = resultado.get("busqueda")
    if resultado.get("captura_busqueda"):
        return [{"texto": f"🔎 Búsqueda en YouTube: {busqueda}", "foto": resultado["captura_busqueda"]}], ""
    if busqueda:
        return [], f"\n\n🔎 https://www.youtube.com/results?search_query={quote(busqueda)}"
    return [], ""


def cantidad_de_albumes(n):
    return f"{n} álbum" if n == 1 else f"{n} álbumes"


def descargas_validas(descargas):
    """True para unas descargas de metal-tracker que se pueden mostrar: un entero mayor que cero."""
    return isinstance(descargas, int) and not isinstance(descargas, bool) and descargas > 0


def linea_popular(descargas):
    """La línea que lleva la pregunta de un álbum del turno popular: "🔥 Popular en metal-tracker: 1.234 descargas"."""
    cantidad = f"{descargas:,}".replace(",", ".")
    return f"🔥 Popular en metal-tracker: {cantidad} " + ("descarga" if descargas == 1 else "descargas")


def lista_con_tope(lineas):
    """Las primeras MAX_APARTADOS_EN_AVISO líneas, y cuántas quedaron fuera."""
    lineas = list(lineas)
    visibles = lineas[:MAX_APARTADOS_EN_AVISO]
    if len(lineas) > MAX_APARTADOS_EN_AVISO:
        visibles.append(f"y {len(lineas) - MAX_APARTADOS_EN_AVISO} más.")
    return "\n".join(visibles)


def subidas_recientes(ahora):
    """Momentos de las subidas de las últimas 24 horas, en orden: las del registro de publicados
    (álbumes) y las de los videos propios, que YouTube cuenta igual en el límite del canal."""
    fechas = [
        fila["fecha"] for fila in registro_publicados.leer(pa.REGISTRO_PUBLICADOS).filas
        if fila["origen"] == "subir"
    ]
    try:
        fechas += [subido.get("subido_en") for subido in pa.leer_originales_subidos().values()]
    except pa.RegistroOriginalesIlegible as exc:
        # El límite de los álbumes no puede caer por el registro de los videos propios.
        log.warning("No pude leer las subidas de videos propios para el límite: %s", exc)
    momentos = []
    for fecha in fechas:
        try:
            momento = datetime.fromisoformat(fecha).timestamp()
        except (TypeError, ValueError):
            continue
        if ahora - VENTANA_LIMITE_S < momento <= ahora:
            momentos.append(momento)
    return sorted(momentos)


def tamano_legible(bytes_):
    if not bytes_:
        return "tamaño desconocido"
    return f"{bytes_ / 1e9:.1f} GB" if bytes_ >= 1e9 else f"{bytes_ / 1e6:.0f} MB"


def carpetas_de_origen():
    """Las carpetas de donde toma álbumes el servicio: «a/, b/ ni c/»."""
    nombres = [f"{origen.name}/" for origen in pa.DIRS_ORIGEN_RENDER]
    if len(nombres) == 1:
        return nombres[0]
    return f"{', '.join(nombres[:-1])} ni {nombres[-1]}"


class Servicio:
    def __init__(self, telegram, lanzar, estado_json=ESTADO_JSON, reloj=time.monotonic, ahora=time.time):
        self.telegram = telegram
        self.lanzar = lanzar
        self.ruta_estado = Path(estado_json)
        self.reloj = reloj
        self.ahora = ahora  # hora del reloj de pared: la de la última apelación sobrevive reinicios
        # La papelera se vacía por primera vez una hora después de arrancar.
        self.papelera_revisada = ahora()
        # rechazados y subidos: álbumes que siguen en Renderizando/ pero no se vuelven a ofrecer.
        # aceptados: álbumes que el usuario mandó renderizar; se suben sin volver a preguntar.
        # aleatorio: el /aleatorio de Telegram; el próximo álbum se elige al azar.
        # modo_lista y lista: el /crear_lista; lo aprobado con ➕ espera ahí hasta que se toca ▶️.
        # despues_de_lista: el álbum que estaba en pantalla al tocar ▶️; se pregunta al terminar.
        # Si era un álbum del turno popular de `buscar`, lleva también sus `descargas`.
        # lote_impugnar: el «Impugnar todos» en curso: los videos que faltan (el primero se está
        # impugnando) y lo que salió con los anteriores.
        # avisos_pendientes: avisos de resultados ya anotados en apelaciones.json o
        # impugnaciones.json que Telegram todavía no recibió: [{"texto", "intentos"}].
        # ventanas_en_curso: los videos (video_id, titulo) de las ventanas de «Impugnar con
        # ventana» lanzadas y sin terminar: si el servicio se reinicia, la ventana muere con él.
        # censura: los álbumes del botón «🔞 Censurar», por nombre: {"paso", "carpeta", "intento"}.
        # paso es lo que les toca: a_censura (apartarlo), censurar (analizar, cuando la GPU esté
        # libre), pregunta (esperan la respuesta), aceptar_censura o eliminar.
        # limite_canal: la subida que chocó con el límite diario de YouTube y espera para
        # reintentarse sola: {"carpeta", "hasta"}, con hasta en hora de pared. La de un video propio
        # lleva además "original": True y "carpeta" es su archivo.
        # originales_descartados: los videos propios (archivos) a los que se contestó «No subir».
        # original: el video propio que se está subiendo: {"archivo", "titulo", "paso", "video_id"};
        # paso es subir, programar (espera el procesado de YouTube) o papelera. Hay uno solo a la vez.
        # descargando_metal_tracker: el estreno de metal-tracker que se está bajando: {"id", "album"}.
        # El paso muere con el servicio; al reiniciar solo se avisa (ver `iniciar`).
        # oferta_adelantada: el resultado de un `buscar` lanzado con una oferta en pantalla (el mismo
        # diccionario que devuelve el paso, sin lo que ya se avisó). `buscar` ya gastó el turno de la
        # cola y anotó el estreno como ofrecido: no se tira, se pregunta apenas se contesta la oferta
        # anterior y nada frene la cola (ver `avanzar_album`). Sobrevive a un reinicio.
        self.estado = {
            "offset": 0, "preguntas": {}, "rechazados": [], "subidos": [], "aceptados": [],
            "aleatorio": False, "modo_lista": False, "lista": [], "despues_de_lista": None,
            "lote_impugnar": None, "avisos_pendientes": [], "ventanas_en_curso": [], "censura": {},
            "limite_canal": None, "originales_descartados": [], "original": None,
            "descargando_metal_tracker": None, "oferta_adelantada": None,
        }
        self.tareas = []
        self.inicios = {}  # proceso -> momento en que se lanzó
        self.largos_avisados = set()  # procesos que pasaron su límite y ya se avisó
        self.reintentos = []
        self.fallos_programar = {}  # video_id -> fallos seguidos de `programar` que se reintentan
        # video_id -> título de la copia retirada que se está borrando: `eliminar_video --retirado`
        # no consulta el video y devuelve el id como título. Si se pierde en un reinicio, el aviso
        # nombra el id.
        self.titulos_por_borrar = {}
        self.album_pausado_hasta = 0.0
        # Hora de pared hasta la que no se busca otro video propio para ofrecer.
        self.original_pausado_hasta = 0.0
        # Hora de pared hasta la que no se lanza otro análisis de portada: el último no entró en la GPU.
        self.censura_en_espera_hasta = 0.0
        # Hora de pared del último aviso de que el modelo quedó cargado en la GPU.
        self.modelo_cargado_avisado = None
        # Álbum cuyo render se lanzó durante una subida: al terminar no se verifica enseguida.
        self.render_adelantado = None
        # El proceso del `buscar` que se lanzó con una oferta en pantalla, o None: solo su resultado se trata
        # como adelantado (se guarda, no se pregunta). Es del proceso y sale con él al dejar `self.tareas`
        # (`revisar_tareas`), no del manejador: un lanzamiento fallido o un error antes de `tras_buscar` no
        # lo dejan puesto para el `buscar` normal que viene después.
        self.buscando_adelantado = None
        # (resultado, sin_mover) de una búsqueda adelantada fallida que llegó con la oferta ya contestada: solo
        # vale hasta el próximo `avanzar_album`, que la atiende como un `buscar` normal si la cola está libre.
        self.fallo_adelantado = None
        # Las preguntas de oferta (sus ids) detrás de las que ya se lanzó la búsqueda: no se repite en cada
        # vuelta si no trajo nada. Se pierde al reiniciar, y entonces se prueba una vez más.
        self.adelanto_para = None
        self.avisos = set()
        # Álbumes publicados que no se pudieron mover: se avisan una vez (avisos se vacía en cada render).
        self.no_apartados = set()
        self.pausa_error_s = 5
        self.fallos_telegram = 0  # fallos seguidos de getUpdates; 0 es que Telegram responde
        self.telegram_caido_desde = None

    # -- estado -------------------------------------------------------------

    def iniciar(self):
        if self.ruta_estado.exists():
            with open(self.ruta_estado, "r", encoding="utf-8") as archivo:
                self.estado.update(json.load(archivo))
        self.contar_ya_en_youtube_sin_avisar()
        con_pregunta = {p.get("video_id") for p in self.estado["preguntas"].values()}
        for pendiente in pa.leer_pendientes():
            if pendiente["video_id"] not in con_pregunta:
                self.lanzar_paso("programar", "--video-id", pendiente["video_id"], "--esperar")
        # El `impugnar` del lote murió con el reinicio. Pudo haber enviado un reclamo que Studio
        # todavía no muestra impugnado: relanzarlo podría impugnarlo dos veces. Queda como
        # interrumpido y el lote sigue con el próximo.
        if self.estado["lote_impugnar"] and self.estado["lote_impugnar"]["videos"]:
            self.anotar_en_el_lote({"ok": False, "motivo": "interrumpido"})
        self.avisar_ventanas_interrumpidas()
        self.avisar_descarga_interrumpida()
        self.enviar_preguntas()
        self.enviar_avisos_pendientes()

    def avisar_ventanas_interrumpidas(self):
        """La ventana de «Impugnar con ventana» murió con el reinicio. Pudo haber enviado un
        reclamo que Studio todavía no muestra impugnado: no se relanza, solo se avisa con los
        enlaces para mirarlo."""
        videos = self.estado["ventanas_en_curso"]
        if not videos:
            return
        lineas = [f"🖥 El servicio se reinició con la ventana de «Impugnar con ventana» abierta. Videos: {len(videos)}"]
        lineas += lineas_de_impugnacion([{**video, "motivo": "interrumpido"} for video in videos])
        self.estado["ventanas_en_curso"] = []
        for parte in partir_en_mensajes(lineas):
            self.avisar_con_reintento(parte)

    def avisar_descarga_interrumpida(self):
        """El `descargar_metal_tracker` murió con el reinicio. No se relanza: qBittorrent pudo haber
        terminado la descarga o seguir con ella, y repetirla la duplicaría. El estreno ya figura como
        ofrecido, así que no vuelve a salir; el aviso dice cuál era para mirarlo a mano."""
        bajando = self.estado["descargando_metal_tracker"]
        if not bajando:
            return
        self.estado["descargando_metal_tracker"] = None
        self.guardar()
        self.avisar(
            f"🔌 El servicio se reinició mientras bajaba {bajando['album']} de metal-tracker. No sé si "
            "terminó: mirá qBittorrent. No lo vuelvo a ofrecer."
        )

    def guardar(self):
        self.ruta_estado.parent.mkdir(parents=True, exist_ok=True)
        temporal = self.ruta_estado.with_name(f"{self.ruta_estado.name}.tmp")
        with open(temporal, "w", encoding="utf-8") as archivo:
            json.dump(self.estado, archivo, ensure_ascii=False, indent=2)
        temporal.replace(self.ruta_estado)

    # -- ciclo --------------------------------------------------------------

    def paso(self):
        self.revisar_tareas()
        self.revisar_reintentos()
        self.revisar_apelaciones()
        self.revisar_papelera()
        self.revisar_censura()
        self.enviar_preguntas()
        self.enviar_avisos_pendientes()
        self.avanzar_album()
        self.avanzar_original()
        self.atender_telegram()

    def lanzar_paso(self, *argumentos):
        log.info("Lanzo: %s", " ".join(argumentos))
        proceso = self.lanzar(argumentos)
        self.inicios[proceso] = self.reloj()
        self.tareas.append((argumentos, proceso))
        return proceso

    def revisar_tareas(self):
        for tarea in list(self.tareas):
            argumentos, proceso = tarea
            resultado = proceso.resultado()
            if resultado is None:
                resultado = self.vigilar_tiempo(argumentos, proceso)
            if resultado is None:
                continue
            self.tareas.remove(tarea)
            self.inicios.pop(proceso, None)
            self.largos_avisados.discard(proceso)
            # La marca de la búsqueda adelantada sale de aquí con su proceso, antes del manejador: si este falla
            # o no llega a limpiarla, el `buscar` normal que sigue no hereda la marca.
            adelantada = proceso is self.buscando_adelantado
            if adelantada:
                self.buscando_adelantado = None
            log.info("Terminó %s: %s", argumentos[0], json.dumps(resultado, ensure_ascii=False)[:500])
            manejador = getattr(self, f"tras_{argumentos[0]}")
            if adelantada:
                manejador(resultado, argumentos, adelantada=True)
            else:
                manejador(resultado, argumentos)

    def vigilar_tiempo(self, argumentos, proceso):
        """Un paso que pasó su límite se corta si es seguro; si no, se avisa una vez y se espera."""
        paso = argumentos[0]
        limite = limite_del_paso(paso)
        corrido = self.reloj() - self.inicios[proceso]
        if corrido <= limite:
            return None
        if paso in PASOS_CORTABLES:
            log.warning("%s pasó los %s: lo corto", " ".join(argumentos), duracion_legible(limite))
            proceso.cortar()
            return {"ok": False, "motivo": "tiempo_agotado", "log": str(proceso.salida)}
        if proceso not in self.largos_avisados:
            self.largos_avisados.add(proceso)
            self.avisar(
                f"⏳ {' '.join(argumentos)} lleva {duracion_legible(corrido)} corriendo "
                f"(el máximo es {duracion_legible(limite)}). No lo corto porque mueve o borra "
                f"carpetas; sigo esperando.\nLog: {proceso.salida}"
            )
        return None

    def revisar_reintentos(self):
        ahora = self.reloj()
        for reintento in [r for r in self.reintentos if r[0] <= ahora]:
            self.reintentos.remove(reintento)
            self.lanzar_paso(*reintento[1])

    def revisar_apelaciones(self):
        """Lanza `apelar` una vez por día; la hora de la última corrida queda en el estado."""
        if any(argumentos[0] == "apelar" for argumentos, _ in self.tareas):
            return
        if self.ahora() - self.estado.get("ultima_apelacion", 0) < INTERVALO_APELACIONES_S:
            return
        self.estado["ultima_apelacion"] = self.ahora()
        self.guardar()
        self.lanzar_paso("apelar")

    def revisar_papelera(self):
        """Lanza `vaciar_papelera` una vez por hora."""
        if any(argumentos[0] == "vaciar_papelera" for argumentos, _ in self.tareas):
            return
        if self.ahora() - self.papelera_revisada < INTERVALO_PAPELERA_S:
            return
        self.papelera_revisada = self.ahora()
        self.lanzar_paso("vaciar_papelera")

    def analisis_activo(self):
        """El modelo que analiza portadas ocupa la GPU (unos 17 GB): ningún render arranca encima."""
        return any(argumentos[0] == "censurar" for argumentos, _ in self.tareas) or pa.analisis_en_curso()

    def gpu_ocupada(self):
        """Un análisis de portada o la narración de los videos por país (VoxCPM2, unos 8 GB) tienen
        la GPU: ningún render arranca encima."""
        return self.analisis_activo() or pa.narracion_en_curso()

    def revisar_censura(self):
        """Retoma los pasos de los álbumes de «🔞 Censurar» (también después de un reinicio) y
        lanza el análisis siguiente cuando la GPU está libre: de a uno y nunca durante un render.
        Espera solo al render en curso, no a toda la lista: el render siguiente espera al análisis."""
        corriendo = {(a[0], valor(a, "--carpeta")) for a, _ in self.tareas if "--carpeta" in a}
        for nombre, entrada in list(self.estado["censura"].items()):
            paso, carpeta = entrada["paso"], entrada["carpeta"]
            if paso not in ("a_censura", "aceptar_censura", "eliminar") or (paso, carpeta) in corriendo:
                continue
            if paso == "eliminar" and not Path(carpeta).is_dir():
                # El servicio se reinició cuando la carpeta ya estaba en la papelera: el aviso con
                # ↩️ Deshacer sale igual.
                papelera = pa.entrada_de_papelera(carpeta)
                if papelera:
                    self.tras_eliminar({"ok": True, "album": nombre, "papelera": papelera}, ["eliminar", "--carpeta", carpeta])
                    continue
                log.info("%s ya no está en Censura/ ni en la papelera: lo doy por borrado", nombre)
                del self.estado["censura"][nombre]
                self.guardar()
                continue
            self.lanzar_paso(paso, "--carpeta", carpeta)
        pendiente = next((e for e in self.estado["censura"].values() if e["paso"] == "censurar"), None)
        if pendiente is None or any(a[0] in ("censurar", "renderizar") for a, _ in self.tareas):
            return
        # Otro análisis (de otra sesión, o uno que sobrevivió a un reinicio) usa el mismo modelo:
        # el primero en terminar lo descargaría de la GPU con el otro a mitad. Con la narración de
        # los videos por país cargada, el modelo no entra.
        if pa.render_en_curso() or pa.analisis_en_curso() or pa.narracion_en_curso():
            return
        if self.ahora() < self.censura_en_espera_hasta:
            return
        self.lanzar_paso("censurar", "--carpeta", pendiente["carpeta"], "--intento", str(pendiente["intento"]))

    def tras_vaciar_papelera(self, resultado, argumentos):
        """Lo que se vació ya no se puede deshacer: su aviso pierde el botón."""
        vaciadas = set(resultado.get("vaciadas") or [])
        for qid, pregunta in list(self.estado["preguntas"].items()):
            if pregunta["tipo"] != "deshacer" or pregunta.get("papelera") not in vaciadas:
                continue
            del self.estado["preguntas"][qid]
            self.guardar()
            if pregunta["message_id"] is not None:
                try:
                    self.telegram.quitar_botones(pregunta["message_id"])
                except ERRORES_TELEGRAM as exc:
                    log.warning("No se pudieron quitar los botones: %s", exc)
        fallos = resultado.get("fallos") or []
        if resultado.get("ok") and not fallos:
            return
        detalle = [f"• {f['papelera']}: {f['error']}" for f in fallos] or [f"({resultado.get('motivo')})"]
        self.avisar_una_vez("vaciar_papelera", "\n".join(["⚠️ No pude vaciar la papelera:", *detalle]))

    def avanzar_album(self):
        # El fallo de la búsqueda adelantada solo vale para el ciclo en que llegó: si algo frena la cola, se
        # tira y el `buscar` normal que sigue lo repite.
        fallo, self.fallo_adelantado = self.fallo_adelantado, None
        en_curso = [argumentos[0] for argumentos, _ in self.tareas if argumentos[0] in PASOS_DEL_ALBUM]
        # Mientras sube un álbum la GPU no hace nada: se adelanta el render del siguiente aceptado.
        adelantar = en_curso == ["subir"]
        if en_curso and not adelantar:
            return
        if self.estado["limite_canal"]:
            # Cualquier otra subida chocaría igual con el límite: nada avanza hasta que entre esta.
            if not en_curso and self.ahora() >= self.estado["limite_canal"]["hasta"]:
                self.reintentar_tras_el_limite()
            return
        abiertas = [p for p in self.estado["preguntas"].values() if p["tipo"] in PREGUNTAS_QUE_FRENAN]
        # Un chequeo que falló en un álbum aceptado pregunta sin frenar al resto de la lista.
        sigue_la_lista = self.estado["aceptados"]
        if any(p["tipo"] != "subir" or not p.get("aceptado") or not sigue_la_lista for p in abiertas):
            # Con una oferta sin contestar, la búsqueda de la siguiente ya corre.
            self.adelantar_busqueda()
            return
        if self.reloj() < self.album_pausado_hasta:
            return
        # Un render que lanzó otro (a mano o una sesión vieja) puede estar
        # moviendo el mp4 a Renderizando/: se espera a que termine.
        if pa.render_en_curso():
            return
        if adelantar:
            self.adelantar_render()
            return
        descartados = set(self.estado["rechazados"]) | set(self.estado["subidos"])
        descartados |= {Path(p["carpeta"]).name for p in abiertas if p.get("carpeta")}
        listos = [c for c in pa.albumes_por_aprobar() if Path(c).name not in descartados]
        if listos:
            self.lanzar_paso("verificar", "--carpeta", listos[0])
            return
        # Un álbum aceptado que sigue en su carpeta de origen se renderiza sin volver a preguntar
        # (por ejemplo, después de un reinicio a mitad del render).
        for nombre in list(self.estado["aceptados"]):
            if any((origen / nombre).is_dir() for origen in pa.DIRS_ORIGEN_RENDER):
                # Con la GPU ocupada (análisis o narración), el render espera a que termine.
                if not self.gpu_ocupada():
                    self.lanzar_paso("renderizar", "--carpeta", nombre)
                return
            # Ya no está: el render lo movió a Error404 o alguien lo sacó de la carpeta.
            self.estado["aceptados"].remove(nombre)
            self.guardar()
        # La lista terminó: lo nuevo espera a que se conteste la pregunta que quedó abierta.
        if abiertas:
            return
        # Primero la que estaba en pantalla al tocar ▶️, después la que ya se buscó por adelantado.
        if self.preguntar_despues_de_lista() or self.mostrar_oferta_adelantada():
            # Ya hay una oferta en pantalla: la siguiente se busca en este mismo ciclo, no en el próximo
            # (sin pasos corriendo, el ciclo espera hasta 20 s a Telegram).
            self.adelantar_busqueda()
            return
        if fallo:
            # La adelantada falló con la oferta ya contestada y nada más frenando la cola: era el `buscar` que
            # se iba a lanzar ahora, y se atiende como él (aviso, pausa o fin_lista) en vez de repetirlo.
            log.info("La búsqueda adelantada falló (%s) con la oferta ya contestada: la atiendo", fallo[0].get("motivo"))
            self.resolver_buscar(*fallo)
            return
        if pa.siguiente_album() is not None:
            self.avisos.discard("sin_albumes")
            self.lanzar_paso("buscar", *self.argumentos_de_buscar())
        else:
            self.avisar_una_vez(
                "sin_albumes",
                f"📭 No quedan álbumes en {carpetas_de_origen()}. Sigo solo cuando aparezca uno.",
            )

    def argumentos_de_buscar(self, en_pantalla=()):
        """Los argumentos de `buscar`: el aleatorio, y los álbumes que se saltan (la lista y los que están en pantalla)."""
        argumentos = ["--aleatorio"] if self.estado["aleatorio"] else []
        # Con "=": un nombre que empieza con "-" no se lee como otra opción.
        saltar = dict.fromkeys([*self.estado["lista"], *en_pantalla])
        return argumentos + [f"--excluir={nombre}" for nombre in saltar]

    def adelantar_busqueda(self):
        """Con una oferta sin contestar, lanza ya el `buscar` de la siguiente para no hacer esperar al responder.

        Excluye el álbum en pantalla además de la lista (si no, devolvería ese mismo). Solo detrás de una
        oferta (las demás preguntas que frenan no tienen una siguiente que adelantar), con la cola libre
        y con las mismas guardas que el `buscar` normal, más las de la GPU: ningún render, análisis de
        portada ni narración en marcha. Una sola vez por oferta y una sola oferta guardada a la vez.
        """
        preguntas = self.estado["preguntas"]
        ofertas = {qid for qid, p in preguntas.items() if p["tipo"] in PREGUNTAS_DE_OFERTA}
        frenan = [p for p in preguntas.values() if p["tipo"] in PREGUNTAS_QUE_FRENAN]
        if not ofertas or len(ofertas) != len(frenan):
            return
        if any(argumentos[0] in PASOS_DEL_ALBUM for argumentos, _ in self.tareas):
            return
        if self.estado["oferta_adelantada"]:
            return
        if frozenset(ofertas) == self.adelanto_para or self.reloj() < self.album_pausado_hasta:
            return
        if pa.render_en_curso() or self.gpu_ocupada() or pa.siguiente_album() is None:
            return
        self.adelanto_para = frozenset(ofertas)
        en_pantalla = [Path(preguntas[qid]["carpeta"]).name for qid in ofertas if preguntas[qid].get("carpeta")]
        # La marca se pone con el proceso ya lanzado: si el lanzamiento falla, no queda nada marcado.
        self.buscando_adelantado = self.lanzar_paso("buscar", *self.argumentos_de_buscar(en_pantalla))

    def mostrar_oferta_adelantada(self):
        """Pregunta por la oferta que `buscar` trajo por adelantado; True si hizo una pregunta.

        Se muestra con las mismas funciones que `tras_buscar` y según el modo de ahora (lista o no), aunque
        /aleatorio o /crear_lista hayan cambiado mientras tanto: `buscar` ya gastó su turno. Si dejó de
        valer, se tira y sigue la búsqueda normal.
        """
        resultado = self.estado["oferta_adelantada"]
        if not resultado:
            return False
        # Sin guardar todavía: `preguntar` guarda la pregunta y el hueco vacío en la misma escritura, y
        # un corte entre las dos no deja la oferta perdida ni repetida.
        self.estado["oferta_adelantada"] = None
        try:
            vigente = self.oferta_adelantada_vigente(resultado)
        except (KeyError, TypeError):
            # Un estado a medio escribir o de otra versión: tirarlo y buscar de nuevo, no reiniciar en bucle.
            vigente = False
        if not vigente:
            self.guardar()
            log.info("La oferta adelantada %s ya no vale: la descarto y busco otra", resultado.get("album"))
            return False
        self.preguntar_por_oferta(resultado)
        return True

    def oferta_adelantada_vigente(self, resultado):
        """Un álbum de la cola debe seguir en su carpeta y no haberse aprobado mientras tanto; un estreno, no
        haberse bajado."""
        if resultado.get("fuente") != "metal_tracker":
            # Un estreno bajado mientras `buscar` recorría la cola puede haber entrado en la lista.
            nombre = Path(resultado["carpeta"]).name
            aprobado = nombre in self.estado["lista"] or nombre in self.estado["aceptados"]
            return Path(resultado["carpeta"]).is_dir() and not aprobado
        bajando = self.estado["descargando_metal_tracker"] or {}
        if str(bajando.get("id")) == str(resultado["id_metal_tracker"]):
            return False
        album = resultado["album"]
        return album not in self.estado["aceptados"] and not any(
            (origen / album).is_dir() for origen in pa.DIRS_ORIGEN_RENDER
        )

    def hay_oferta_abierta(self):
        """Hay una pregunta de oferta (álbum o estreno) sin contestar."""
        return any(p["tipo"] in PREGUNTAS_DE_OFERTA for p in self.estado["preguntas"].values())

    def guardar_oferta_adelantada(self, resultado):
        """El resultado de un `buscar` adelantado, con la oferta anterior aún en pantalla o su respuesta en curso.

        Un resultado fallido no se guarda ni avisa (ni pausa la cola, ni pregunta fin_lista) mientras la oferta
        siga abierta: el `buscar` normal que sigue a la respuesta lo repite y, si falla de nuevo, avisa como
        siempre. Con la oferta ya contestada el fallo no llega aquí: lo atiende `avanzar_album`.
        """
        if not resultado.get("ok"):
            log.info("La búsqueda adelantada no trajo nada (%s); la repito al contestar", resultado.get("motivo"))
            return
        self.estado["oferta_adelantada"] = {k: v for k, v in resultado.items() if k not in AVISOS_DE_BUSCAR}
        self.guardar()

    def reintentar_tras_el_limite(self):
        if self.estado["limite_canal"].get("original"):
            # La espera es de un video propio: `avanzar_original` lo relanza (y limpia la espera
            # cuando entra); `subir --carpeta` no sabe subir un archivo.
            return
        carpeta = self.estado["limite_canal"]["carpeta"]
        # Si el servicio se cortó durante el reintento, el video pudo quedar subido.
        if self.ya_subido(Path(carpeta).name):
            self.estado["limite_canal"] = None
            self.guardar()
            return
        self.lanzar_paso("subir", "--carpeta", carpeta)

    def adelantar_render(self):
        """Renderiza el siguiente álbum aceptado mientras otro se sube.

        Uno solo por adelantado: si ya hay un aceptado renderizado esperando, no se lanza otro (los
        videos esperan en el SSD). Se verifica y se sube cuando termina la subida en curso.
        """
        if self.gpu_ocupada():
            return
        renderizados = {Path(carpeta).name for carpeta in pa.albumes_por_aprobar()}
        if any(nombre in renderizados for nombre in self.estado["aceptados"]):
            return
        for nombre in self.estado["aceptados"]:
            if any((origen / nombre).is_dir() for origen in pa.DIRS_ORIGEN_RENDER):
                self.render_adelantado = nombre
                self.lanzar_paso("renderizar", "--carpeta", nombre)
                return

    # -- videos propios -------------------------------------------------------

    def originales_activos(self):
        """Hay de dónde ofrecer videos propios: alguna de sus carpetas existe en este momento."""
        return any(Path(raiz).is_dir() for raiz in pa.raices_de_originales())

    def hay_paso(self, nombre, video_id=None):
        """Si corre un paso con ese nombre (y, si se pide, ese `--video-id`)."""
        return any(
            argumentos[0] == nombre and (video_id is None or valor(argumentos, "--video-id") == video_id)
            for argumentos, _ in self.tareas
        )

    def avanzar_original(self):
        """Un solo video propio a la vez: busca el próximo para ofrecer cuando no hay pregunta ni
        subida en curso, o sigue la subida en curso en el paso donde quedó. No frena a los álbumes."""
        original = self.estado["original"]
        if original:
            self.seguir_original(original)
            return
        if not self.originales_activos() or self.ahora() < self.original_pausado_hasta:
            return
        if any(p["tipo"] == "original" for p in self.estado["preguntas"].values()):
            return
        if self.hay_paso("siguiente_original"):
            return
        self.lanzar_paso("siguiente_original", *[f"--excluir={a}" for a in self.estado["originales_descartados"]])

    def seguir_original(self, original):
        paso, archivo = original["paso"], original["archivo"]
        if paso == "subir":
            if self.hay_paso("subir_original"):
                return
            espera = self.estado["limite_canal"]
            # Con el límite diario alcanzado no se sube: el reintento propio espera a su hora.
            if espera and not (espera.get("original") and self.ahora() >= espera["hasta"]):
                return
            self.lanzar_paso("subir_original", "--archivo", archivo)
        elif paso == "papelera":
            if not self.hay_paso("papelera_original"):
                self.lanzar_paso("papelera_original", "--archivo", archivo)
        else:
            self.retomar_programar_original(original)

    def retomar_programar_original(self, original):
        """El video propio espera a `programar`. Si el servicio se reinició justo cuando `programar`
        terminaba, su resultado se perdió y nada lo relanza (ya no está en pendientes): si quedó
        programado va a la papelera; si no hay rastro, el archivo se queda donde está."""
        video_id = original["video_id"]
        if (
            self.hay_paso("programar", video_id=video_id)
            or any(a[0] == "programar" and valor(a, "--video-id") == video_id for _, a in self.reintentos)
            or any(p.get("video_id") == video_id for p in self.estado["preguntas"].values())
            or pa.buscar_pendiente(video_id)
        ):
            return
        if pa.video_programado(video_id):
            self.mandar_original_a_la_papelera(video_id)
        else:
            self.cerrar_original(video_id, "no sé en qué quedó el video en YouTube")

    def mandar_original_a_la_papelera(self, video_id):
        """`programar` terminó bien, o sea que YouTube ya procesó el video: el archivo pasa a la papelera."""
        original = self.estado["original"]
        if not original or original.get("video_id") != video_id:
            return
        original["paso"] = "papelera"
        self.guardar()
        self.lanzar_paso("papelera_original", "--archivo", original["archivo"])

    def cerrar_original(self, video_id, razon, reofrecer=False):
        """El video propio no llegó a publicarse: el archivo se queda en su lugar y se sigue con otro.

        Con `reofrecer` (YouTube no tiene una copia usable) se lo puede volver a ofrecer más adelante.
        """
        original = self.estado["original"]
        if not original or original.get("video_id") != video_id:
            return
        self.estado["original"] = None
        self.guardar()
        texto = (
            f"📁 {Path(original['archivo']).name} sigue en su lugar: no lo mandé a la papelera "
            f"porque {razon}."
        )
        if reofrecer:
            try:
                pa.reofrecer_original(original["archivo"])
                texto += " Te lo vuelvo a ofrecer más adelante."
            except (OSError, pa.RegistroOriginalesIlegible) as exc:
                log.warning("No pude marcar %s para volver a ofrecerlo: %s", original["archivo"], exc)
        self.avisar(texto)

    def texto_de_original(self, candidato):
        tipo = {"lyric_video": "Lyric video terminado", "letra_vieja": "Letra vieja"}.get(
            candidato.get("tipo"), "Video tuyo"
        )
        texto = (
            f"🎬 ¿Subo este video tuyo?\n\n{candidato['titulo']}\n"
            f"{tipo} · {Path(candidato['archivo']).name} · {tamano_legible(candidato.get('tamano'))}"
        )
        descripcion = (candidato.get("descripcion") or "").strip()
        if descripcion:
            texto += f"\n\n{descripcion[:300]}{'…' if len(descripcion) > 300 else ''}"
        return (
            f"{texto}\n\nSe sube como privado y se programa como un álbum. Cuando YouTube termine de "
            "procesarlo, el archivo pasa 24 h a la papelera (↩️ Deshacer lo devuelve)."
        )

    def tras_siguiente_original(self, resultado, argumentos):
        if resultado.get("ok"):
            self.preguntar(
                "original", self.texto_de_original(resultado),
                archivo=resultado["archivo"], titulo=resultado["titulo"],
            )
            return
        self.original_pausado_hasta = self.ahora() + INTERVALO_ORIGINALES_S
        motivo = resultado.get("motivo")
        if motivo == "sin_originales":
            return
        texto = f"⚠️ No pude buscar un video tuyo para ofrecerte ({motivo}). Reintento en 1 h."
        if resultado.get("log"):
            texto += f"\nLog: {resultado['log']}"
        self.avisar_una_vez(f"siguiente_original_{motivo}", texto)

    def tras_subir_original(self, resultado, argumentos):
        archivo = valor(argumentos, "--archivo")
        original = self.estado["original"]
        if not original or original["archivo"] != archivo:
            log.warning("Terminó la subida de %s, que ya no está en curso", archivo)
            return
        nombre = Path(archivo).name
        motivo = resultado.get("motivo")
        espera = self.estado["limite_canal"]
        if espera and espera.get("original") and espera["carpeta"] == archivo and motivo != "limite_canal":
            self.estado["limite_canal"] = None
            self.guardar()
        if resultado.get("ok"):
            video_id = resultado["video_id"]
            titulo = resultado.get("titulo") or original["titulo"]
            original.update(paso="programar", video_id=video_id, titulo=titulo)
            self.guardar()
            self.avisar(
                f"⏫ Subido como privado: {titulo}\n"
                "Espero que YouTube lo procese, reviso reclamos, activo la monetización y te aviso "
                f"cuándo sale. Cuando termine, {nombre} pasa 24 h a la papelera."
            )
            # Tras un reinicio, `iniciar` ya pudo haber relanzado `programar` por su pendiente.
            if not self.hay_paso("programar", video_id=video_id):
                self.lanzar_paso("programar", "--video-id", video_id, "--esperar")
            return
        if motivo == "limite_canal":
            self.esperar_el_limite(archivo, original=True)
            return
        # No se descarta: se vuelve a preguntar más tarde, no en cada vuelta.
        self.estado["original"] = None
        self.guardar()
        self.original_pausado_hasta = self.ahora() + REINTENTO_S
        explicacion = MOTIVOS_SUBIDA.get(motivo) or resultado.get("detalle") or motivo
        self.avisar(
            f"❌ No pude subir {nombre}: {explicacion}. Si sigue en su carpeta, te lo vuelvo a "
            f"preguntar en {duracion_legible(REINTENTO_S)}."
        )

    def tras_papelera_original(self, resultado, argumentos):
        archivo = valor(argumentos, "--archivo")
        nombre = Path(archivo).name
        original = self.estado["original"]
        if original and original["archivo"] == archivo:
            self.estado["original"] = None
            self.guardar()
        if resultado.get("ok"):
            self.preguntar(
                "deshacer",
                f"🗑 Pasé {nombre} a la papelera: ya está en YouTube, y esa copia es la que queda.\n\n"
                "Queda 24 h en la papelera: ↩️ Deshacer lo devuelve a su carpeta.",
                papelera=resultado["papelera"],
                album=nombre,
            )
            return
        motivo = resultado.get("motivo")
        razon = MOTIVOS_PAPELERA_ORIGINAL.get(motivo) or resultado.get("detalle") or motivo
        self.avisar(f"❌ No pude pasar {nombre} a la papelera ({razon}). Sigue donde estaba.")

    # -- resultados de cada paso -------------------------------------------

    def avisar_apartados(self, apartados):
        """Lo que el render movió a Ya publicados/ sin renderizar, y lo que no pudo mover."""
        movidos = [a for a in apartados if "error" not in a]
        if movidos:
            self.avisar(
                f"📦 Ya estaban publicados: los moví a {pa.DIR_YA_PUBLICADOS.name}/ sin renderizar.\n"
                + lista_con_tope(
                    f"• {a['album']} → {a['como']} ({ORIGEN_PUBLICADO.get(a['origen'], a['origen'])})"
                    for a in movidos
                )
            )
        for a in apartados:
            if "error" in a and a["album"] not in self.no_apartados:
                self.no_apartados.add(a["album"])
                self.avisar(
                    f"⚠️ {a['album']}: {a['error']}\nYa está publicado y no pude moverlo a "
                    f"{pa.DIR_YA_PUBLICADOS.name}/. Sigue en su carpeta y no lo renderizo."
                )

    def avisar_lista_negra(self, lista_negra):
        """Lo que se movió a Lista negra/ por ser de una banda de la lista, y lo que no se pudo mover.

        Es una coincidencia de nombre: una banda distinta con el mismo nombre también se aparta,
        y este aviso es la única forma de enterarse.
        """
        movidos = [a for a in lista_negra if "error" not in a]
        if movidos:
            self.avisar(
                f"⛔ Aparté {cantidad_de_albumes(len(movidos))} de bandas en la lista negra "
                f"({pa.DIR_LISTA_NEGRA_BANDAS.name}/), sin renderizar.\n"
                + lista_con_tope(f"• {a['album']}" for a in movidos)
            )
        for a in lista_negra:
            clave = f"lista_negra:{a['album']}"
            if "error" in a and clave not in self.no_apartados:
                self.no_apartados.add(clave)
                self.avisar(
                    f"⚠️ {a['album']}: {a['error']}\nEs de una banda en la lista negra y no pude "
                    f"moverlo a {pa.DIR_LISTA_NEGRA_BANDAS.name}/. Sigue en su carpeta y no lo "
                    "ofrezco ni lo renderizo."
                )

    def avisar_ya_en_youtube(self, ya_en_youtube):
        """Una línea por cada álbum que `buscar` apartó porque ya está completo en YouTube, y lo que no se pudo mover.

        Se aparta sin preguntar (decisión del 2026-12-05), así que este aviso es la única forma de enterarse,
        y de rescatar una carpeta de Ya en YouTube/ si el título no era el mismo álbum. Lo apartado se lee de
        `ya_en_youtube.tsv`, que `buscar` escribe al mover cada álbum, y no del resultado del paso: un `buscar`
        que murió a mitad (reinicio, tiempo agotado) no devuelve resultado, y lo que alcanzó a mover se avisa
        con el `buscar` siguiente. `ya_en_youtube_avisados` cuenta las filas ya avisadas.
        """
        # Los que `buscar` movió pero no pudo anotar (disco lleno, nombre que no es UTF-8) solo vienen en el resultado.
        sin_fila = [a for a in ya_en_youtube if "error" not in a and a.get("sin_anotar")]
        nuevas = []
        filas = pa.leer_ya_en_youtube()
        # Ilegible (None): no se toca el contador, que tomarlo por vacío reenviaría todo lo ya avisado.
        al_dia = filas is not None and self.contar_ya_en_youtube_sin_avisar(filas)
        if al_dia:
            avisados = self.estado["ya_en_youtube_avisados"]
            if avisados > len(filas):  # el archivo se vació o se reemplazó: lo que tiene ahora es nuevo
                avisados = 0
            nuevas = filas[avisados:]
        lineas = [f"📺 Aparté {f['album']}: ya está en YouTube ({f['video']})" for f in nuevas + sin_fila]
        if lineas:
            self.avisar(lista_con_tope(lineas))
        # El contador avanza después del envío: si el servicio muere al mandar, esas filas se avisan la próxima vez.
        if al_dia and self.estado["ya_en_youtube_avisados"] != len(filas):
            self.estado["ya_en_youtube_avisados"] = len(filas)
            self.guardar()
        for a in ya_en_youtube:
            clave = f"ya_en_youtube:{a['album']}"
            if "error" in a and clave not in self.no_apartados:
                self.no_apartados.add(clave)
                self.avisar(
                    f"⚠️ {a['album']}: {a['error']}\nYa está en YouTube ({a['video']}) y no pude moverlo a "
                    f"{pa.DIR_YA_EN_YOUTUBE.name}/. Sigue en su carpeta y te lo pregunto igual."
                )

    def contar_ya_en_youtube_sin_avisar(self, filas=None):
        """Sin contador (primer arranque con el aviso desde ya_en_youtube.tsv, o un estado perdido), lo ya anotado
        se da por avisado y no se repite como nuevo. Devuelve False si el contador no existía o no se pudo crear."""
        if "ya_en_youtube_avisados" in self.estado:
            return True
        filas = pa.leer_ya_en_youtube() if filas is None else filas
        if filas is not None:
            self.estado["ya_en_youtube_avisados"] = len(filas)
            self.guardar()
        return False

    def avisar_lo_apartado(self, resultado):
        """Avisa lo que el paso apartó a Ya publicados/, a Lista negra/ y a Ya en YouTube/; True si algo no se pudo mover."""
        apartados = resultado.get("ya_publicados") or []
        lista_negra = resultado.get("lista_negra_bandas") or []
        self.avisar_apartados(apartados)
        self.avisar_lista_negra(lista_negra)
        self.avisar_ya_en_youtube(resultado.get("ya_en_youtube") or [])
        return any("error" in a for a in apartados + lista_negra)

    def preguntar_por_oferta(self, resultado):
        """La pregunta de lo que trajo un `buscar` con éxito: un estreno de metal-tracker o un álbum de la cola."""
        self.avisos.clear()
        previas, enlace = busqueda_en_youtube(resultado)
        if resultado.get("fuente") == "metal_tracker":
            # Todavía no hay carpeta: se pregunta si se baja.
            self.preguntar_por_estreno(resultado, previas, enlace)
            return
        # Solo el álbum del turno popular lleva sus descargas; el del orden de hoy, aunque su
        # banda sea conocida, y el del modo aleatorio se preguntan como siempre.
        descargas = resultado.get("descargas_metal_tracker") if resultado.get("turno") == "popular" else None
        self.preguntar_por_album(
            resultado["album"], resultado["carpeta"], resultado.get("portada"), previas, enlace, descargas
        )

    def tras_buscar(self, resultado, argumentos, adelantada=False):
        """`adelantada`: el resultado viene de la búsqueda lanzada con una oferta en pantalla (`revisar_tareas`)."""
        sin_mover = self.avisar_lo_apartado(resultado)
        if adelantada:
            if resultado.get("ok") or self.hay_oferta_abierta():
                # Se pregunta cuando se conteste la oferta que lo lanzó y nada frene la cola: `avanzar_album`
                # (en este mismo ciclo si ya estaba contestada). Un fallo con la oferta abierta se calla.
                self.guardar_oferta_adelantada(resultado)
            else:
                # Un fallo con la oferta ya contestada es el `buscar` que el servicio esperaba: `avanzar_album`
                # lo atiende como uno normal, si la cola está libre.
                self.fallo_adelantado = (resultado, sin_mover)
            return
        self.resolver_buscar(resultado, sin_mover)

    def resolver_buscar(self, resultado, sin_mover):
        """Lo que sigue al resultado de un `buscar` normal (ya avisado lo apartado): preguntar, pausar o cerrar la lista."""
        motivo = resultado.get("motivo")
        if resultado.get("ok"):
            self.preguntar_por_oferta(resultado)
        elif motivo == "sin_albumes":
            if sin_mover:
                # El álbum que no se pudo mover sigue en la cola: sin pausa, se relanzaría la
                # búsqueda en cada vuelta.
                self.album_pausado_hasta = self.reloj() + REINTENTO_S
            if self.estado["modo_lista"] and self.estado["lista"]:
                # Los que quedan ya están en la lista: esta pregunta frena la búsqueda.
                cantidad = cantidad_de_albumes(len(self.estado["lista"]))
                self.preguntar("fin_lista", f"📭 No quedan más álbumes. En la lista hay {cantidad}.")
        else:
            texto = f"⚠️ No pude buscar el próximo álbum ({motivo}). Reintento en 30 min."
            if resultado.get("log"):
                texto += f"\nLog: {resultado['log']}"
            self.avisar_una_vez(f"buscar_{motivo}", texto)
            self.album_pausado_hasta = self.reloj() + REINTENTO_S

    def tras_descargar_metal_tracker(self, resultado, argumentos):
        bajando = self.estado["descargando_metal_tracker"] or {}
        self.estado["descargando_metal_tracker"] = None
        self.guardar()
        album = resultado.get("album") or bajando.get("album") or f"el estreno {id_metal_tracker_de(argumentos)}"
        if resultado.get("ok") and resultado.get("carpeta"):
            self.avisos.clear()
            # Lo mismo que ➕ o «Renderizar y subir», según el modo en que esté el servicio ahora
            # (2026-12-05: en modo lista se renderizaba y se subía enseguida, fuera de la lista).
            if self.estado["modo_lista"]:
                nombre = Path(resultado["carpeta"]).name
                if nombre not in self.estado["lista"]:
                    self.estado["lista"].append(nombre)
                self.guardar()
                self.avisar(f"✅ Bajé {album} de metal-tracker y lo sumé a la lista ({len(self.estado['lista'])}).")
                return
            # Como si el usuario hubiera aprobado un álbum de la cola en esa carpeta: no pregunta de nuevo.
            self.aceptar_album(resultado["carpeta"])
            return
        motivo = resultado.get("motivo") or "sin_respuesta"
        explicacion = (
            MOTIVOS_DESCARGA_METAL_TRACKER.get(motivo) or resultado.get("detalle") or motivo
        )
        texto = f"❌ No bajé {album} de metal-tracker: {explicacion}."
        if resultado.get("preservado_en"):
            texto += f" Lo descargado quedó en {resultado['preservado_en']}."
        self.avisar(f"{texto} Sigo con el próximo.")

    def tras_saltar_metal_tracker(self, resultado, argumentos):
        if resultado.get("ok"):
            return
        detalle = resultado.get("detalle") or resultado.get("motivo") or "sin_respuesta"
        self.avisar(
            f"⚠️ No pude anotar que saltaste el estreno {id_metal_tracker_de(argumentos)} de metal-tracker "
            f"({detalle}). Sigo con el próximo."
        )

    def tras_renderizar(self, resultado, argumentos):
        lanzado = valor(argumentos, "--carpeta")
        adelantado = self.render_adelantado is not None and lanzado == self.render_adelantado
        if adelantado:
            self.render_adelantado = None
        sin_mover = self.avisar_lo_apartado(resultado)
        motivo = resultado.get("motivo")
        if motivo == "sin_albumes" and sin_mover:
            # El álbum que no se pudo mover sigue en la cola: sin pausa, se relanzaría el render
            # en cada vuelta.
            self.album_pausado_hasta = self.reloj() + REINTENTO_S
        if resultado.get("ok"):
            self.avisos.clear()
            # Un render nuevo con el nombre de uno descartado antes se vuelve a preguntar.
            nombre = Path(resultado["carpeta"]).name
            for lista in ("rechazados", "subidos"):
                if nombre in self.estado[lista]:
                    self.estado[lista].remove(nombre)
            self.guardar()
            if adelantado:
                # Lo verifica avanzar_album cuando termine la subida y nada frene la cola.
                return
            self.lanzar_paso("verificar", "--carpeta", resultado["carpeta"])
        elif motivo in ("sin_albumes", "render_en_curso", "analisis_en_curso", "narracion_en_curso"):
            return
        elif motivo == "album_no_encontrado":
            self.avisar(f"⚠️ No encontré {resultado.get('album')} en {carpetas_de_origen()}; sigo con el próximo.")
        elif motivo == "render_fallido":
            texto = f"❌ Falló el render de {resultado.get('album')}."
            if resultado.get("log_final"):
                texto += f"\n\n{resultado['log_final'][-1500:]}"
            if resultado.get("movido_a_error404"):
                self.avisar(f"{texto}\n\nLo moví a Error404; sigo con el próximo.")
            else:
                self.preguntar(
                    "reintentar", f"{texto}\n\nSigue en su carpeta. Arreglalo y apretá Reintentar."
                )
        else:
            detalle = resultado.get("detalle") or resultado.get("libre_gb") or ""
            self.avisar_una_vez(
                f"render_{motivo}",
                f"⚠️ No pude renderizar ({motivo} {detalle}). Reintento cada 30 min.",
            )
            self.album_pausado_hasta = self.reloj() + REINTENTO_S

    def tras_verificar(self, resultado, argumentos):
        carpeta = valor(argumentos, "--carpeta")
        album = Path(carpeta).name
        if resultado.get("motivo") == "tiempo_agotado":
            # Sigue aceptado: al pasar la pausa se verifica otra vez y, si pasa, se sube.
            self.avisar(
                f"⚠️ No pude verificar {album}: el paso pasó los "
                f"{duracion_legible(limite_del_paso('verificar'))} y lo corté. "
                f"Reintento en 30 min.\nLog: {resultado.get('log')}"
            )
            self.album_pausado_hasta = self.reloj() + REINTENTO_S
            return
        aceptado = album in self.estado["aceptados"]
        if aceptado:
            self.estado["aceptados"].remove(album)
            self.guardar()
        if resultado.get("motivo") == "sin_video":
            self.estado["rechazados"].append(album)
            self.guardar()
            self.avisar(f"⚠️ {album}: el render no dejó el mp4. Lo dejo de lado.")
            return
        if aceptado and resultado.get("ok"):
            # El usuario ya dijo que no está publicado y los chequeos pasaron.
            self.lanzar_paso("subir", "--carpeta", carpeta)
            return
        texto = resultado.get("resumen") or album
        if not resultado.get("ok"):
            texto += "\n\n⚠️ Hay tests fallidos."
        previas, enlace = busqueda_en_youtube(resultado)
        texto += enlace
        self.preguntar(
            "subir",
            f"{texto}\n\n¿Lo subo?",
            foto=resultado.get("captura"),
            carpeta=carpeta,
            previas=previas,
            aceptado=aceptado,
        )

    def tras_subir(self, resultado, argumentos):
        carpeta = valor(argumentos, "--carpeta")
        album = Path(carpeta).name
        motivo = resultado.get("motivo")
        espera = self.estado["limite_canal"]
        if espera and espera["carpeta"] == carpeta and motivo != "limite_canal":
            self.estado["limite_canal"] = None
            self.guardar()
        if resultado.get("ok"):
            # Si la carpeta no se pudo borrar, el mp4 sigue ahí: no se vuelve a ofrecer.
            self.estado["subidos"].append(album)
            self.guardar()
            texto = (
                f"⏫ Subido como privado: {resultado['titulo']}\n"
                "Espero que YouTube lo procese, reviso reclamos, activo la monetización y te aviso cuándo sale."
            )
            if not resultado.get("carpeta_borrada"):
                texto += f"\n⚠️ No pude borrar la carpeta; sigue ocupando espacio: {carpeta}"
            if resultado.get("miniatura") is False:
                texto += (
                    f"\n⚠️ No pude poner la miniatura ({resultado.get('miniatura_error')}); "
                    "YouTube muestra un fotograma del intro. Ponela a mano: "
                    f"https://studio.youtube.com/video/{resultado['video_id']}/edit"
                )
            self.avisar(texto)
            self.lanzar_paso("programar", "--video-id", resultado["video_id"], "--esperar")
            return
        if motivo == "genero_bloqueado":
            self.avisar_genero_bloqueado(resultado, carpeta)
            return
        # Pudo morir después de subir: si el video quedó registrado, no se pregunta otra vez.
        if self.ya_subido(album):
            return
        if motivo == "limite_canal" and Path(carpeta).is_dir():
            self.esperar_el_limite(carpeta)
            return
        explicacion = MOTIVOS_SUBIDA.get(motivo) or resultado.get("detalle") or motivo
        if not Path(carpeta).is_dir():
            self.avisar(f"❌ No pude subir {album}: {explicacion}. La carpeta ya no existe.")
            return
        self.preguntar("subir", f"❌ No pude subir {album}: {explicacion}.\n\n¿Reintento?", carpeta=carpeta)

    def avisar_genero_bloqueado(self, resultado, carpeta):
        """`subir` no subió el álbum por su género: un aviso, sin preguntar, porque reintentar no
        cambia el género. Si la carpeta no se pudo apartar, sigue en su sitio y no se vuelve a ofrecer."""
        album = Path(carpeta).name
        texto = (
            f"⛔ No subí {album} ({resultado.get('genero')}): el porngrind está bloqueado desde el "
            "strike del 2026-12-02."
        )
        if resultado.get("destino"):
            texto += f"\nMoví la carpeta a {resultado['destino']} y no la borré. Sigo con el próximo."
        else:
            self.estado["rechazados"].append(album)
            self.guardar()
            texto += (
                f"\n⚠️ No pude moverla ({resultado.get('error')}): sigue en {Path(carpeta).parent.name}/ "
                "y no la ofrezco otra vez. Sigo con el próximo."
            )
        self.avisar(texto)

    def ya_subido(self, album):
        """Si el video del álbum ya quedó registrado, lo da por subido y sigue con su fecha."""
        subido = next((p for p in pa.leer_pendientes() if p.get("album") == album), None)
        if not subido:
            return False
        self.estado["subidos"].append(album)
        self.guardar()
        self.avisar(f"⏫ {album} ya estaba subido ({subido['video_id']}); sigo con la fecha.")
        if not any(valor(a, "--video-id") == subido["video_id"] for a, _ in self.tareas if a[0] == "programar"):
            self.lanzar_paso("programar", "--video-id", subido["video_id"], "--esperar")
        return True

    def esperar_el_limite(self, carpeta, original=False):
        """La subida chocó con el límite diario de YouTube: no se pregunta, porque cada intento
        fallaría igual, y se reintenta sola. El primer reintento es cuando la subida más vieja
        de las últimas 24 h las cumple; los que siguen, cada hora. `original`: la subida es la de
        un video propio y `carpeta` es su archivo."""
        album = Path(carpeta).name
        ahora = self.ahora()
        espera = self.estado["limite_canal"]
        if espera and espera["carpeta"] == carpeta:
            # El reintento chocó otra vez: el aviso ya salió.
            espera["hasta"] = ahora + REINTENTO_LIMITE_S
            self.guardar()
            return
        if espera and original:
            # Ya hay una espera (la de un álbum): la subida propia se relanza cuando termine.
            return
        if espera:
            # Otro álbum (un «✅ Subir» tocado durante la espera): la espera sigue con el primero.
            self.avisar(
                f"❌ No pude subir {album}: YouTube no deja subir más videos por hoy. "
                f"Te lo vuelvo a ofrecer cuando suba {Path(espera['carpeta']).name}."
            )
            return
        subidas = subidas_recientes(ahora)
        hasta = subidas[0] + VENTANA_LIMITE_S + MARGEN_LIMITE_S if subidas else ahora + REINTENTO_LIMITE_S
        self.estado["limite_canal"] = {"carpeta": carpeta, "hasta": hasta}
        if original:
            self.estado["limite_canal"]["original"] = True
        self.guardar()
        cuantas = f" ({len(subidas)} en 24 h)" if subidas else ""
        quien = (
            f"«{self.estado['original']['titulo']}» espera"
            if original else f"{album} espera en {Path(carpeta).parent.name}/"
        )
        self.avisar(
            f"⏸ Llegué al límite de subidas de YouTube{cuantas}. {quien} y lo reintento solo a las "
            f"{time.strftime('%H:%M', time.localtime(hasta))}; si no entra, cada hora. "
            "Mientras tanto no subo otro."
        )

    def tras_eliminar(self, resultado, argumentos):
        album = Path(valor(argumentos, "--carpeta")).name
        entrada = self.estado["censura"].get(album)
        de_censura = entrada is not None and entrada["paso"] == "eliminar"
        if resultado.get("ok"):
            if de_censura:
                # Deshacer lo devuelve a donde estaba antes de Censurar: se vuelve a preguntar.
                del self.estado["censura"][album]
                texto = f"🗑 Borré {album}, que estaba en Censura/."
            else:
                texto = f"🗑 Borré {album}: ya estaba publicado. Sigo con el próximo."
            # No frena al próximo álbum: queda abierta hasta que se aprieta o se vacía la papelera.
            self.preguntar(
                "deshacer",
                f"{texto}\n\nQueda 24 h en la papelera: ↩️ Deshacer lo devuelve a su carpeta.",
                papelera=resultado["papelera"],
                album=album,
            )
            return
        if de_censura:
            entrada["paso"] = "pregunta"
            self.preguntar(
                "censura_fallida",
                f"❌ No pude borrar {album} ({resultado.get('motivo')}). Sigue en Censura/.",
                album=album, carpeta=entrada["carpeta"], intento=entrada["intento"],
            )
            return
        # Que no se vuelva a ofrecer: la carpeta sigue ahí y el usuario ya decidió.
        self.estado["rechazados"].append(album)
        self.guardar()
        self.avisar(
            f"❌ No pude borrar {album} ({resultado.get('motivo')}). "
            f"Quedó en {Path(valor(argumentos, '--carpeta')).parent.name}/."
        )

    def tras_a_censura(self, resultado, argumentos):
        origen = valor(argumentos, "--carpeta")
        album = resultado.get("album") or Path(origen).name
        if resultado.get("ok"):
            # El análisis queda en cola: revisar_censura lo lanza cuando la GPU esté libre.
            self.estado["censura"][album] = {"paso": "censurar", "carpeta": resultado["carpeta"], "intento": 1}
            self.guardar()
            return
        self.estado["censura"].pop(album, None)
        self.guardar()
        motivo = resultado.get("motivo")
        self.avisar(
            f"❌ No pude apartar {album} para censurar su portada "
            f"({MOTIVOS_CENSURA.get(motivo) or resultado.get('detalle') or motivo})."
        )

    def tras_censurar(self, resultado, argumentos):
        carpeta = valor(argumentos, "--carpeta")
        album = Path(carpeta).name
        # Antes que todo: un modelo que quedó cargado se avisa aunque el álbum ya no esté o el análisis
        # siga en cola. A lo sumo una vez por hora: con la GPU ocupada se reintenta cada pocos minutos.
        # Una descarga que sale bien cierra la racha, y la próxima falla avisa enseguida.
        ultimo = self.modelo_cargado_avisado
        if resultado.get("descargado") is False and (ultimo is None or self.ahora() - ultimo >= AVISO_MODELO_CARGADO_S):
            self.modelo_cargado_avisado = self.ahora()
            self.avisar(
                f"⚠️ El modelo que analizó la portada de {album} sigue cargado en la GPU. Un render "
                "ahora puede fallar por falta de memoria: revisá `ollama ps`."
            )
        elif resultado.get("descargado") is True:
            self.modelo_cargado_avisado = None
        entrada = self.estado["censura"].get(album)
        if entrada is None:
            log.warning("Terminó el análisis de %s, que ya no está en el estado", album)
            return
        motivo = resultado.get("motivo")
        if motivo in ("render_en_curso", "narracion_en_curso"):
            # Se resuelve solo cuando termine el render o la narración: el análisis sigue en cola.
            return
        if motivo == "gpu_ocupada":
            # Otro programa (un render de Blender, por ejemplo) tiene la VRAM. El análisis sigue en
            # cola y se vuelve a probar en unos minutos; se avisa una vez, no en cada prueba.
            self.censura_en_espera_hasta = self.ahora() + ESPERA_GPU_CENSURA_S
            self.avisar_una_vez(
                "gpu_ocupada",
                f"⏳ La portada de {album} espera a que se libere la GPU ({resultado.get('detalle') or motivo}). "
                "Otro programa la está usando, y con el modelo a medias en la CPU la computadora se traba. "
                f"Vuelvo a probar cada {ESPERA_GPU_CENSURA_S // 60} minutos, sin avisar de nuevo.",
            )
            return
        self.avisos.discard("gpu_ocupada")
        intento = resultado.get("intento") or int(valor(argumentos, "--intento"))
        entrada["paso"] = "pregunta"
        if resultado.get("ok"):
            # Desde acá hay una censura en disco que se puede aceptar aunque falle el intento siguiente.
            entrada["analizado"] = True
            self.preguntar_por_censura(album, carpeta, intento, resultado)
            return
        causa = MOTIVOS_CENSURA.get(motivo) or resultado.get("detalle") or motivo
        texto = f"❌ No pude analizar la portada de {album} (intento {intento}): {causa}."
        if resultado.get("log"):
            texto += f"\nLog: {resultado['log']}"
        texto += "\n\nSigue en Censura/. 🔁 Volver a analizar repite el intento."
        tipo = "censura_fallida"
        if entrada.get("analizado"):
            tipo = "censura_reintentar"
            texto += " ✅ Aceptar pone la última censura que te mandé."
        self.preguntar(tipo, texto, album=album, carpeta=carpeta, intento=intento)

    def preguntar_por_censura(self, album, carpeta, intento, resultado):
        """La original va antes, sin botones (Telegram no admite botones en un grupo de fotos), y
        la censurada después, con la pregunta."""
        zonas, nuevas = resultado.get("zonas") or 0, resultado.get("nuevas") or 0
        sin_leer = resultado.get("sin_leer") or 0
        cuantas = f"{zonas} zona" if zonas == 1 else f"{zonas} zonas"
        if not zonas:
            # Con pedazos sin leer, «nada que tapar» sería afirmar algo que nadie miró.
            encontrado = "no encontré nada que tapar en lo que pude leer" if sin_leer else "no se encontró nada que tapar"
            texto = (
                f"🔞 {album}, intento {intento}: {encontrado}.\n\n"
                "✅ Aceptar deja la portada como está."
            )
        elif not nuevas:
            texto = (
                f"🔞 {album}, intento {intento}: no encontré nada nuevo; sigue la censura de los "
                f"intentos anteriores ({cuantas})."
            )
        else:
            tapado = ", ".join(dict.fromkeys(resultado.get("encontradas") or [])) or "lo que encontré"
            texto = f"🔞 {album}, intento {intento}: tapé {tapado} ({cuantas} en total)."
        if sin_leer:
            texto += (
                f"\n\n⚠️ {sin_leer} de {resultado.get('pedazos') or sin_leer} pedazos no se pudieron "
                "leer: puede quedar algo sin tapar."
            )
        censurada = resultado.get("censurada")
        previas = []
        if censurada:
            texto += " Arriba está la original."
            previas = [{"texto": f"🖼 {album}: la portada original.", "foto": resultado["original"], "enviada": False}]
        self.preguntar(
            "censura",
            f"{texto}\n\n🔁 Volver a analizar busca con más detalle.",
            foto=censurada or resultado.get("original"),
            previas=previas, album=album, carpeta=carpeta, intento=intento,
        )

    def tras_aceptar_censura(self, resultado, argumentos):
        carpeta = valor(argumentos, "--carpeta")
        album = Path(carpeta).name
        entrada = self.estado["censura"].pop(album, None) or {"carpeta": carpeta, "intento": 1}
        if resultado.get("ok"):
            nombre = Path(resultado["carpeta"]).name
            # Lo mismo que ➕ o «Renderizar y subir», según el modo en que esté el servicio ahora.
            if self.estado["modo_lista"]:
                if nombre not in self.estado["lista"]:
                    self.estado["lista"].append(nombre)
                texto = f"✅ Puse la portada censurada de {album} y lo sumé a la lista ({len(self.estado['lista'])})."
            else:
                if nombre not in self.estado["aceptados"]:
                    self.estado["aceptados"].append(nombre)
                texto = f"✅ Puse la portada censurada de {album}; lo renderizo y lo subo."
            self.guardar()
            self.avisar(texto)
            return
        entrada["paso"] = "pregunta"
        self.estado["censura"][album] = entrada
        motivo = resultado.get("motivo")
        # El análisis sigue en disco: ✅ Aceptar lo vuelve a intentar sin gastar la GPU.
        self.preguntar(
            "censura_fallida" if motivo == "sin_analisis" else "censura_reintentar",
            f"❌ No pude poner la portada censurada de {album}: "
            f"{MOTIVOS_CENSURA.get(motivo) or resultado.get('detalle') or motivo}.\n\nSigue en Censura/.",
            album=album, carpeta=carpeta, intento=entrada["intento"],
        )

    def tras_restaurar(self, resultado, argumentos):
        album = resultado.get("album") or Path(valor(argumentos, "--papelera")).name
        if resultado.get("ok"):
            if resultado.get("original"):
                # Ya está en YouTube: preguntar otra vez subiría un duplicado.
                self.avisar(
                    f"↩️ Volvió {album} a {Path(resultado['carpeta']).parent.name}/: ya está en "
                    "YouTube y no te lo vuelvo a ofrecer."
                )
                return
            self.avisar(
                f"↩️ Volvió {album} a {Path(resultado['carpeta']).parent.name}/. "
                "Te lo vuelvo a preguntar cuando le toque."
            )
            return
        motivo = resultado.get("motivo")
        motivos = MOTIVOS_RESTAURAR_ORIGINAL if resultado.get("original") else MOTIVOS_RESTAURAR
        self.avisar(f"❌ No pude devolver {album}: {motivos.get(motivo, motivo)}.")

    def tras_programar(self, resultado, argumentos):
        video_id = valor(argumentos, "--video-id")
        motivo = resultado.get("motivo")
        if resultado.get("ok"):
            self.fallos_programar.pop(video_id, None)
            self.avisar(resultado["resumen"])
            monetizacion = resultado.get("monetizacion") or {}
            if monetizacion.get("estado") == "fallo":
                titulo = resultado.get("titulo") or video_id
                causa = MOTIVOS_MONETIZACION.get(monetizacion.get("motivo")) or monetizacion.get("motivo")
                self.avisar(
                    f"⚠️ No pude activar la monetización de \"{titulo}\" ({causa}).\n"
                    "No frené el video por esto; actívala a mano:\n"
                    f"https://studio.youtube.com/video/{video_id}/monetization"
                )
            self.preguntar_por_lista_negra(resultado, video_id)
            self.preguntar_por_impugnar(resultado, video_id)
            self.mandar_original_a_la_papelera(video_id)
        elif motivo == "reclamo_desconocido":
            titulo = resultado.get("titulo") or video_id
            # Un fallo pasajero del navegador se reintenta como los demás fallos; una página que
            # no se entiende no mejora sola, y se pregunta enseguida.
            if resultado.get("detalle") == "error_navegador":
                if self.reintentar_programar(
                    video_id,
                    argumentos,
                    f"⚠️ No pude revisar los reclamos de \"{titulo}\" (falló el navegador). "
                    "Reintento en 30 min.",
                ):
                    return
                # La respuesta del usuario arranca de nuevo: sin fallos arrastrados.
                self.fallos_programar.pop(video_id, None)
            self.preguntar(
                "reclamo",
                f"🤔 No pude saber si \"{titulo}\" tiene reclamo ({resultado.get('detalle')}).\n"
                f"https://studio.youtube.com/video/{video_id}/copyright\n\n"
                "¿Tiene reclamo de derechos de autor?",
                foto=resultado.get("captura_studio"),
                video_id=video_id,
            )
        elif motivo == "copia_retirada":
            self.preguntar_por_copia_retirada(resultado, video_id)
            self.cerrar_original(video_id, "YouTube lo retiró como copia")
        elif motivo == "inexistente":
            self.fallos_programar.pop(video_id, None)
            titulo = resultado.get("titulo")
            nombre = f"\"{titulo}\" ({video_id})" if titulo and titulo != video_id else video_id
            self.avisar(
                f"🗑 YouTube ya no tiene {nombre}: no está ni en la API ni en Studio.\n"
                "Lo saqué de los pendientes de programar y no vuelvo a avisar."
            )
            self.cerrar_original(video_id, "YouTube ya no tiene el video", reofrecer=True)
        elif motivo in ("fallo", "no_existe"):
            self.avisar(f"❌ YouTube rechazó o perdió el video {video_id} ({motivo}).")
            # "fallo": YouTube no pudo procesarlo, no hay copia usable. "no_existe" sin respuesta
            # de Studio no asegura que no esté: volver a subirlo podría duplicarlo.
            self.cerrar_original(video_id, "YouTube rechazó o perdió el video", reofrecer=motivo == "fallo")
        elif motivo == "no_es_privado":
            self.avisar(f"⚠️ {video_id} ya no es privado: no lo programo.")
            self.cerrar_original(video_id, "el video ya no es privado")
        else:
            if not self.reintentar_programar(
                video_id, argumentos, f"⚠️ No pude programar {video_id} ({motivo}). Reintento en 30 min."
            ):
                self.preguntar(
                    "reprogramar",
                    f"⚠️ No pude programar {video_id} ({motivo}) después de "
                    f"{self.fallos_programar[video_id]} intentos.\n\n¿Reintento?",
                    video_id=video_id,
                    # El mismo comando que falló: si traía --reclamo, se respeta.
                    argumentos=list(argumentos),
                )

    def reintentar_programar(self, video_id, argumentos, aviso):
        """Cuenta un fallo seguido de `programar`. Mientras no lleguen a INTENTOS_PROGRAMAR avisa y
        agenda el mismo comando a los 30 min (True); si ya llegaron, no hace nada más (False)."""
        fallos = self.fallos_programar.get(video_id, 0) + 1
        self.fallos_programar[video_id] = fallos
        if fallos >= INTENTOS_PROGRAMAR:
            return False
        self.avisar(aviso)
        self.reintentos.append((self.reloj() + REINTENTO_S, argumentos))
        return True

    def preguntar_por_lista_negra(self, resultado, video_id):
        """Un reclamante de la lista negra: avisa y ofrece borrar el video. Nunca lo borra solo."""
        reclamantes = resultado.get("reclamantes_en_lista_negra") or []
        if not reclamantes:
            return
        titulo = resultado.get("titulo") or video_id
        lista = "\n".join(f"• {reclamante}" for reclamante in reclamantes)
        self.preguntar(
            "lista_negra",
            f"🚩 \"{titulo}\" tiene reclamo de la lista negra de reclamantes:\n{lista}\n\n"
            f"https://studio.youtube.com/video/{video_id}/claims\n\n"
            "El video sigue programado. ¿Lo elimino de YouTube? No se puede deshacer.",
            foto=resultado.get("captura_studio"),
            video_id=video_id,
        )

    def preguntar_por_copia_retirada(self, resultado, video_id):
        """YouTube retiró el video por ser copia de otro: avisa y solo ofrece borrarlo."""
        titulo = resultado.get("titulo") or video_id
        datos = "".join(f"{linea}\n" for linea in resultado.get("detalle") or [])
        registro = (
            ", y el álbum está en el registro de publicados: no se vuelve a renderizar ni a subir"
            if resultado.get("album_registrado") else ""
        )
        self.preguntar(
            "copia_retirada",
            "🚫 No se puede publicar porque es copia de otro video que YouTube retiró por derechos "
            f"de autor:\n\"{titulo}\"\n{datos}\n"
            f"Ya no queda pendiente de programar{registro}.\n"
            f"https://studio.youtube.com/video/{video_id}/edit\n\n"
            "¿Lo elimino de YouTube? No se puede deshacer.",
            foto=resultado.get("captura_studio"),
            video_id=video_id,
            titulo=resultado.get("titulo"),
        )

    def preguntar_por_impugnar(self, resultado, video_id):
        """Un video con reclamo y ninguno de la lista negra: ofrece impugnarlo. Nunca impugna solo."""
        if not resultado.get("con_reclamo") or resultado.get("reclamantes_en_lista_negra"):
            return
        titulo = resultado.get("titulo") or video_id
        reclamantes = resultado.get("reclamantes") or []
        quienes = ":\n" + "\n".join(f"• {reclamante}" for reclamante in reclamantes) if reclamantes else "."
        self.preguntar(
            "impugnar",
            f"⚖️ \"{titulo}\" tiene reclamo de derechos de autor{quienes}\n\n"
            f"https://studio.youtube.com/video/{video_id}/claims\n\n"
            "El video sigue programado. ¿Impugno los reclamos o elimino el video? Impugnar es una "
            "declaración legal a tu nombre: se envía con el motivo \"Licencia\", el texto de licencia "
            "y la firma ya configurados. Eliminar el video no se puede deshacer.",
            foto=resultado.get("captura_studio"),
            video_id=video_id,
        )

    def tras_impugnar(self, resultado, argumentos):
        video_id = valor(argumentos, "--video-id")
        lote = self.estado["lote_impugnar"]
        if lote and lote["videos"] and lote["videos"][0]["video_id"] == video_id:
            self.anotar_en_el_lote(resultado)
            return
        titulo = resultado.get("titulo") or video_id
        enlace = f"https://studio.youtube.com/video/{video_id}/claims"
        foto = resultado.get("captura")
        if resultado.get("motivo") == "sin_reclamos_impugnables":
            self.avisar(
                f"ℹ️ \"{titulo}\" no tiene reclamos que se puedan impugnar ahora "
                f"(ya estaban impugnados o ya no hay reclamos).\n{enlace}",
                foto=foto,
            )
            return
        if resultado.get("reclamos"):
            impugnados = resultado.get("impugnados", 0)
            texto = f"⚖️ Impugné {impugnados} de {resultado['reclamos']} reclamos de \"{titulo}\"."
        else:
            texto = f"❌ No pude impugnar \"{titulo}\"."
        if resultado.get("ok"):
            self.avisar(f"{texto}\n{enlace}", foto=foto)
            return
        fallos = resultado.get("fallos") or []
        if not fallos:  # un fallo antes de empezar trae el motivo en la raíz del resultado
            fallos = [{"motivo": resultado.get("motivo"), "detalle": resultado.get("detalle")}]
        for fallo in fallos:
            causa = MOTIVOS_IMPUGNACION.get(fallo.get("motivo")) or fallo.get("motivo")
            detalle = f" ({fallo['detalle']})" if fallo.get("detalle") else ""
            texto += f"\n• {causa}{detalle}"
        if pidio_verificacion({"fallos": fallos}):
            lineas = [f"{texto}\n{enlace}"]
            if resultado.get("log"):
                lineas.append(f"Log: {resultado['log']}")
            self.preguntar_por_ventana(lineas, [{"video_id": video_id, "titulo": titulo}], foto=foto)
            return
        texto += f"\nRevisa en Studio cuáles quedaron impugnados y termina a mano lo que falte:\n{enlace}"
        if resultado.get("log"):
            texto += f"\nLog: {resultado['log']}"
        self.avisar(texto, foto=foto)

    def tras_apelar(self, resultado, argumentos):
        """Avisa qué se mandó y qué resolvió YouTube; si no hubo nada, no manda nada.

        Después lanza `seguir_impugnaciones`: así las dos lecturas diarias de Studio van seguidas.
        Sin sesión en Studio no lo lanza: fallaría igual y repetiría el mismo aviso.
        """
        if resultado.get("motivo") != "sin_sesion_en_studio":
            self.lanzar_paso("seguir_impugnaciones")
        videos = resultado.get("videos") or []
        resueltos = resultado.get("resultados") or []
        fallos = resultado.get("fallos") or []

        def renglones(lista):
            return [
                f"• {v.get('titulo') or v['video_id']} ({TIPOS_APELACION[v['tipo']]})\n"
                f"  https://studio.youtube.com/video/{v['video_id']}/edit"
                for v in lista
            ]

        lineas = []
        for estado, encabezado in (
            ("rechazada", "❌ YouTube rechazó la apelación:"),
            ("aceptada", "🎉 YouTube aceptó la apelación (el video salió de la lista de Studio):"),
        ):
            hechos = [r for r in resueltos if r.get("resultado") == estado]
            if hechos:
                lineas.append(encabezado)
                lineas += renglones(hechos)
        for estado, encabezado in (
            ("enviado", "✅ Apelé en hebreo:"),
            ("no_confirmado", "⚠️ Lo envié pero Studio no mostró que llegó (revísalo):"),
            (
                "revisar_a_mano",
                "🔎 Studio solo ofrece «Revisar y tomar medidas» y el formulario no dice de qué "
                "problema es, así que no mandé nada (revísalos a mano):",
            ),
        ):
            hechos = [v for v in videos if v.get("estado") == estado]
            if hechos:
                lineas.append(encabezado)
                lineas += renglones(hechos)
        ya_apelados = sum(1 for v in videos if v.get("estado") == "ya_apelado")
        if ya_apelados:
            lineas.append(f"ℹ️ {ya_apelados} ya tenían una apelación y Studio no deja otra: no les mandé nada.")
        sin_opcion = sum(1 for v in videos if v.get("estado") == "sin_opcion")
        if sin_opcion:
            lineas.append(
                f"ℹ️ {sin_opcion} con anuncios limitados no tienen «Ver comentarios» (sin revisión manual): "
                "no les mandé nada."
            )
        for revision, encabezado in (
            (False, "❌ No pude apelar (no envié nada; lo intento de nuevo mañana):"),
            (True, "❌ No pude ver cómo va la apelación (lo miro de nuevo mañana):"),
        ):
            de_este_tipo = [f for f in fallos if bool(f.get("revision")) == revision]
            if de_este_tipo:
                lineas.append(encabezado)
                for fallo in de_este_tipo:
                    causa = MOTIVOS_APELACION.get(fallo.get("motivo")) or fallo.get("motivo")
                    lineas.append(f"• {fallo.get('titulo') or fallo.get('video_id')}: {causa}")
        motivo = resultado.get("motivo")
        if motivo:
            causa = MOTIVOS_APELACION.get(motivo) or motivo
            lineas.append(f"❌ No terminé las apelaciones de hoy: {causa}. Sigo mañana.")
        if not lineas:
            return
        if motivo or fallos:
            lineas.append(f"Log: {resultado.get('log')}")
        self.avisar_con_reintento("\n".join(["📨 Apelaciones de hoy"] + lineas))

    def tras_seguir_impugnaciones(self, resultado, argumentos):
        """Avisa qué reclamos impugnados cambiaron en Studio; si nada cambió, no manda nada.

        Un video que quedó sin reclamos se vuelve a programar como uno sin reclamo; por uno
        cuya impugnación terminó con algún reclamo pregunta si se borra.
        """
        cambios = resultado.get("cambios") or []
        fallos = resultado.get("fallos") or []
        lineas = []
        por_video = {}
        for cambio in cambios:
            por_video.setdefault(cambio["video_id"], []).append(cambio)
        for video_id, del_video in por_video.items():
            lineas.append(f"\"{del_video[0].get('titulo') or video_id}\"")
            for cambio in del_video:
                if cambio["ahora"] is None:
                    lineas.append(f"• {cambio['reclamo']}: ya no está en la lista (el reclamo se retiró)")
                else:
                    lineas.append(f"• {cambio['reclamo']}: {cambio['ahora']}\n  (antes: {cambio['antes']})")
            lineas.append(f"https://studio.youtube.com/video/{video_id}/claims")
        if lineas:
            lineas.insert(0, "⚖️ Studio cambió el estado de reclamos que impugné:")
        if fallos:
            lineas.append("❌ No pude leer los reclamos (no toqué nada; lo miro de nuevo mañana):")
            for fallo in fallos:
                causa = MOTIVOS_IMPUGNACION.get(fallo.get("motivo")) or fallo.get("motivo")
                lineas.append(
                    f"• {fallo.get('titulo') or fallo['video_id']}: {causa}\n"
                    f"  https://studio.youtube.com/video/{fallo['video_id']}/claims"
                )
        motivo = resultado.get("motivo")
        if motivo:
            causa = MOTIVOS_IMPUGNACION.get(motivo) or motivo
            lineas.append(f"❌ No terminé de mirar las impugnaciones: {causa}. Sigo mañana.")
        if lineas:
            if motivo or fallos:
                lineas.append(f"Log: {resultado.get('log')}")
            self.avisar_con_reintento("\n".join(lineas))
        for liberado in resultado.get("liberados") or []:
            # Studio ya lo leyó dos veces sin reclamos: sin la espera ni otra revisión.
            self.lanzar_paso("programar", "--video-id", liberado["video_id"], "--reclamo", "no")
        for rechazado in resultado.get("rechazados") or []:
            self.preguntar_por_impugnacion_rechazada(rechazado)

    def tras_mapear_canal(self, resultado, argumentos):
        """Un solo mensaje con lo que se liberó, lo que falta impugnar (con «Impugnar todos») y
        lo que no se pudo leer. Los liberados se programan como un video sin reclamo; los de la
        lista negra preguntan aparte, con su «Eliminar video». Los privados sin fecha de
        publicación también preguntan aparte, con «Programar». Nada se impugna, programa ni
        borra sin el botón."""
        listas = {
            clave: resultado.get(clave) or []
            for clave in ("liberados", "sin_impugnar", "lista_negra", "en_proceso", "fallos", "sin_revisar")
        }
        if "aparcados" not in resultado:
            # Falló o se cortó antes de saber qué videos mirar: no hay nada que contar.
            self.avisar(
                f"❌ No pude revisar el canal: {causa_legible(resultado.get('motivo'))}.\n"
                f"Log: {resultado.get('log')}"
            )
            return
        revisados = sum(len(listas[clave]) for clave in ("liberados", "sin_impugnar", "lista_negra", "en_proceso", "fallos"))
        lineas = [f"🗺 Videos aparcados por un reclamo: {resultado['aparcados']}. Revisados: {revisados}."]
        if listas["liberados"]:
            lineas.append(f"✅ Ya sin reclamos (los publico o programo como uno sin reclamo): {len(listas['liberados'])}")
            lineas += [f"• {video.get('titulo') or video['video_id']}" for video in listas["liberados"]]
        if listas["lista_negra"]:
            lineas.append(f"🚩 Con un reclamante de la lista negra (te pregunto aparte): {len(listas['lista_negra'])}")
        if listas["en_proceso"]:
            lineas.append(f"⏳ Con la impugnación en revisión: {len(listas['en_proceso'])}")
        privados = resultado.get("privados_sin_programar") or []
        if privados:
            lineas.append(f"🔒 Privados sin fecha de publicación (te pregunto aparte por cada uno): {len(privados)}")
        if resultado.get("motivo_privados"):
            lineas.append(f"❌ No pude buscar los privados sin fecha ({causa_legible(resultado['motivo_privados'])}).")
        if listas["fallos"]:
            lineas.append("❌ No pude leer estos (no toqué nada):")
            for fallo in listas["fallos"]:
                lineas.append(
                    f"• {fallo.get('titulo') or fallo['video_id']}: {causa_legible(fallo.get('motivo'))}\n"
                    f"  https://studio.youtube.com/video/{fallo['video_id']}/claims"
                )
        if listas["sin_revisar"]:
            lineas.append(f"⏸ Sin revisar (/mapear_canal sigue con ellos): {len(listas['sin_revisar'])}")
        if resultado.get("motivo"):
            lineas.append(f"❌ No terminé de revisar: {causa_legible(resultado['motivo'])}.\nLog: {resultado.get('log')}")
        sin_impugnar = listas["sin_impugnar"]
        if sin_impugnar:
            lineas.append(f"⚖️ Con reclamos sin impugnar: {len(sin_impugnar)}")
            for video in sin_impugnar:
                lineas.append(
                    f"• \"{video.get('titulo') or video['video_id']}\": {', '.join(video['reclamantes'])}\n"
                    f"  https://studio.youtube.com/video/{video['video_id']}/claims"
                )
            lineas.append(
                "¿Los impugno? Van de a uno, con el motivo \"Licencia\", el texto de licencia y la "
                "firma ya configurados: es una declaración legal a tu nombre por cada video."
            )
            *previas, texto = partir_en_mensajes(lineas)
            self.preguntar(
                "impugnar_todos",
                texto,
                previas=[{"texto": previa, "foto": None, "enviada": False} for previa in previas],
                videos=[{"video_id": v["video_id"], "titulo": v.get("titulo")} for v in sin_impugnar],
                n=len(sin_impugnar),
            )
        else:
            for parte in partir_en_mensajes(lineas):
                self.avisar(parte)
        programando = {valor(a, "--video-id") for a, _ in self.tareas if a[0] == "programar"}
        for liberado in listas["liberados"]:
            # Studio ya lo leyó dos veces sin reclamos: sin la espera ni otra revisión.
            if liberado["video_id"] not in programando:
                self.lanzar_paso("programar", "--video-id", liberado["video_id"], "--reclamo", "no")
        ya_preguntados = {
            p.get("video_id") for p in self.estado["preguntas"].values() if p["tipo"] == "lista_negra"
        }
        for video in listas["lista_negra"]:
            if video["video_id"] not in ya_preguntados:
                self.preguntar_por_lista_negra({**video, "captura_studio": video.get("captura")}, video["video_id"])
        sin_fecha = {
            p.get("video_id") for p in self.estado["preguntas"].values() if p["tipo"] == "privado_sin_programar"
        }
        for video in privados:
            # Uno que ya se está programando (su «Programar» llegó después de leer la lista) no
            # se vuelve a preguntar: otro toque lanzaría un segundo `programar`.
            if video["video_id"] not in sin_fecha and video["video_id"] not in programando:
                self.preguntar_por_privado_sin_programar(video)

    def preguntar_por_privado_sin_programar(self, video):
        """Un video privado y sin fecha de publicación que no espera su `programar`: ofrece
        programarlo o borrarlo. Nunca hace ninguna de las dos solo."""
        video_id = video["video_id"]
        titulo = video.get("titulo") or video_id
        subido = (video.get("subido") or "")[:10]  # YYYY-MM-DD de snippet.publishedAt
        fecha = f"Subido el {subido}.\n" if subido else ""
        self.preguntar(
            "privado_sin_programar",
            f"🔒 \"{titulo}\"\n{fecha}https://studio.youtube.com/video/{video_id}/edit\n\n"
            "Está privado y sin fecha de publicación: así no se publica nunca. ¿Lo programo o lo "
            "elimino de YouTube? Eliminar no se puede deshacer.",
            video_id=video_id,
        )

    def impugnar_siguiente_del_lote(self):
        lote = self.estado["lote_impugnar"]
        if lote and lote["videos"]:
            self.lanzar_paso("impugnar", "--video-id", lote["videos"][0]["video_id"])

    def anotar_en_el_lote(self, resultado):
        """Lo que salió con el video en curso; sigue con el próximo o, al final, avisa una vez."""
        lote = self.estado["lote_impugnar"]
        video = lote["videos"].pop(0)
        fallos = resultado.get("fallos") or []
        if not resultado.get("ok") and not fallos and resultado.get("motivo") != "sin_reclamos_impugnables":
            fallos = [{"motivo": resultado.get("motivo"), "detalle": resultado.get("detalle")}]
        lote["hechos"].append({
            **video, "reclamos": resultado.get("reclamos"), "impugnados": resultado.get("impugnados", 0),
            "motivo": resultado.get("motivo"), "fallos": fallos,
        })
        frena = next((f["motivo"] for f in fallos if f.get("motivo") in FRENAN_EL_LOTE), None)
        if lote["videos"] and not frena:
            self.guardar()
            self.impugnar_siguiente_del_lote()
            return
        self.estado["lote_impugnar"] = None
        self.guardar()
        lineas = [f"⚖️ Terminé el «Impugnar todos». Videos: {len(lote['hechos'])}"]
        lineas += lineas_de_impugnacion(lote["hechos"])
        if frena == "verificacion_de_identidad":
            if lote["videos"]:
                lineas.append(f"⛔ Frené el resto: {causa_legible(frena)}. Quedan {len(lote['videos'])} sin impugnar:")
                lineas += [f"• {v.get('titulo') or v['video_id']}" for v in lote["videos"]]
            ventana = [
                {"video_id": h["video_id"], "titulo": h.get("titulo")} for h in lote["hechos"] if pidio_verificacion(h)
            ]
            self.preguntar_por_ventana(lineas, ventana + lote["videos"])
            return
        if lote["videos"]:
            lineas.append(
                f"⛔ Frené el resto: {causa_legible(frena)}. Quedan {len(lote['videos'])} sin impugnar; "
                "resolvelo en Studio y corré /mapear_canal de nuevo:"
            )
            lineas += [f"• {v.get('titulo') or v['video_id']}" for v in lote["videos"]]
        for parte in partir_en_mensajes(lineas):
            self.avisar(parte)

    def preguntar_por_ventana(self, lineas, videos, foto=None):
        """Studio pidió "Verifica que eres tú": ofrece impugnar esos videos en una ventana visible,
        con una sola verificación. Nada se impugna sin apretar el botón."""
        *previas, texto = partir_en_mensajes(lineas + [INSTRUCCIONES_VENTANA])
        self.preguntar(
            "impugnar_ventana",
            texto,
            foto=foto,
            previas=[{"texto": previa, "foto": None, "enviada": False} for previa in previas],
            videos=[{"video_id": v["video_id"], "titulo": v.get("titulo")} for v in videos],
        )

    def tras_impugnar_con_ventana(self, resultado, argumentos):
        """Un solo informe de lo que salió en la ventana. Si la verificación no se pasó a tiempo,
        vuelve a ofrecer la ventana para lo que quedó."""
        self.estado["ventanas_en_curso"] = [
            v for v in self.estado["ventanas_en_curso"] if v["video_id"] not in argumentos[2::2]
        ]
        self.guardar()
        videos = resultado.get("videos") or []
        motivo = resultado.get("motivo")
        sin_revisar = resultado.get("sin_revisar")
        if sin_revisar is None:
            # Terminó sin decir qué hizo: pudo haber impugnado algo, así que no se ofrece de nuevo.
            lineas = ["❌ La ventana terminó sin decir qué impugnó (se cortó o falló). Revisa en Studio:"]
            lineas += [f"• https://studio.youtube.com/video/{v}/claims" for v in argumentos[2::2]]
            if resultado.get("log"):
                lineas.append(f"Log: {resultado['log']}")
            for parte in partir_en_mensajes(lineas):
                self.avisar(parte)
            return
        if videos:
            lineas = [f"🖥 Terminé de impugnar con ventana. Videos: {len(videos)}"]
            lineas += lineas_de_impugnacion(videos)
        else:
            lineas = [f"❌ No pude impugnar con ventana: {causa_legible(motivo)}."]
        if sin_revisar:
            if videos:
                lineas.append(f"⛔ Frené el resto: {causa_legible(motivo)}. Quedan {len(sin_revisar)} sin impugnar:")
            lineas += [f"• {v.get('titulo') or v['video_id']}" for v in sin_revisar]
        if motivo == "verificacion_de_identidad":
            ventana = [{"video_id": v["video_id"], "titulo": v.get("titulo")} for v in videos if pidio_verificacion(v)]
            ventana += sin_revisar
            self.preguntar_por_ventana(lineas, ventana)
            return
        if not resultado.get("ok") and resultado.get("log"):
            lineas.append(f"Log: {resultado['log']}")
        for parte in partir_en_mensajes(lineas):
            self.avisar(parte)

    def preguntar_por_impugnacion_rechazada(self, rechazado):
        """La impugnación terminó y el video sigue con reclamo: ofrece borrarlo. Nunca lo borra solo."""
        video_id = rechazado["video_id"]
        titulo = rechazado.get("titulo") or video_id
        reclamos = "".join(f"• {r['reclamo']}: {r['estado']}\n" for r in rechazado.get("reclamos") or [])
        self.preguntar(
            "impugnacion_rechazada",
            f"❌ La impugnación de \"{titulo}\" terminó y el video sigue con reclamo:\n{reclamos}"
            f"https://studio.youtube.com/video/{video_id}/claims\n\n"
            "Sigue programado a dos años y sin ingresos. ¿Lo elimino de YouTube? No se puede deshacer.",
            foto=rechazado.get("captura"),
            video_id=video_id,
        )

    def tras_eliminar_video(self, resultado, argumentos):
        video_id = valor(argumentos, "--video-id")
        titulo = self.titulos_por_borrar.pop(video_id, None) or resultado.get("titulo") or video_id
        if resultado.get("ok"):
            self.avisar(f"🗑 Borré el video \"{titulo}\" de YouTube.")
            return
        if resultado.get("motivo") == "no_existe":
            # Ya lo habían borrado (a mano, o un intento cuya respuesta se perdió).
            self.avisar(f"ℹ️ El video {video_id} ya no está en YouTube: ya estaba borrado.")
            return
        if resultado.get("motivo") == "no_encontrado":
            # videos.delete respondió 404: pudo no existir ya, así que no se afirma que sigue.
            self.avisar(
                f"❓ YouTube no encuentra el video {video_id}: puede que ya estuviera borrado. "
                f"Mira en Studio si sigue:\nhttps://studio.youtube.com/video/{video_id}/edit"
            )
            return
        self.avisar(
            f"❌ No pude borrar el video {video_id} ({resultado.get('motivo')}). Sigue en YouTube; "
            f"se puede borrar a mano en Studio:\nhttps://studio.youtube.com/video/{video_id}/edit"
        )

    # -- Telegram -----------------------------------------------------------

    def avisar(self, texto, foto=None):
        try:
            self.telegram.mandar(texto, foto=foto)
        except ERRORES_TELEGRAM as exc:
            log.warning("No se pudo mandar el aviso (%s): %s", exc, texto)

    def avisar_con_reintento(self, texto):
        """Un aviso cuyo resultado ya quedó anotado en disco: se guarda antes de mandarlo y solo
        sale de la lista cuando Telegram lo recibe, así que un rechazo no lo pierde."""
        self.estado["avisos_pendientes"].append({"texto": texto, "intentos": 0})
        self.guardar()
        self.enviar_avisos_pendientes()

    def enviar_avisos_pendientes(self):
        """Manda, en orden, los avisos que Telegram todavía no recibió. Con Telegram sin responder
        no cuenta el intento (el aviso espera a que vuelva); con Telegram respondiendo, un aviso
        que lo rechaza INTENTOS_AVISO veces se descarta."""
        pendientes = self.estado["avisos_pendientes"]
        while pendientes:
            aviso = pendientes[0]
            try:
                self.telegram.mandar(aviso["texto"])
            except ERRORES_TELEGRAM as exc:
                if self.fallos_telegram:
                    return
                aviso["intentos"] += 1
                if aviso["intentos"] < INTENTOS_AVISO:
                    log.warning("Telegram rechazó un aviso (intento %d); reintento: %s", aviso["intentos"], exc)
                    self.guardar()
                    return
                log.warning("Descarto un aviso que Telegram rechazó %d veces (%s): %s", INTENTOS_AVISO, exc, aviso["texto"])
            pendientes.pop(0)
            self.guardar()

    def avisar_una_vez(self, clave, texto):
        if clave not in self.avisos:
            self.avisos.add(clave)
            self.avisar(texto)

    def preguntar(self, tipo, texto, foto=None, **datos):
        qid = uuid.uuid4().hex[:8]
        self.estado["preguntas"][qid] = {
            "tipo": tipo, "texto": texto, "foto": foto, "message_id": None, **datos
        }
        self.guardar()
        self.enviar_preguntas()

    def enviar_preguntas(self):
        """Manda las preguntas que todavía no llegaron (por ejemplo, sin red)."""
        for qid, pregunta in self.estado["preguntas"].items():
            if pregunta["message_id"] is not None:
                continue
            # {n}: lo que cuenta la pregunta (los videos de «Impugnar todos») o los álbumes de la lista.
            n = str(pregunta.get("n", len(self.estado["lista"])))
            botones = [
                [(etiqueta.replace("{n}", n), f"{accion}:{qid}") for etiqueta, accion in fila]
                for fila in BOTONES[pregunta["tipo"]]
            ]
            try:
                # Las fotos previas (la búsqueda en YouTube) van antes, sin botones.
                for previa in pregunta.get("previas", []):
                    if not previa.get("enviada"):
                        self.telegram.mandar(previa["texto"], foto=previa["foto"])
                        previa["enviada"] = True
                        self.guardar()
                pregunta["message_id"] = self.telegram.mandar(
                    pregunta["texto"], botones=botones, foto=pregunta["foto"]
                )
            except ERRORES_TELEGRAM as exc:
                # Con Telegram caído, atender_telegram ya avisó: no se repite cada ciclo.
                if not self.fallos_telegram:
                    log.warning("No se pudo mandar la pregunta; reintento en el próximo ciclo: %s", exc)
                return
            self.guardar()

    def espera_de_telegram(self):
        """Segundos que espera mensajes: la corta solo mientras algún paso se lanzó hace menos de ESPERA_CORTA_DURANTE_S."""
        ahora = self.reloj()
        inicios = (self.inicios.get(proceso) for _, proceso in self.tareas)
        recientes = (inicio is not None and ahora - inicio < ESPERA_CORTA_DURANTE_S for inicio in inicios)
        return ESPERA_TELEGRAM_CON_PASOS_S if any(recientes) else ESPERA_TELEGRAM_S

    def atender_telegram(self):
        try:
            espera = self.espera_de_telegram()
            actualizaciones = self.telegram.actualizaciones(self.estado["offset"], espera)
        except ERRORES_TELEGRAM as exc:
            self.fallo_telegram(exc)
            # 5 s, 10 s, 20 s... hasta PAUSA_TELEGRAM_MAX_S; el exponente se acota para no crecer sin fin.
            pausa = self.pausa_error_s * 2 ** min(self.fallos_telegram - 1, 10)
            time.sleep(min(pausa, PAUSA_TELEGRAM_MAX_S))
            return
        self.telegram_responde()
        for actualizacion in actualizaciones:
            # Se guarda antes de atender: un botón nunca se procesa dos veces.
            self.estado["offset"] = actualizacion["update_id"] + 1
            self.guardar()
            if "callback_query" in actualizacion:
                self.atender_boton(actualizacion["callback_query"])
            elif "message" in actualizacion:
                self.atender_mensaje(actualizacion["message"])

    def fallo_telegram(self, exc):
        """Avisa solo el primer fallo de una caída; los siguientes no llenan el log."""
        if not self.fallos_telegram:
            self.telegram_caido_desde = self.reloj()
            log.warning("Telegram no responde; sigo intentando con esperas cada vez más largas: %s", exc)
        self.fallos_telegram += 1

    def telegram_responde(self):
        if not self.fallos_telegram:
            return
        log.info(
            "Telegram responde de nuevo (%d fallos seguidos, %d s sin respuesta)",
            self.fallos_telegram,
            self.reloj() - self.telegram_caido_desde,
        )
        self.fallos_telegram = 0
        self.telegram_caido_desde = None

    def atender_boton(self, consulta):
        if str(consulta.get("from", {}).get("id")) != self.telegram.chat_id:
            log.warning("Botón de un usuario no autorizado: %s", consulta.get("from"))
            self.responder_boton(consulta, "No autorizado.")
            return
        accion, _, qid = (consulta.get("data") or "").partition(":")
        pregunta = self.estado["preguntas"].get(qid)
        if not pregunta or accion not in acciones(pregunta["tipo"]):
            self.responder_boton(consulta, "Esa pregunta ya no está vigente.")
            return
        del self.estado["preguntas"][qid]
        self.guardar()
        self.responder_boton(consulta, AVISO_BOTON[accion])
        try:
            self.telegram.quitar_botones(pregunta["message_id"])
        except ERRORES_TELEGRAM as exc:
            log.warning("No se pudieron quitar los botones: %s", exc)
        getattr(self, f"respuesta_{pregunta['tipo']}")(accion, pregunta)

    def atender_mensaje(self, mensaje):
        """Lo que se escribe en el chat: /aleatorio, /crear_lista y /mapear_canal; lo demás se ignora."""
        if str(mensaje.get("from", {}).get("id")) != self.telegram.chat_id:
            log.warning("Mensaje de un usuario no autorizado: %s", mensaje.get("from"))
            return
        palabras = (mensaje.get("text") or "").split()
        # En un grupo, Telegram manda el comando como /aleatorio@NombreDelBot.
        comando = palabras[0].split("@")[0] if palabras else ""
        if comando == "/aleatorio":
            self.estado["aleatorio"] = not self.estado["aleatorio"]
            self.guardar()
            self.avisar("🔀 Aleatorio activado" if self.estado["aleatorio"] else "Aleatorio desactivado")
        # El menú de Telegram no acepta guiones: /crear_lista. Escrito con guion también vale.
        elif comando in ("/crear_lista", "/crear-lista"):
            self.crear_lista()
        elif comando in ("/mapear_canal", "/mapear-canal"):
            self.mapear_canal()

    def mapear_canal(self):
        if any(argumentos[0] == "mapear_canal" for argumentos, _ in self.tareas):
            self.avisar("🗺 Ya estoy revisando el canal; aviso cuando termine.")
            return
        self.avisar("🗺 Reviso en Studio los videos aparcados por un reclamo. Solo leo; aviso cuando termine.")
        self.lanzar_paso("mapear_canal")

    def crear_lista(self):
        if self.estado["modo_lista"]:
            # No es un interruptor: escribirlo otra vez no tira lo ya elegido.
            self.avisar(
                f"📝 Ya estás armando una lista: {cantidad_de_albumes(len(self.estado['lista']))}. "
                "Tocá ▶️ en la pregunta para renderizarla."
            )
            return
        self.estado["modo_lista"] = True
        self.guardar()
        self.avisar(
            "📝 Modo lista: lo que apruebes con ➕ queda guardado y no se renderiza. "
            "Cuando quieras, tocá ▶️ y renderizo y subo toda la lista sin preguntarte."
        )
        # La pregunta que ya estaba abierta vuelve con los botones de la lista.
        for qid, pregunta in list(self.estado["preguntas"].items()):
            if pregunta["tipo"] != "renderizar":
                continue
            del self.estado["preguntas"][qid]
            self.guardar()
            if pregunta["message_id"] is not None:
                try:
                    self.telegram.quitar_botones(pregunta["message_id"])
                except ERRORES_TELEGRAM as exc:
                    log.warning("No se pudieron quitar los botones: %s", exc)
            self.preguntar_por_album(
                pregunta.get("album") or Path(pregunta["carpeta"]).name,
                pregunta["carpeta"],
                pregunta["foto"],
                pregunta.get("previas", []),
                pregunta.get("enlace", ""),
                pregunta.get("descargas"),
            )

    def preguntar_por_album(self, album, carpeta, foto, previas, enlace, descargas=None):
        """La pregunta de antes del render; en modo lista, con los botones de la lista.

        Un álbum del turno popular de `buscar` lleva `descargas` (las de su banda en metal-tracker):
        la pregunta las muestra en una línea y las guarda, para volver a armarla igual con
        /crear_lista o al terminar la lista. Sin ellas, la pregunta es la de siempre.
        """
        if self.estado["modo_lista"]:
            tipo, cierre = "lista", "Si no, lo sumo a la lista."
        else:
            tipo, cierre = "renderizar", "Si no, lo renderizo y lo subo."
        popular, datos = "", {}
        if descargas_validas(descargas):
            popular, datos = f"\n{linea_popular(descargas)}", {"descargas": descargas}
        self.preguntar(
            tipo,
            f"{album}{popular}{enlace}\n\n¿Ya está publicado? {cierre}",
            foto=foto,
            carpeta=carpeta,
            previas=previas,
            album=album,
            enlace=enlace,
            **datos,
        )

    def preguntar_por_estreno(self, resultado, previas, enlace):
        """La pregunta de un estreno de metal-tracker: la portada, sus datos y ⬇️ Descargar / ⏭️ Saltar."""
        lanzamiento = resultado.get("lanzamiento") or {}
        lineas = [f"🆕 {resultado['album']}", "Estreno de metal-tracker"]
        for emoji, etiqueta, clave in (
            ("🎸", "Estilo", "estilo"), ("🌍", "País", "pais"), ("💿", "Formato", "formato"),
            ("📦", "Tamaño", "tamano"),
        ):
            if lanzamiento.get(clave):
                lineas.append(f"{emoji} {etiqueta}: {lanzamiento[clave]}")
        if descargas_validas(lanzamiento.get("descargas")):
            lineas.append(f"⬇️ Descargas: {lanzamiento['descargas']:,}".replace(",", "."))
        if lanzamiento.get("url"):
            lineas.append(f"🔗 {lanzamiento['url']}")
        if self.estado["modo_lista"]:
            cierre = "¿Lo descargo? Si lo bajo, lo sumo a la lista."
        else:
            cierre = "¿Lo descargo? Si lo bajo, lo renderizo y lo subo sin volver a preguntar."
        texto = "\n".join(lineas) + f"{enlace}\n\n{cierre}"
        self.preguntar(
            "metal_tracker",
            texto,
            foto=resultado.get("portada"),
            previas=previas,
            album=resultado["album"],
            id_metal_tracker=resultado["id_metal_tracker"],
        )

    def preguntar_despues_de_lista(self):
        """Cuando la lista terminó, pregunta por el álbum que estaba en pantalla al tocar ▶️."""
        pendiente = self.estado["despues_de_lista"]
        if not pendiente:
            return False
        self.estado["despues_de_lista"] = None
        self.guardar()
        if not Path(pendiente["carpeta"]).is_dir():
            return False
        self.preguntar_por_album(
            pendiente["album"],
            pendiente["carpeta"],
            pendiente["foto"],
            pendiente["previas"],
            pendiente["enlace"],
            pendiente.get("descargas"),
        )
        return True

    def responder_boton(self, consulta, texto):
        try:
            self.telegram.responder_boton(consulta.get("id"), texto)
        except ERRORES_TELEGRAM as exc:
            log.warning("No se pudo responder el botón: %s", exc)

    def respuesta_renderizar(self, accion, pregunta):
        if accion == "eliminar":
            self.lanzar_paso("eliminar", "--carpeta", pregunta["carpeta"])
            return
        if accion == "censurar":
            self.mandar_a_censura(pregunta)
            return
        self.aceptar_album(pregunta["carpeta"])

    def aceptar_album(self, carpeta):
        """El álbum se renderiza y se sube sin volver a preguntar: lo aprobado con «Renderizar y subir»
        y lo que acaba de bajarse de metal-tracker."""
        nombre = Path(carpeta).name
        self.estado["aceptados"].append(nombre)
        self.guardar()
        # Con un análisis de portada o una narración en marcha, avanzar_album lo renderiza cuando termine.
        if not self.gpu_ocupada():
            self.lanzar_paso("renderizar", "--carpeta", nombre)

    def mandar_a_censura(self, pregunta):
        """🔞: el álbum se aparta en Censura/ y la pregunta siguiente sale sin esperar al análisis."""
        self.estado["censura"][Path(pregunta["carpeta"]).name] = {
            "paso": "a_censura", "carpeta": pregunta["carpeta"], "intento": 1,
        }
        self.guardar()
        self.lanzar_paso("a_censura", "--carpeta", pregunta["carpeta"])

    def respuesta_metal_tracker(self, accion, pregunta):
        id_lanzamiento, album = pregunta["id_metal_tracker"], pregunta["album"]
        if accion == "saltar":
            self.lanzar_paso("saltar_metal_tracker", f"--id={id_lanzamiento}")
            return
        self.estado["descargando_metal_tracker"] = {"id": id_lanzamiento, "album": album}
        self.guardar()
        self.lanzar_paso("descargar_metal_tracker", f"--id={id_lanzamiento}")
        despues = "lo sumo a la lista" if self.estado["modo_lista"] else "sigo con el render"
        self.avisar(f"⬇️ Descargando {album} de metal-tracker; te aviso si falla y, si sale bien, {despues}.")

    def respuesta_censura(self, accion, pregunta):
        self.seguir_con_la_censura(accion, pregunta, pregunta["intento"] + 1)

    def respuesta_censura_fallida(self, accion, pregunta):
        # Un intento que falló no cuenta: se repite el mismo.
        self.seguir_con_la_censura(accion, pregunta, pregunta["intento"])

    respuesta_censura_reintentar = respuesta_censura_fallida

    def seguir_con_la_censura(self, accion, pregunta, intento):
        entrada = self.estado["censura"].setdefault(
            pregunta["album"], {"carpeta": pregunta["carpeta"], "intento": pregunta["intento"]}
        )
        if accion == "volver_a_analizar":
            entrada.update(paso="censurar", intento=intento)
            self.guardar()
            self.revisar_censura()
            return
        paso = "aceptar_censura" if accion == "aceptar" else "eliminar"
        entrada["paso"] = paso
        self.guardar()
        self.lanzar_paso(paso, "--carpeta", entrada["carpeta"])

    def respuesta_lista(self, accion, pregunta):
        if accion == "eliminar":
            self.lanzar_paso("eliminar", "--carpeta", pregunta["carpeta"])
        elif accion == "censurar":
            self.mandar_a_censura(pregunta)
        elif accion == "a_la_lista":
            self.estado["lista"].append(Path(pregunta["carpeta"]).name)
            self.guardar()
        else:
            self.renderizar_lista(pregunta)

    def respuesta_fin_lista(self, accion, pregunta):
        self.renderizar_lista(None)

    def renderizar_lista(self, en_pantalla):
        """▶️: la lista pasa a aceptados, que se renderizan y se suben sin preguntar."""
        lista = self.estado["lista"]
        self.estado["aceptados"].extend(n for n in lista if n not in self.estado["aceptados"])
        self.estado["lista"] = []
        self.estado["modo_lista"] = False
        if en_pantalla:
            # Si la lista tarda, la búsqueda vuelve a llegar con la pregunta.
            previas = [{**p, "enviada": False} for p in en_pantalla.get("previas", [])] if lista else []
            self.estado["despues_de_lista"] = {
                "album": en_pantalla.get("album") or Path(en_pantalla["carpeta"]).name,
                "carpeta": en_pantalla["carpeta"],
                "foto": en_pantalla["foto"],
                "previas": previas,
                "enlace": en_pantalla.get("enlace", ""),
            }
            if descargas_validas(en_pantalla.get("descargas")):
                self.estado["despues_de_lista"]["descargas"] = en_pantalla["descargas"]
        self.guardar()
        if lista:
            self.avisar(
                f"▶️ Renderizo y subo {cantidad_de_albumes(len(lista))} de la lista. "
                "Solo te pregunto si un chequeo falla."
            )
        else:
            self.avisar("La lista estaba vacía; vuelvo a preguntar de a uno.")

    def respuesta_subir(self, accion, pregunta):
        if accion in ("subir", "eliminar"):
            self.lanzar_paso(accion, "--carpeta", pregunta["carpeta"])
            return
        album = Path(pregunta["carpeta"]).name
        self.estado["rechazados"].append(album)
        self.guardar()
        self.avisar(f"👌 No subo {album}. Quedó en Renderizando/; sigo con el próximo.")

    def respuesta_reclamo(self, accion, pregunta):
        self.lanzar_paso("programar", "--video-id", pregunta["video_id"], "--reclamo", accion)

    def respuesta_lista_negra(self, accion, pregunta):
        if accion == "eliminar_video":
            self.lanzar_paso("eliminar_video", "--video-id", pregunta["video_id"])
        # Conservar: la pregunta ya se cerró y el video queda como está.

    def respuesta_impugnar(self, accion, pregunta):
        if accion == "impugnar":
            self.lanzar_paso("impugnar", "--video-id", pregunta["video_id"])
        elif accion == "eliminar_video":
            self.lanzar_paso("eliminar_video", "--video-id", pregunta["video_id"])

    def respuesta_impugnar_todos(self, accion, pregunta):
        """Suma al lote los videos que no tiene (ni por hacer ni hechos); si no había uno en
        curso, empieza por el primero."""
        lote = self.estado["lote_impugnar"]
        if lote is None:
            lote = self.estado["lote_impugnar"] = {"videos": [], "hechos": []}
        en_el_lote = {video["video_id"] for video in lote["videos"] + lote["hechos"]}
        nuevos = [video for video in pregunta["videos"] if video["video_id"] not in en_el_lote]
        en_curso = bool(lote["videos"])
        lote["videos"] += nuevos
        self.guardar()
        if not en_curso:
            self.impugnar_siguiente_del_lote()

    def respuesta_impugnar_ventana(self, accion, pregunta):
        # Un video que ya está en el lote de «Impugnar todos» o en otra ventana en curso no se
        # vuelve a correr: Studio lo atendería de nuevo, uno detrás del otro, por el candado.
        en_curso = {video["video_id"] for video in (self.estado["lote_impugnar"] or {}).get("videos", [])}
        for argumentos, _ in self.tareas:
            if argumentos[0] == "impugnar_con_ventana":
                en_curso.update(argumentos[2::2])
        videos = [video for video in pregunta["videos"] if video["video_id"] not in en_curso]
        if not videos:
            self.avisar("ℹ️ Esos videos ya se están impugnando (en «Impugnar todos» o en otra ventana): no abro otra.")
            return
        self.estado["ventanas_en_curso"] += [
            {"video_id": video["video_id"], "titulo": video.get("titulo")} for video in videos
        ]
        self.guardar()
        argumentos = ["impugnar_con_ventana"]
        for video in videos:
            argumentos += ["--video-id", video["video_id"]]
        self.lanzar_paso(*argumentos)

    def respuesta_copia_retirada(self, accion, pregunta):
        if accion == "eliminar_video":
            if pregunta.get("titulo"):
                self.titulos_por_borrar[pregunta["video_id"]] = pregunta["titulo"]
            # La API no lista un video retirado por copia: se borra sin la comprobación de siempre.
            self.lanzar_paso("eliminar_video", "--video-id", pregunta["video_id"], "--retirado")

    def respuesta_privado_sin_programar(self, accion, pregunta):
        if accion == "programar":
            # El mismo comando que recibe un video recién subido: margen, reclamos, monetización.
            self.lanzar_paso("programar", "--video-id", pregunta["video_id"], "--esperar")
        elif accion == "eliminar_video":
            self.lanzar_paso("eliminar_video", "--video-id", pregunta["video_id"])
        # Conservar: la pregunta ya se cerró y el video queda como está.

    def respuesta_impugnacion_rechazada(self, accion, pregunta):
        if accion == "eliminar_video":
            self.lanzar_paso("eliminar_video", "--video-id", pregunta["video_id"])
        # Conservar: la pregunta ya se cerró y el video queda como está.

    def respuesta_reprogramar(self, accion, pregunta):
        self.fallos_programar.pop(pregunta["video_id"], None)
        self.lanzar_paso(*pregunta["argumentos"])

    def respuesta_reintentar(self, accion, pregunta):
        """Sacar la pregunta alcanza: el próximo ciclo vuelve a renderizar."""

    def respuesta_deshacer(self, accion, pregunta):
        self.lanzar_paso("restaurar", "--papelera", pregunta["papelera"])

    def respuesta_original(self, accion, pregunta):
        archivo = pregunta["archivo"]
        if accion == "descartar_original":
            # Para siempre: se pasa a `siguiente_original` en cada búsqueda, también tras un reinicio.
            if archivo not in self.estado["originales_descartados"]:
                self.estado["originales_descartados"].append(archivo)
            self.guardar()
            return
        self.estado["original"] = {
            "archivo": archivo, "titulo": pregunta["titulo"], "paso": "subir", "video_id": None,
        }
        self.guardar()
        self.avanzar_original()


def main():
    os.chdir(PROJECT_ROOT)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pa.uploader_real().cargar_env()
    token = os.environ.get("PUBLICAR_TELEGRAM_TOKEN", "").strip()
    chat_id = os.environ.get("PUBLICAR_TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        log.error("Faltan PUBLICAR_TELEGRAM_TOKEN o PUBLICAR_TELEGRAM_CHAT_ID en .env")
        return SIN_CONFIGURACION
    telegram = Telegram(token, chat_id)
    try:
        telegram.registrar_comandos()
    except ERRORES_TELEGRAM as exc:
        # Sin el menú, /aleatorio igual funciona escrito a mano.
        log.warning("No se pudo registrar el menú de comandos: %s", exc)
    servicio = Servicio(telegram, Proceso)
    servicio.iniciar()
    log.info("Servicio en marcha")
    while True:
        servicio.paso()


if __name__ == "__main__":
    sys.exit(main())
