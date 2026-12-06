"""
Configuración centralizada para el proyecto de edición automatizada
"""

import os
from pathlib import Path

# ============================================================================
# RUTAS PRINCIPALES DEL PROYECTO
# ============================================================================

# Directorio raíz donde está montado el disco externo
DEFAULT_BASE_DIR = Path("/mnt/Entretenimiento/01_edicion_automatizada")
# Opcional: usar un base_dir rápido (NVMe) con variables de entorno
FAST_BASE_DIR = os.environ.get("FAST_BASE_DIR")
USE_FAST_BASE = os.environ.get("USE_FAST_BASE", "0") == "1"

BASE_DIR = Path(FAST_BASE_DIR) if USE_FAST_BASE and FAST_BASE_DIR else DEFAULT_BASE_DIR

# Pipeline de procesamiento
DIR_LIMPIEZA = BASE_DIR / "01_limpieza_de_impurezas"
DIR_JUNTAR_AUDIOS = BASE_DIR / "02_juntar_audios"
DIR_AUDIO_SCRIPTS = (
    BASE_DIR / "01_limpieza_de_impurezas"
)  # Carpeta fuente para renderizado
DIR_UPLOAD = BASE_DIR / "upload_video"
#DIR_UPLOAD = Path("/mnt/DiscoLocal")
# Los álbumes renderizados esperan la subida en el SSD (ext4): escribir el
# video de ~17 GB en el disco NTFS casi lleno tardaba horas por álbum.
RENDER_SSD_DIR = Path("/mnt/Render")
DIR_RENDERIZANDO = RENDER_SSD_DIR / "Renderizando"
DIR_VERIFICACION = BASE_DIR / "verificacion"

# Directorio temporal para renderizado rápido
# Opciones: RAM (tmpfs) > SSD NVMe > HDD
# Con 64GB RAM, usar ramdisk es ~7x más rápido que NVMe
# Lo que no entra en el ramdisk va al SSD, junto a Renderizando/: en el disco del
# sistema los temporales de los álbumes largos lo llenaban, y en el mismo disco el
# video llega a Renderizando/ sin copiarse.
SSD_TEMP_DIR = RENDER_SSD_DIR / "temp_render"
# Videos terminados que no se pudieron mover a Renderizando/; la limpieza no los toca.
CARPETA_RESCATE_RENDER = "_rescate"
# Donde el mux escribe el video final cuando el álbum se renderiza en el ramdisk: en el SSD, junto
# a Renderizando/, para que llegar a la cola sea un rename y no se vea un video a medias.
CARPETA_MUX_RENDER = "_mux"
USE_SSD_TEMP = True  # Copiar a almacenamiento rápido antes de renderizar

# Ramdisk (tmpfs) - Máxima velocidad de I/O
# El script monta/desmonta automáticamente si USE_RAMDISK=True
USE_RAMDISK = True  # Usar RAM en lugar de SSD (requiere sudo sin password para mount)
# Tamaño del ramdisk en GB. La RAM guarda solo el video sin audio (45 Mbps, ~5,7 MB/s) más un
# 15% de holgura, porque el mux escribe el video final directo en el SSD: entran álbumes de hasta
# ~50 min (antes, con 2,4x el video, ~24 min). Los más largos usan el SSD.
RAMDISK_SIZE_GB = 20
RAMDISK_PATH = Path("/mnt/ramdisk_render")  # Punto de montaje del tmpfs
# Memoria que el render deja libre además de lo que usa: el álbum va a la RAM solo si cabe en
# MemAvailable menos este margen. Con la swap en zram (swappiness 150) un tmpfs que la rebasa se
# va a swap y el video no se comprime; el margen cubre también las copias del álbum que sigue.
RAM_MARGEN_LIBRE_GB = 8

# Staging por lotes en NVMe (desactivado - usamos RAM directamente)
# Con ramdisk habilitado, el staging en NVMe es redundante.
STAGING_ENABLED = False  # Desactivado: flujo directo HDD → RAM → HDD
STAGING_FAST_BASE_DIR = Path("/var/tmp/01_edicion_automatizada")
STAGING_BATCH_SIZE = 150
STAGING_SHUFFLE = True

# Directorios auxiliares
DIR_VOLVER_A_BUSCAR = BASE_DIR / "03_volver_a_buscar"
DIR_REGRESAR_AUDIO = BASE_DIR / "04_regresar_audio_scripts"
DIR_NO_TIENEN_CARPETAS = BASE_DIR / "no_tienen_carpetas"
DIR_NO_TIENEN_PORTADA = BASE_DIR / "no_tienen_portada"
DIR_NO_TIENEN_DESCRIPCION = BASE_DIR / "no_tienen_descripcion"
DIR_YA = BASE_DIR / "Ya"
DIR_YA_SUBIDOS = BASE_DIR / "Ya subidos"
# Álbumes que el servicio apartó sin renderizar porque ya están en el registro de publicados.
DIR_YA_PUBLICADOS = BASE_DIR / "Ya publicados"
# Álbumes que `buscar` apartó sin ofrecerlos porque ya están completos en YouTube (título con "Full Album" o
# un video de casi su duración). Se apartan, no se borran.
DIR_YA_EN_YOUTUBE = BASE_DIR / "Ya en YouTube"
# Álbumes que el servicio apartó sin renderizar porque su banda está en lista_negra_bandas.txt.
DIR_LISTA_NEGRA_BANDAS = BASE_DIR / "Lista negra"
DIR_RARO = BASE_DIR / "raro"
DIR_NEED_CENSURED = BASE_DIR / "need_censured"
DIR_CORREGIR_EDICION = BASE_DIR / "corregir_edicion"
DIR_BANDAS_SUBIDAS = BASE_DIR / "bandas_que_supuestamente_ya_se_subieron"
DIR_ERROR404 = BASE_DIR / "Error404"
DIR_METAL_TRACKER = BASE_DIR / "metal-tracker"
DIR_ALBUM = BASE_DIR / "Album"
DIR_EP = BASE_DIR / "EP"
# De dónde toma álbumes el servicio de publicación, en este orden. El
# render mueve el álbum al SSD y se borra después de publicarlo.
DIRS_ORIGEN_RENDER = (DIR_AUDIO_SCRIPTS, DIR_ALBUM, DIR_EP)
# Álbumes que el usuario mandó a censurar con el botón «🔞 Censurar»: esperan ahí el análisis de
# la portada y su aprobación. No es un origen de render: `buscar` no la mira.
DIR_CENSURA = BASE_DIR / "Censura"
# Los videos propios que el servicio ofrece subir por Telegram (no son álbumes ni pasan por el
# render). Cada canción de DIR_LYRIC_VIDEOS tiene su video final en `<slug>/out/<slug>.mp4` y su
# título y descripción en `<slug>/work/youtube-description.txt`; DIR_LETRAS_VIEJAS tiene los
# `* (Letra).mp4` sueltos. Los conciertos (`Videos/Conciertos`, arsenal-media) no se ofrecen: no
# tienen que ver con el canal. La papelera de cada raíz es `Papelera/` al lado de ella.
DIR_LYRIC_VIDEOS = Path.home() / "lyric-videos" / "songs"
DIR_LETRAS_VIEJAS = Path.home() / "Downloads" / "DIsco Duro de 500GB" / "Daniel Banariba"
# El modelo de visión (Ollama, local) que dice dónde tapar la portada de un álbum.
MODELO_CENSURA = "qwen3.6:27b"
# La VRAM libre mínima para cargar MODELO_CENSURA. Medido el 2026-12-05 con el servicio detenido y otro
# programa ocupando la VRAM: con 17 531 MiB libres el modelo entra entero (15 473 MiB); con 16 925, 91 %
# en la GPU y cada pregunta 1,7 veces más lenta; con 15 410, 83 % y 3,5 veces más lenta. En los tres la
# computadora respondía igual (la latencia del sistema no cambió). Con menos libre, `censurar` espera.
# Antes eran 18 400 y el modelo entero: el análisis esperaba aunque faltaran 200 MiB («es increible que
# por poco no quiera trabajr, no importa que la compu vaya un poco lenta»).
VRAM_LIBRE_CENSURA_MIB = 15_400
# La parte del modelo que tiene que quedar en la GPU después de cargarlo (83 % medido arriba).
FRACCION_GPU_CENSURA = 0.8
# Con la GPU trabajando en promedio a USO_GPU_CENSURA_PCT o más, o con un pico de PICO_GPU_CENSURA_PCT o
# más, en diez lecturas, `censurar` espera: es otro programa que calcula (un render de Blender, un juego).
# El 2026-12-05, al lado de un render de Blender, el modelo trababa la computadora. El promedio frena una
# carga pareja; el pico, un render en una pausa (0, 0, 0, 100, 100 promedia 40 %). El escritorio con un
# video 4K en bucle y el navegador promedió 23 % con un pico de 47 % en 40 lecturas.
USO_GPU_CENSURA_PCT = 50
PICO_GPU_CENSURA_PCT = 80
# Con un proceso de CUDA reteniendo esta VRAM o más, `censurar` también espera: en las pausas de un render
# de Cycles la GPU queda casi quieta, pero el render sigue ahí. El de Blender del 2026-12-05 retenía unos
# 2 900 MiB; el programa más grande del escritorio, Brave, 1 162. nvidia-smi solo lista los procesos de
# cómputo: un render solo gráfico (EEVEE) o un juego lo frena el uso de la GPU.
VRAM_PROGRAMA_PESADO_MIB = 2048
# Cada caja crece esta fracción de su ancho a cada lado y de su alto arriba y abajo. Las cajas ya
# vienen ajustadas por la confirmación sobre un recorte (2026-12-04, «esta vez que sea más preciso»),
# y con 0.5 el negro cubría media portada. El cadáver fotografiado no lleva margen.
MARGEN_CENSURA = 0.15
# Pero nunca crece más que esta fracción del lado corto de la portada a cada lado: una caja grande
# (las vísceras de un torso) que crecía al doble tapaba el logo y el título (2026-12-04).
MARGEN_CENSURA_TOPE = 0.02
# Ningún video sin reclamo sale público antes de este día (medianoche, hora local): `programar`
# lo programa desde ahí. None quita la veda; pasado ese día no cambia nada. Se puso el 2026-11-16
# (strike por desnudos y otro por derechos de autor) y se quitó el 2026-11-30: YouTube suspendió
# ese canal y el servicio pasó a uno nuevo, sin strikes.
NO_PUBLICAR_ANTES = None
# Si `programar` abre Studio para activar los anuncios de cada video sin reclamo. Apagado desde el
# 2026-11-30: el canal nuevo no está en el Programa de Socios (la API da
# isChannelMonetizationEnabled=False), así que el paso fallaba siempre, demoraba cada publicación
# y mandaba un aviso por video. Encenderlo cuando YouTube acepte el canal.
ACTIVAR_MONETIZACION = False

# ============================================================================
# ARCHIVOS DEL PROYECTO
# ============================================================================

PROJECT_ROOT = Path(__file__).parent
# Descargas en metal-tracker de cada banda de la cola (`python -m senales metal-tracker bandas`).
# `buscar` las usa para alternar: un álbum de la banda más bajada, otro en el orden de siempre.
RUTA_POPULARIDAD_BANDAS = PROJECT_ROOT / "data" / "senales" / "popularidad_bandas.json"

# Estrenos de metal-tracker que el servicio ofrece en su tercer turno y descarga con el botón
# «⬇️ Descargar» (2026-12-04: «quiero empezar ya a descargar en metal traker»). Los ids ya
# ofrecidos, saltados o descargados quedan anotados para no volver a ofrecerlos.
METAL_TRACKER_OFRECIDOS = PROJECT_ROOT / "data" / "agente" / "metal_tracker_ofrecidos.json"
# El qBittorrent del usuario (contenedor `qbittorrent` de servarr): su Web API responde sin
# login desde esta máquina. Ve `/mnt/Entretenimiento` como `/data`.
QBITTORRENT_URL = "http://localhost:8090"
QBITTORRENT_CATEGORIA = "metal-tracker"
QBITTORRENT_RUTA_HOST = Path("/mnt/Entretenimiento")
QBITTORRENT_RUTA_CONTENEDOR = "/data"
INTRO_VIDEO = PROJECT_ROOT / "content" / "0000000000000000.mp4"
PLAYWRIGHT_PROFILE_DIR = PROJECT_ROOT / ".playwright_profile"
PLAYWRIGHT_SELECTORS_DIR = PROJECT_ROOT / "selectores"

# ============================================================================
# CONFIGURACIÓN DE RENDERIZADO
# ============================================================================

# FFmpeg render settings
VIDEO_WIDTH = 3840
VIDEO_HEIGHT = 2160
FPS = 24
INTRO_DURATION = 7.0  # Segundos del video de intro

# Multiprocessing
# i9-9900K tiene 16 threads - los filtros VHS son CPU-bound
# RTX 3090 Ti puede manejar 3-5 streams NVENC simultáneos
# Configuración óptima: 4 renders paralelos (4 threads por render ≈ 16 total)
MAX_PARALLEL_RENDERS = 1  # 4K es pesado; ajusta si tu VRAM lo permite
MAX_FOLDERS_TO_PROCESS = 9999  # Sin límite fijo, se detiene por espacio en disco

# Selección de carpetas/videos en scripts 1, 2 y 3
# True  = orden aleatorio
# False = orden descendente por año (más reciente primero)
RANDOMIZE_VIDEO_SELECTION = False

# Control inteligente de espacio en disco
# El renderizado se detiene cuando queda menos de este espacio libre en DIR_UPLOAD
MIN_FREE_SPACE_GB = 10  # GB mínimos libres antes de detenerse

# Video quality settings
# GPU (NVENC) settings - Requiere GPU Nvidia con soporte NVENC
USE_GPU = True  # RTX 3090 Ti detectada - NVENC activado
VIDEO_PRESET_NVENC = "p1"  # p1 = máxima velocidad (ideal para RTX 3090 Ti)
VIDEO_CQ = 20  # Constant Quality (20 es excelente para YouTube, más rápido que 18)
VIDEO_BITRATE = "45M"
VIDEO_MAXRATE = "45M"
VIDEO_BUFSIZE = "90M"

# Opciones NVENC recomendadas para YouTube 4K SDR
NVENC_EXTRA_OPTS = [
    "-rc",
    "vbr",  # Variable bitrate
    "-b:v",
    VIDEO_BITRATE,
    "-maxrate",
    VIDEO_MAXRATE,
    "-bufsize",
    VIDEO_BUFSIZE,
    "-bf",
    "2",
    "-g",
    # GOP de 5s: el contenido es casi estático y keyframes 4K cada 0.5s
    # inflan el archivo 3-7x sin beneficio (YouTube re-encodea igual).
    str(FPS * 5),
    "-profile:v",
    "high",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-colorspace",
    "bt709",
    "-spatial_aq",
    "1",  # Adaptive quantization espacial
    "-temporal_aq",
    "1",  # Adaptive quantization temporal
]

# CPU (libx264) settings - Fallback si no hay GPU
VIDEO_PRESET_CPU = "fast"  # Opciones: ultrafast, superfast, veryfast, faster, fast, medium, slow, slower, veryslow
VIDEO_CRF = 20  # Calidad para libx264 (0-51, menor = mejor calidad, 18-23 es visualmente sin pérdidas)

# Audio
AUDIO_BITRATE = "384k"
AUDIO_SAMPLE_RATE = 48000

# ============================================================================
# CONFIGURACIÓN VHS GPU (C++/CUDA)
# ============================================================================

# Usar el pipeline GPU en C++ para los efectos VHS (recomendado con 3090)
USE_CPP_VHS = True
VHS_CPP_BIN = PROJECT_ROOT / "cpp" / "build" / "vhs_render"
VHS_CPP_INTENSITY = 1.0
VHS_CPP_OVERLAY = PROJECT_ROOT / "content" / "vhs_noise.mp4"
# DESACTIVADO: vhs_noise.mp4 es 1080p y el renderer C++ exige resolución exacta
# del render (4K); con mismatch rellena los frames con gris 128 y el blend
# softlight resulta invisible — solo cuesta ~1GB de VRAM y un pase GPU por frame.
# Reactivar únicamente con un overlay ya escalado a 4K.
VHS_CPP_OVERLAY_ENABLED = False
# Si el render CUDA falla, usar FFmpeg como fallback para no perder el video
ALLOW_FFMPEG_FALLBACK = True
# Si ocurre un error CUDA, desactivar C++ para el resto del run
DISABLE_CPP_ON_CUDA = False
# Atajo para evitar múltiples reintentos CUDA (más rápido, menos ruido)
CUDA_FAIL_FAST = False

# LEGACY: Mantener compatibilidad con scripts antiguos
# ============================================================================
# CONFIGURACIÓN DE AUDIO
# ============================================================================

# Formatos de audio soportados
AUDIO_FORMATS = (".mp3", ".flac", ".wav", ".wma", ".m4a", ".MP3", ".Mp3")

# Formatos de imagen soportados
# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================


def create_directories():
    """
    Crea todos los directorios necesarios si no existen
    """
    dirs = [
        DIR_LIMPIEZA,
        DIR_JUNTAR_AUDIOS,
        DIR_AUDIO_SCRIPTS,
        DIR_UPLOAD,
        DIR_RENDERIZANDO,
        DIR_VERIFICACION,
        DIR_VOLVER_A_BUSCAR,
        DIR_REGRESAR_AUDIO,
        DIR_NO_TIENEN_CARPETAS,
        DIR_NO_TIENEN_PORTADA,
        DIR_NO_TIENEN_DESCRIPCION,
        DIR_YA,
        DIR_RARO,
        DIR_NEED_CENSURED,
        DIR_CORREGIR_EDICION,
        DIR_BANDAS_SUBIDAS,
    ]

    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"✓ {directory}")


def check_environment():
    """
    Verifica que el entorno esté correctamente configurado
    """
    errors = []

    # Verificar que el disco externo esté montado
    if not BASE_DIR.exists():
        errors.append(f"El disco externo no está montado en {BASE_DIR}")

    # Verificar que el video de intro exista
    if not INTRO_VIDEO.exists():
        errors.append(f"No se encuentra el video de intro en {INTRO_VIDEO}")

    return errors


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("VERIFICACIÓN DE ENTORNO")
    print("=" * 60 + "\n")

    # Verificar entorno
    errors = check_environment()

    if errors:
        print("❌ ERRORES ENCONTRADOS:\n")
        for error in errors:
            print(f"  • {error}")
        print("\nPor favor, corrige estos errores antes de continuar.")
    else:
        print("✓ Entorno verificado correctamente\n")

        # Crear directorios
        print("Creando directorios necesarios...\n")
        create_directories()

        print("\n" + "=" * 60)
        print("CONFIGURACIÓN COMPLETA")
        print("=" * 60 + "\n")
