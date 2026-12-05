# Señales: qué se publica y qué se descarga en metal-tracker

Código en `senales/`. Pruebas en `tests/test_senales_metal_tracker.py` y `tests/test_senales_bandas.py`; páginas
reales recortadas en `tests/fixtures/metal_tracker/`.

## Para qué sirve (S1)

El canal elige temas con señales, no a ojo. `senales.metal_tracker` junta de `en.metal-tracker.com` los
metadatos de cada lanzamiento y guarda cuántas descargas tenía en cada visita. Con eso responde dos preguntas:

- qué lanzamientos están ganando más descargas por día (`tendencias`), con filtro por país y por estilo;
- de qué países llegan más lanzamientos y cuántas descargas suman (`paises`);
- cuántas descargas suma cada banda de la cola de DeathGrind (`bandas`, sección de abajo), que `buscar` usa para
  ordenar lo que ofrece.

Es la entrada del documental de banda (`odd/tasks/historia-banda.md`, T1): de la lista de tendencias sale la banda
candidata, y de la ficha salen país, estilo, año y pistas para investigarla.

Por lanzamiento se guarda: `id`, `banda`, `album`, `anio`, `estilo`, `estilos_extra`, `pais`, `formato`, `tamano`,
`agregado` (ISO, con el desplazamiento +03:00 del sitio), `descargas`, `duracion_s`, `pistas` e `historial`
(`[[fecha_iso, descargas], ...]`, una foto por visita). Lo que la página no trae queda en `null` o `[]`: las
discografías, por ejemplo, no traen año, duración ni pistas.

## Lo que nunca hace (S4)

Desde el 2026-12-04 el servicio también baja estrenos de metal-tracker («quiero empezar ya a descargar en metal
traker»), pero eso vive en `fuentes/` (ver `docs/servicio-publicar.md`, tercer turno), con su propia guarda y la
cuenta del usuario. `senales/` sigue igual: solo metadatos.

- No pide torrents ni ninguna URL de descarga (`/torrents/download/...`). `validar_url` deja pasar solo tres rutas
  de `https://en.metal-tracker.com`: el listado (`/torrents/search.html`), los charts (`/torrents/top.html`) y la
  ficha (`/torrents/<id>.html`). Cualquier otra URL, con parámetros o en otro host, levanta `ValueError` antes de
  salir a la red. La ficha real envuelve el título en un enlace de descarga: se lee, nunca se sigue.
- No inicia sesión, no tiene cuenta y no envía cookies (el sitio pone `PHPSESSID` y se ignora). Tampoco sigue
  redirecciones.
- No usa qBittorrent ni ningún cliente de torrents, y no baja audio. El audio de los videos sale de clips cortos
  de fuentes oficiales (Bandcamp, YouTube oficial), no de aquí.
- No manda datos privados: solo el número de página del listado y, en `bandas`, el nombre de la banda que se busca
  (un nombre público sacado del nombre de la carpeta: sin rutas, cuentas ni claves).

## Comandos

Desde la raíz del repositorio:

```bash
python -m senales metal-tracker recolectar [--paginas N] [--listado nuevos|charts] [--max-peticiones N]
python -m senales metal-tracker tendencias [--dias 7] [--pais X] [--estilo Y] [--limite 20]
python -m senales metal-tracker paises [--dias 30]
python -m senales metal-tracker bandas [--max-peticiones 150] [--popularidad RUTA]
```

Todos aceptan `--almacen RUTA` para usar otro archivo de datos.

- `recolectar` lee hasta `--paginas` páginas del listado (por defecto 3, máximo 10; 12 lanzamientos cada una),
  toma la ficha de cada lanzamiento que no tenía y, al final, vuelve a pedir los guardados con menos de 14 días
  para sumar una foto de descargas (no más de una vez cada 12 horas). `--listado charts` lee los charts (una sola
  página con 20 lanzamientos). Corre a diario o cada pocas horas: sin fotos repetidas en el tiempo no hay
  crecimiento que medir.
- `tendencias` ordena por descargas ganadas por día en la ventana. Con dos o más fotos (método `crecimiento`) va de
  la primera foto dentro de la ventana a la última. Con una sola foto (método `desde_agregado`) divide las
  descargas entre los días desde que se agregó, con un mínimo de 6 horas; esa cifra sobrestima a los lanzamientos
  de pocas horas, y se compara mejor entre sí que con las de `crecimiento`. Lo que no tiene ninguna foto dentro de
  la ventana queda fuera. `--pais` acepta el nombre en inglés o español (`Alemania` = `Germany`); `--estilo` busca
  el texto en el estilo principal o en los adicionales, sin distinguir mayúsculas.
- `paises` cuenta los lanzamientos agregados en la ventana y suma sus descargas actuales, por país.
- `bandas` busca en metal-tracker cada banda de la cola de DeathGrind y escribe su popularidad (sección siguiente).

Códigos de salida: `0` bien; `1` error del sitio o de la red (HTTP 429, 503 u otro, sin conexión, página con
estructura desconocida) o archivo de datos ilegible, con el motivo en español en la salida de error; `2` argumentos
mal puestos. Si una corrida se corta a medias, lo ya recolectado queda guardado.

## Popularidad de las bandas de la cola (`bandas`, S1 y S3)

`python -m senales metal-tracker bandas` responde "qué banda de la cola se baja más en metal-tracker". Los álbumes
siguen saliendo de DeathGrind; esto solo decide el orden en que `buscar` los ofrece (T3: alterna un álbum de la
banda más bajada con uno en el orden de siempre, el más nuevo primero; `/aleatorio` y `renderizar --carpeta` no
cambian). Código en `senales/bandas.py`, la búsqueda en `senales.metal_tracker.parsear_busqueda`.

**Qué hace una corrida.**

1. Toma la cola con la misma función que `buscar` (`pipeline_agente.listar_carpetas` y `ordenar_por_anio` sobre
   `config.DIRS_ORIGEN_RENDER`), así que las bandas del frente de la cola se consultan primero. Una vez por banda:
   la clave es `registro_publicados.clave_banda` del nombre de la carpeta (la misma de la lista negra y del registro
   de publicados).
2. Pone primero las bandas que nunca se consultaron y después las consultadas hace más de 30 días, cada grupo en el
   orden de la cola. Las consultadas hace menos de 30 días se saltan.
3. Por banda busca su nombre, solo el nombre (`POST /torrents/search.html` con `SearchTorrentsForm[nameTorrent]`,
   página desde 0, orden por fecha descendente): hasta 3 páginas de 12 filas, y para en la primera con menos de 12.
4. Se queda con las filas cuya banda tiene la misma clave y cuyo estilo pasa el filtro de homónimos (abajo).
   De la banda del título se quitan las partes entre paréntesis antes de comparar: `Suppuration(UKR) - Discography`
   cuenta como `Suppuration`. La búsqueda es por subcadena, así que "Protrusion - The Last Suppuration" aparece al
   buscar "Suppuration" y no es de la banda: la clave exacta la deja fuera.
5. Para cada lanzamiento que se queda usa la copia del almacén de lanzamientos (`metal_tracker.json`) si su última foto
   tiene menos de 30 días; si no, pide la ficha y la guarda en ese mismo almacén, con su foto de descargas, igual que
   `recolectar`: `tendencias` también la ve. Las descargas salen solo de la ficha ("Downloaded"): los dos números chicos
   de cada fila de la búsqueda son seeders y leechers.
6. Suma las descargas y escribe el resultado de la banda. Una banda sin coincidencias queda con `descargas: 0` y
   `lanzamientos: 0`, para no volver a buscarla antes de 30 días.

**El archivo** `data/senales/popularidad_bandas.json` (`config.RUTA_POPULARIDAD_BANDAS`; `data/senales/` no va a git):

```json
{"actualizado": "2026-12-03T18:54:52+00:00",
 "bandas": {"suppuration": {"banda": "Suppuration", "descargas": 261, "lanzamientos": 5,
                            "estilo": "Death Metal", "consultada": "2026-12-03T18:54:52+00:00"}}}
```

- La llave es `clave_banda` del nombre de la carpeta; `banda` es el texto de la banda de la carpeta (sin normalizar).
- `descargas` suma las de todos sus lanzamientos que pasaron el filtro; `estilo` es el más común entre ellos (vacío si
  no hay coincidencias); `consultada` es la fecha ISO de la búsqueda.
- Se reescribe entero y de forma atómica (temporal y renombrar) después de cada banda: una corrida cortada conserva
  lo que ya hizo. Las bandas que salieron de la cola se conservan en el archivo.
- Quien lo lea (`buscar`) debe tratar un archivo que falta o no se puede leer como "sin datos" y seguir con el orden de
  hoy, sin fallar.

**Filtro de homónimos (suposición).** Hay bandas de otro género con el mismo nombre ("Chimo", estilo `Rock (Другой
(Other))`). Un lanzamiento solo cuenta si su estilo, sin distinguir mayúsculas, contiene alguna de estas palabras:
`metal`, `grind`, `core`, `death`, `black`, `thrash`, `doom`, `sludge`, `crust`, `noise`, `punk`, `gore`. No es una
regla del sitio: un homónimo que también sea de metal se cuenta junto con la banda, y una banda cuyo estilo no use
ninguna de esas palabras queda en cero. La lista está en `PALABRAS_DE_ESTILO` (`senales/bandas.py`).

**Costo y tope.** Cada banda cuesta una búsqueda (hasta 3 páginas) más una ficha por cada lanzamiento sin copia
reciente; con la espera de 3,5 s, una corrida de 150 peticiones dura unos 10 a 13 minutos y consulta del orden de
100 bandas (la primera corrida real, con tope de 30, consultó 19 bandas de las 3.641 de la cola; 6 tenían
lanzamientos). Al llegar al tope termina sin error: la banda que estaba a medias no se escribe (se rehace entera en la
próxima corrida; sus fichas ya quedaron en el almacén) y se imprime cuántas bandas quedan pendientes. En HTTP 429 o 503
(u otro error del sitio) o con una página de búsqueda sin la estructura conocida la corrida se corta con código `1`, sin
reintentar y sin escribir ceros.

**Salida.** Una línea con las bandas consultadas en la corrida y cuántas tenían lanzamientos, las pendientes de la cola
y las 10 bandas de la cola con más descargas. Mismos códigos de salida que los otros comandos (`0`, `1`, `2`). Una cola
vacía (discos sin montar) se avisa y sale con `0`.

## Dónde viven los datos

`data/senales/metal_tracker.json` (lanzamientos y su historial de descargas) y `data/senales/popularidad_bandas.json`
(`bandas`); `data/senales/` no va a git. Los dos se escriben enteros a un temporal junto al archivo y se renombran
(`escribir_json_atomico`): un corte deja el archivo anterior intacto.

## Límites de cortesía

- Al menos 3 segundos entre dos peticiones (se duerme 3,5 s), sin paralelismo.
- User-Agent de navegador genérico, sin nombre ni correo.
- La corrida se detiene en HTTP 429 o 503 (y en cualquier otro error HTTP), sin reintentar.
- Tope de 10 páginas de listado y de 150 peticiones por corrida (`--max-peticiones`). Con 150 peticiones una corrida
  dura unos 9 minutos; si quedan fichas por refrescar, la siguiente corrida sigue por las más viejas.
- Una ficha que da 404 se omite. Tres fichas seguidas con una estructura irreconocible cortan la corrida (el diseño
  cambió o piden iniciar sesión) en vez de guardar basura.
- El sitio no publica reglas en `robots.txt` (el archivo solo dice `User-agent: *`).

## Cómo está armado el sitio (observado el 2026-12-03)

- Listado "All torrents": `POST /torrents/search.html` con el campo `SearchTorrentsForm[page]` (desde 0), orden por
  fecha descendente; 12 lanzamientos por página y unas 7.800 páginas. Un `GET` con la página en la URL devuelve
  siempre la primera. No pide sesión ni token.
- Búsqueda por nombre (`bandas`): el mismo `POST /torrents/search.html` con `SearchTorrentsForm[nameTorrent]`. Coincide
  por subcadena en el título completo, devuelve 12 filas por página, ignora `SearchTorrentsForm[exactName]` y con un
  " - " al final no devuelve nada, así que se manda el nombre de la banda solo. Sin resultados la tabla trae
  "Torrents not found" y "Total: 0". Cada fila trae título, seeders y leechers, quién lo subió, tipo, año, tamaño,
  formato, país y `Style:` (a veces con un segundo estilo entre paréntesis), pero no las descargas.
- Charts: `GET /torrents/top.html`, 20 lanzamientos, sin paginación.
- Por estilo: `/metal/style/<Estilo>.html`, paginado con otro formulario (`pageField`); no se usa: cada ficha ya
  trae su estilo, y se filtra aquí.
- La página principal lista lo más nuevo, pero sin paginación; el listado paginado cubre lo mismo.
- Sin sesión, la ficha trae título, año, estilo (más "Additional"), país, formato, tamaño, fecha, descargas y la
  descripción libre del subidor. La duración (`Length / Продолжительность:`) y las pistas (`Tracks / Треклист:`) vienen
  de esa descripción: sin formato fijo (`01. X`, `01 X (03:40)`), y las discografías no las traen.
- "Downloaded" muestra las descargas y, entre paréntesis, otro contador ("Taken"); se usa el primero.
- La hora de "Added" es la de Moscú (UTC+3): se comprobó contra la cabecera `Date` del servidor.
