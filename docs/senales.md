# Señales: qué se publica y qué se descarga en metal-tracker

Código en `senales/`. Pruebas en `tests/test_senales_metal_tracker.py`; páginas reales recortadas en
`tests/fixtures/metal_tracker/`.

## Para qué sirve (S1)

El canal elige temas con señales, no a ojo. `senales.metal_tracker` junta de `en.metal-tracker.com` los
metadatos de cada lanzamiento y guarda cuántas descargas tenía en cada visita. Con eso responde dos preguntas:

- qué lanzamientos están ganando más descargas por día (`tendencias`), con filtro por país y por estilo;
- de qué países llegan más lanzamientos y cuántas descargas suman (`paises`).

Es la entrada del documental de banda (`odd/tasks/historia-banda.md`, T1): de la lista de tendencias sale la banda
candidata, y de la ficha salen país, estilo, año y pistas para investigarla.

Por lanzamiento se guarda: `id`, `banda`, `album`, `anio`, `estilo`, `estilos_extra`, `pais`, `formato`, `tamano`,
`agregado` (ISO, con el desplazamiento +03:00 del sitio), `descargas`, `duracion_s`, `pistas` e `historial`
(`[[fecha_iso, descargas], ...]`, una foto por visita). Lo que la página no trae queda en `null` o `[]`: las
discografías, por ejemplo, no traen año, duración ni pistas.

## Lo que nunca hace (S4)

- No pide torrents ni ninguna URL de descarga (`/torrents/download/...`). `validar_url` deja pasar solo tres rutas
  de `https://en.metal-tracker.com`: el listado (`/torrents/search.html`), los charts (`/torrents/top.html`) y la
  ficha (`/torrents/<id>.html`). Cualquier otra URL, con parámetros o en otro host, levanta `ValueError` antes de
  salir a la red. La ficha real envuelve el título en un enlace de descarga: se lee, nunca se sigue.
- No inicia sesión, no tiene cuenta y no envía cookies (el sitio pone `PHPSESSID` y se ignora). Tampoco sigue
  redirecciones.
- No usa qBittorrent ni ningún cliente de torrents, y no baja audio. El audio de los videos sale de clips cortos
  de fuentes oficiales (Bandcamp, YouTube oficial), no de aquí.
- No manda datos privados: solo el número de página del listado.

## Comandos

Desde la raíz del repositorio:

```bash
python -m senales metal-tracker recolectar [--paginas N] [--listado nuevos|charts] [--max-peticiones N]
python -m senales metal-tracker tendencias [--dias 7] [--pais X] [--estilo Y] [--limite 20]
python -m senales metal-tracker paises [--dias 30]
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

Códigos de salida: `0` bien; `1` error del sitio o de la red (HTTP 429, 503 u otro, sin conexión, página con
estructura desconocida) o archivo de datos ilegible, con el motivo en español en la salida de error; `2` argumentos
mal puestos. Si una corrida se corta a medias, lo ya recolectado queda guardado.

## Dónde viven los datos

`data/senales/metal_tracker.json` (`data/` no va a git). Se escribe
entero a un temporal junto al archivo y se renombra: un corte deja el archivo anterior intacto.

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
- Charts: `GET /torrents/top.html`, 20 lanzamientos, sin paginación.
- Por estilo: `/metal/style/<Estilo>.html`, paginado con otro formulario (`pageField`); no se usa: cada ficha ya
  trae su estilo, y se filtra aquí.
- La página principal lista lo más nuevo, pero sin paginación; el listado paginado cubre lo mismo.
- Sin sesión, la ficha trae título, año, estilo (más "Additional"), país, formato, tamaño, fecha, descargas y la
  descripción libre del subidor. La duración (`Length / Продолжительность:`) y las pistas (`Tracks / Треклист:`) vienen
  de esa descripción: sin formato fijo (`01. X`, `01 X (03:40)`), y las discografías no las traen.
- "Downloaded" muestra las descargas y, entre paréntesis, otro contador ("Taken"); se usa el primero.
- La hora de "Added" es la de Moscú (UTC+3): se comprobó contra la cabecera `Date` del servidor.
