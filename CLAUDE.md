# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Automated pipeline for creating full-album music videos with VHS aesthetics and uploading them to YouTube. Runs on Linux (Arch/CachyOS). Each album folder (audio files + cover image) is rendered into a 4K video and uploaded with auto-generated descriptions, tags, and playlist assignments.

## Quick Start

```bash
pip install -r requirements.txt
pip install -r vhs_effect/requirements.txt   # OpenCV/SciPy for VHS effects
playwright install chromium                  # for YouTube Studio automation
python config.py                             # validate environment + create directories
```

### C++/CUDA renderer (recommended for GPU rendering)

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build
# Binary: cpp/build/vhs_render
```

## Running the Pipeline

Scripts are numbered but **not all are sequential**. The active pipeline is:

```
1. verificacion_previa.py   → Pre-flight: checks if album is already on YouTube
2. ffmpeg_render.py         → Main render engine (VHS + CUDA/NVENC)
3. subir_video_API.py       → YouTube upload via Data API (scheduled batches)
10. inpunar_video.py        → Playwright: copyright dispute automation
11. apelacion.py            → Playwright: copyright appeal automation
12. mapear_playlists.py     → Maps videos to playlists (runs from a systemd timer)
13. filtrar_portadas.py     → NSFW cover art filter (ONNX model)
```

### Publishing service (Telegram approval)

`servicio_publicar.py` runs as a systemd user service (`systemd/publicar-albumes.service`) and
publishes one album at a time: it asks by Telegram before rendering, then renders, checks,
uploads privately, sets the thumbnail and publishes or schedules. Each step is a
`pipeline_agente.py` subcommand that prints one JSON line; logs, screenshots and state go to
`data/agente/` (gitignored; open questions survive restarts in `servicio.json`).

**Read `docs/servicio-publicar.md` before touching** `servicio_publicar.py`, `pipeline_agente.py`,
`registro_publicados.py`, `portadas.py`, `studio_*.py`, `10. inpunar_video.py`,
`11. apelacion.py`, the blacklists or anything else the service runs. It holds every flow (list
mode, daily upload limit, trash, censorship, claims, disputes, appeals, channel map), the full
subcommand list, and the reason and date behind each rule.

User decisions that hold everywhere:
- Nothing deletes or disputes a video on YouTube without a Telegram button press.
- `eliminar` never deletes an album: it moves it to `Papelera/` for 24 h ("↩️ Deshacer"). The
  published registry and the band blacklist only move folders aside.
- Own videos (finished lyric videos and old `(Letra)` files, never concerts) are offered one at a time, and the local file goes to the 24 h trash only once YouTube processed the upload.
- Claims are disputed, never appealed. The daily `apelar` covers age restrictions and limited ads.
- The monetization questionnaire is always answered "Nada de lo anterior".
- Cover censorship fills solid black boxes, never blur or pixelation.
- Porngrind is never uploaded (strike of 2026-12-02): `subir` refuses an album whose genre contains "porn", moves its folder to `Lista negra/` next to its root and the service only sends a notice.
- An ollama analysis (~17 GB of VRAM), a render and the country-video narration (VoxCPM2, ~8 GB) never run together.
  The analysis also waits while another program leaves less than `VRAM_LIBRE_CENSURA_MIB` free, a CUDA
  process holds `VRAM_PROGRAMA_PESADO_MIB` or more, or the GPU averages `USO_GPU_CENSURA_PCT` or peaks
  at `PICO_GPU_CENSURA_PCT` (a Blender render, for example): next to that render the computer crawled.
  Up to 20 % of the model on the CPU is allowed: it is only slower.
- Outside `/aleatorio`, `buscar` rotates three turns:
  - `popular` (user's choice of 2026-12-03): one album from the queue band most downloaded on metal-tracker;
  - `nuevo`: one in the usual order (newest first);
  - `metal_tracker` (2026-12-04): a recent metal-tracker release that is not downloaded yet, offered with
    ⬇️ Descargar / ⏭️ Saltar. Descargar downloads it through the user's qBittorrent and renders it with no
    second question; in list mode (`/crear_lista`) it joins the list instead.

  Each offer is logged with its turn, so the views of each side can be compared. Since 2026-12-04 ("quiero empezar
  ya a descargar en metal traker") metal-tracker is also a download source. Downloads go only through `fuentes/`;
  the `senales/` reader stays metadata only. The account comes from `METAL_TRACKER_USUARIO` and
  `METAL_TRACKER_CLAVE` in `.env`. Sharing stops as soon as a download completes.
- Albums already on YouTube as a full album (title with "Full Album", "Full EP" or "Álbum completo", or a video of 80 % or more of the album) are moved to `Ya en YouTube/` without a question (2026-12-05); the service sends one line per album and offers the next one of the same turn.
- With an offer question on screen the next `buscar` already runs (2026-12-05), excluding the album on screen; its result is held in `servicio.json` (`oferta_adelantada`), never thrown away, validated and asked as soon as the answer step ends. No prefetch while a render, analysis or narration runs.
- No unclaimed video goes public before `NO_PUBLICAR_ANTES` (`config.py`).
- A video id that starts with "-" goes as `--video-id=<id>`.

```bash
journalctl --user -u publicar-albumes -f         # what the service is doing
systemctl --user restart publicar-albumes        # after changing the code
```

### Common commands

```bash
python "2. ffmpeg_render.py"                     # render all (parallel by default)
python "2. ffmpeg_render.py" --test              # render 1 folder as smoke test
python "2. ffmpeg_render.py" --test "/path/Band - Album"  # render one specific folder (moves it like a real run)

python "3. subir_video_API.py" --limite 1        # upload 1 video
python "3. subir_video_API.py" --todo --cantidad-lote 24 --gap-horas 1
python "3. subir_video_API.py" --modo-inmediato --limite 1

python "12. mapear_playlists.py" --limite 200
python "10. inpunar_video.py" --aprender         # record new selectors
```

### Tests

```bash
env/bin/python -m pytest tests/ subir_video/ -q  # pipeline, publishing service and helpers
pytest vhs_effect/test_vhs.py                    # all VHS unit tests
pytest vhs_effect/test_vhs.py -k color_processor # specific test
python vhs_effect/test_vhs.py                    # without pytest
```

## Architecture

### Render pipeline (`2. ffmpeg_render.py`, ~111 KB - largest script)

For each album folder in `DIR_AUDIO_SCRIPTS`:
1. Picks RAM or SSD for each album and copies it there. It uses the ramdisk (`/mnt/ramdisk_render`)
   only if what stays in RAM (the video without audio plus a 15% margin, so about 50 minutes of
   album in 20 GB) fits in the free ramdisk and in `MemAvailable` minus `RAM_MARGEN_LIBRE_GB`, so a
   render never pushes the system into swap (zram does not compress video). Otherwise it uses
   `SSD_TEMP_DIR`. If `MemAvailable` cannot be read, it uses the SSD
2. Reads audio metadata (mutagen), generates tracklist overlay with auto-sized fonts.
   The text color keeps the hue of the inverted cover average. `generate_tracklist_overlays`
   measures the background behind the list (the cover scaled to fill the frame, as vhs_render
   builds it) and moves the color toward light or dark, whichever contrasts more, until it reaches
   7:1 (WCAG, `TRACKLIST_TEXT_CONTRAST`). A soft outline of the shadow color goes around each
   letter (`TRACKLIST_TEXT_HALO`). This was added on 2026-11-16: the inverse of a mid-tone cover
   is another mid tone, and Secreted's tracklist came out gray-green on pink and could not be read
3. Creates drop shadow for cover image (`effects/sombra.py`)
4. Fetches track titles from DeathGrind API or falls back to filenames
5. Runs profanity censorship (`limpieza/censura.py`)
6. Renders via C++/CUDA binary (`cpp/build/vhs_render`) if `USE_CPP_VHS=True`, else FFmpeg.
   The VHS look draws no tape frame (`Controls.tape_frame = false`, also in the intro transition):
   it put wavy black bars on the sides and darkened the top. Without it, the rows that Frame Jitter
   shifts keep their edge pixel instead of leaving black at the sides. After a change in `cpp/`,
   rebuild with `cmake --build cpp/build` while no render is running
7. Muxes audio straight onto the SSD and moves the finished album folder to `DIR_RENDERIZANDO` (`Renderizando/`); `3. subir_video_API.py` reads `DIR_UPLOAD`.
   An album rendered in RAM gets its final video written to `SSD_TEMP_DIR/_mux/`, on the same
   filesystem as `Renderizando/`, and it reaches the queue with a rename: the video is not copied
   from RAM at the end and `Renderizando/` never holds a half-written video (`estado`, `verificar` and `subir`
   read that folder). The video without audio and the audio mix are deleted as soon as the mux ends

### Upload pipeline (`3. subir_video_API.py`, ~109 KB)

- Authenticates via `subir_video/authenticate.py` (rotates through multiple credential sets in `credentials/`)
- Builds rich video descriptions with streaming links (Bandcamp, Spotify, etc.) and social links,
  taken from the band's DeathGrind data. It never asks `/posts/<id>/links`: those are download
  links (Mega, Mediafire...), and each request may spend the account's download credits, which
  the scraper needs
- The title and description `procesar_carpeta` builds (the only ones sent to YouTube) never carry
  `<` or `>`: YouTube rejects them (400 `invalidDescription`). `sin_angulos` turns them into `‹`
  and `›` before the 5000-byte trim, since each of those takes 3 bytes. Added on 2026-11-15: on
  2026-11-14 a DeathGrind track named "larvas up the ass >_<" made the same upload fail three
  times, and its question held back the queue
- Schedules uploads in batches at configurable time slots
- Creates/manages playlists per band and genre
- Handles quota exceeded errors by rotating credentials

### Credential rotation (`subir_video/authenticate.py`)

Multiple OAuth credential pairs in `credentials/`:
- `client_secrets_{prefix}_{n}.json` / `token_{prefix}_{n}.json`
- Prefixes: `upload` and `playlists`, several sets each
- Auto-rotates on quota exhaustion via `authenticate_next(prefix)`

### Configuration (`config.py`)

Central config for all scripts. Key settings:
- `BASE_DIR`: root data directory (external drive at `/mnt/Entretenimiento/01_edicion_automatizada`)
- `RENDER_SSD_DIR`: SSD (`/mnt/Render`, ext4) that holds `Renderizando/`; rendered albums wait there for upload, and nothing renders while it is unmounted
- `SSD_TEMP_DIR`: `/mnt/Render/temp_render`, the render's temp folder for albums that do not fit in
  RAM (a 100-minute album made a 31 GB video, and in the SSD the mux writes a second copy next to the
  video without audio). It also holds `_mux/`, where an album rendered in RAM gets its final video
  before the rename into `Renderizando/`. The render empties only the ramdisk (and `_mux/`) when it
  exits, and a killed render cleans nothing, so `renderizar` deletes everything in `SSD_TEMP_DIR`
  before and after each render, except `_rescate/` (finished videos that could not be moved to
  `Renderizando/`). It only runs when no other render is running.
- `RAMDISK_SIZE_GB` / `RAM_MARGEN_LIBRE_GB`: size of the tmpfs (20 GB) and the memory the render leaves
  free beyond the album (8 GB). The album goes to RAM only if its estimate fits in the free ramdisk
  and in `MemAvailable` minus that margin. The estimate counts the video without audio (nominal
  45 Mbps, +15%); the CQ 20 output measured about 41 Mbps on two albums. With several renders at once
  (`MAX_PARALLEL_RENDERS` above 1) each one decides on its own `MemAvailable` reading
- `USE_CPP_VHS`: enable C++/CUDA VHS renderer (default `True`)
- `USE_GPU` / `USE_RAMDISK`: GPU and ramdisk flags
- `ALLOW_FFMPEG_FALLBACK`: fall back to FFmpeg if CUDA fails
- `MAX_PARALLEL_RENDERS`: concurrent render count (currently 1 for 4K)
- `VIDEO_WIDTH`/`VIDEO_HEIGHT`: 3840x2160 (4K)

### Key modules

| Module | Purpose |
|--------|---------|
| `vhs_effect/` | Self-contained Python VHS effect library with CPU/GPU paths |
| `cpp/` | C++/CUDA VHS renderer (targets SM 8.6 / RTX 3090 Ti) |
| `effects/sombra.py` | Drop shadow generation for album covers |
| `limpieza/censura.py` | Profanity filter with leetspeak handling |
| `limpieza/` (other) | Folder cleanup utilities (normalize names, remove junk files) |
| `selectores/` | JSON selector definitions for Playwright automation |
| `analisis_canal/` | Separate 3-step sub-pipeline for YouTube channel analytics |
| `content/` | Intro video (`0000000000000000.mp4`) and VHS noise overlay |

## Code Style

- **Language**: logs, prompts, and commit messages in **Spanish**
- **Naming**: `snake_case` functions/variables, `PascalCase` classes, `UPPER_CASE` constants
- **Paths**: always use `pathlib.Path`, never `os.path.join()` or string concatenation
- **Imports**: stdlib → third-party → local (see AGENTS.md for full example)
- **Subprocesses**: `subprocess.run([...], check=True)`, avoid `shell=True`
- **Files**: always specify `encoding="utf-8"`
- **Errors**: catch specific exceptions, never bare `except Exception:`
- **Commits**: Spanish, Gitmoji + Conventional Commits, following `templates/commit-template.git.txt`
- **Pull requests**: body follows `.github/pull_request_template.md`

## Persistent State Files

- `mapear_playlists_checkpoint.txt`: tracks which videos have been mapped to playlists
- `data/playlist_links_cache.json`: cached playlist IDs per band/genre
- `Ya subidos/` (under `BASE_DIR`): album folders moved there after a successful upload
- `data/agente/ya_publicados.tsv`: registry of already published albums; `renderizar` moves the matching ones to `Ya publicados/` (under `BASE_DIR`) instead of rendering them
- `lista_negra_bandas.txt`: blacklist of bands (one per line); `buscar` and `renderizar` move their albums to `Lista negra/` (under `BASE_DIR`) instead of offering or rendering them
- `generos_activos.txt`: tab-separated list of active music genres with IDs
- `data/senales/popularidad_bandas.json`: metal-tracker downloads per queue band, keyed by `registro_publicados.clave_banda`;
  written hourly by `systemd/senales-metal-tracker.timer` (`python -m senales metal-tracker bandas`, see `docs/senales.md`)
- `data/senales/metal_tracker.json`: the metal-tracker releases read so far, with their download history
- `data/agente/turno_cola.json` / `data/agente/turnos_cola.tsv`: the side `buscar` offers next, and one row per offer
  (date, side, downloads, album)
- `data/agente/ya_en_youtube.tsv`: one row per album `buscar` moved to `Ya en YouTube/` (or metal-tracker release it
  marked), written at the moment of the move; the service announces new rows (`ya_en_youtube_avisados` in `servicio.json`)

## Credentials and Secrets (never commit)

- `credentials/`: OAuth client secrets and tokens (gitignored)
- `.env`: `DEATHGRIND_EMAIL`, `DEATHGRIND_PASSWORD`
- `client_secrets.json`, `token.json`, `PASS.py`, `.playwright_profile`

## Known Friction

- DeathGrind archives often carry a DeathGrind Club promo image next to the real cover:
  `DGC.jpg`, `DGC - PURE HATRED.jpg`, `DGC Pure Hatred.jpeg` and similar names.
  - `portadas.elegir_portada` decides the cover for both the Telegram question and the render.
    Images whose name starts with "DGC" never count. It takes `cover.*` first, then an image whose
    name has a word like front, cover or portada, then any other image, by name.
  - Images whose name says they are something else go last: back, booklet, logo, scan,
    spectrogram, small, AlbumArtSmall (the Windows Media thumbnail)... A name with "cd" or "disc"
    goes last only when it has no cover word, because FLAC release names carry "cd"
    (`...-cd-flac-2016-front.jpg`). A shadow counts only when nothing else is there.
  - On 2026-11-10, 145 albums in the queue had no `cover.*` and more than one image. Picking by
    name alone took the back cover in 18 of them and the thumbnail in 29.
  - With only promos, there is no cover, and the render takes the one embedded in the audio.
  - The render used to take whichever image the filesystem listed first. On 2026-11-09 that put
    the promo on Marcio Dentro's video, while the question had shown the real cover.
- Render is 4K and heavy; `MAX_PARALLEL_RENDERS=1` is the safe default
- Ramdisk requires `sudo` without password for mount (configured via sudoers)
- CUDA fallback chain: C++/CUDA → FFmpeg NVENC → FFmpeg libx264
- A CUDA "out of memory" means another program holds the VRAM (an ollama model took
  16 GB on 2026-11-03): it is not the album's fault, so the render stops without moving
  the album to Error404 and the service asks "Reintentar" before rendering another one
- Playwright sleeps are calibrated; reducing them breaks YouTube Studio automation
- A network outage reaches the API calls as a plain `OSError` ("Network is unreachable", "No route to host",
  "Network is down": `ENETUNREACH`, `EHOSTUNREACH`, `ENETDOWN`), not as a `ConnectionError`. `es_error_de_conexion`
  (`pipeline_agente.py`) counts it as a connection failure like any other: `ejecutar_api` retries it
  `REINTENTOS_CONEXION` times and the steps then return `motivo = sin_conexion`. Any other `OSError` (missing
  file, permissions) is neither retried nor turned into `sin_conexion`
- Each step that uses the upload credentials (`subir`, `programar`, `mapear_canal`, `eliminar_video`,
  `sembrar_publicados`) first tests them with `cliente_de_subida`.
  - If no credential works and at least one could not be tested because of a network failure,
    the step returns `motivo = sin_conexion` with the error in `detalle`, not `sin_credenciales`.
  - This was added on 2026-11-15. The service started before DNS was up, and `programar`
    reported `sin_credenciales` twice while all five credentials were fine.
  - `3. subir_video_API.py` still counts a network failure as an unusable credential.
- `12. mapear_playlists.py` runs from `mapear_playlists.timer` as a oneshot: 2 min after boot, then
  30 min after each run ends (`OnUnitInactiveSec`).
  - The repo keeps the copies installed in `/etc/systemd/system/`: `systemd/mapear_playlists.service`,
    its drop-in `systemd/mapear_playlists.service.d/oneshot.conf` (`Type=oneshot`, `Restart=no`) and
    `systemd/mapear_playlists.timer`.
  - The service itself is not enabled: enabling it puts it back in `multi-user.target`, beside the timer.
  - Changed on 2026-11-17. As a `simple` service with `Restart=on-failure`, started at boot and pulled in
    by the timer's `Requires=`, a failure relaunched it 5 min later, so the timer almost never found it
    inactive.
- `12. mapear_playlists.py` and YouTube's 400 `failedPrecondition` ("Precondition check failed."),
  which the Data API error list does not document. Added on 2026-11-17, after a run died on it
  in `playlists.insert` after almost an hour.
  - That answer, or 400 `maxPlaylistExceeded`, when creating a playlist stops creating playlists
    for the rest of the run, and the videos that needed one stay `pendiente` for the next run.
  - A cached playlist that no longer exists (404 when adding) is created again the same way, so
    that 400 pauses creation there too; while creation is paused, that playlist is skipped.
  - The same 400 when adding a video to a playlist is logged in one line and skipped.
  - Any other `HttpError` when creating a playlist still stops the run. When adding a video, any
    other error is logged and the run goes on, as it did before.
- `run_with_backoff` (`12. mapear_playlists.py`, also used by `14.`, `15.` and `16.`) counts
  network errors (`BrokenPipeError`, `ConnectionError`, `OSError`) apart from rate limits, with the
  same cap and backoff. With one count, a broken pipe after seven rate limits used up the retries:
  two of the three runs of 2026-11-17 ended that way.
