# Publishing service (Telegram approval)

Full reference for `servicio_publicar.py` and the `pipeline_agente.py` steps it runs.
`CLAUDE.md` keeps only a summary and points here.


`servicio_publicar.py` runs as a systemd user service
(`systemd/publicar-albumes.service`) and publishes one album at a time. It asks
before rendering: `buscar` picks the next album and screenshots its YouTube
search, which goes as one message; then one question with the album cover
(`portadas.elegir_portada`, the same image the render uses) and the buttons
"✅ Renderizar y subir" / "🔞 Censurar" / "🗑 Eliminar (ya está publicado)" (Censurar: see
below). Eliminar moves the
album's folder to the trash (`eliminar` records it in the published registry first) and
the service asks about the next one; nothing is rendered. The notice "🗑 Borré ..." carries
"↩️ Deshacer" for 24 h (see the trash below); it does not hold back the next question. Renderizar y subir
records the album in `aceptados` (`data/agente/servicio.json`), renders it, runs
the checks, uploads it privately with no other question and deletes the folder →
claim check → monetization → publish or schedule. If a check fails, nothing is
uploaded: the service asks with the video screenshot and the Subir / Rechazar /
Eliminar buttons, as it does for an album rendered before this flow. The next
album's question goes out once the upload ends. An accepted album still in its
source folder after a restart is rendered again without asking; one that is gone
(moved to Error404) is dropped from `aceptados`. `/aleatorio`, written in the chat
or picked from the bot's command menu (registered with `setMyCommands` at start),
toggles random choice and answers "🔀 Aleatorio activado" or "Aleatorio
desactivado"; while it is on, `buscar --aleatorio` picks at random among the three
source folders, still moving registered albums aside. It starts off and the
setting (`aleatorio`) survives restarts. `/crear_lista` (the menu does not take
hyphens; typing `/crear-lista` also works) turns list mode on: each question then shows
"➕ A la lista", "🔞 Censurar", "🗑 Eliminar (ya está publicado)" and "▶️ Renderizar la lista (N)".
➕ saves the album in `lista` without rendering it and the next question comes right away
(`buscar --excluir` skips the albums on the list). ▶️ moves the list into `aceptados`, so
they are rendered, checked and uploaded one after another with no question, and turns list
mode off. The album on screen does not join the list: it is asked again, as a normal
question, when the list ends (`despues_de_lista`). A failed check of a list album asks as
usual and the rest of the list goes on; a failed upload or a Reintentar render stops it.
YouTube's daily upload limit only pauses it (see below).
While an album uploads the GPU is idle, so the next accepted album (from the list, or one
accepted after Censurar) is rendered meanwhile (`adelantar_render`, added on 2026-11-13: on
2026-11-12 renders took 2-8 min and uploads 2-10 min, one after the other). It is checked and
uploaded when that upload ends. Only one album is rendered ahead (the videos wait on the SSD),
never during a cover analysis; after a failed upload it waits in `Renderizando/` until the
question is answered, or until the upload that hit the daily limit goes through. The render and
the upload then log in to DeathGrind at the same time; on 2026-11-13 a second login did not end
the first session.
With no albums left to add, one message comes with only ▶️. Writing `/crear_lista` again
only says how many albums the list holds, and a "Renderizar y subir" question that was
open comes back with the list buttons. Messages from anyone else, or any other
text, are ignored. Right after the upload, `subir` sets the custom thumbnail
(`thumbnails.set`, 50 quota units) to the frame from the middle of the video that `verificar`
saved (it takes it again if it is missing); otherwise YouTube picks a frame of the intro. A
thumbnail that fails never undoes the upload: the upload notice says why and gives the Studio
link to set it by hand. Videos uploaded before this keep the intro: their frame and folder are
gone. It needs `PUBLICAR_TELEGRAM_TOKEN` and
`PUBLICAR_TELEGRAM_CHAT_ID` in `.env` (its own bot: Hermes keeps
`@banar_precios_bot`). Open questions survive restarts in
`data/agente/servicio.json`.

When `subir` hits YouTube's daily upload limit (`limite_canal`), the service asks nothing,
since every attempt would fail the same way. This was added on 2026-11-14: the limit came at
12:51, after 102 uploads since 18:12 the day before. "¿Reintento?" was pressed seven times in
five hours, and the upload went through only 24 h after the first of those uploads.
- The service sends one notice: how many uploads the last 24 h hold, and when it retries.
- The first retry comes when the oldest `subir` row of `ya_publicados.tsv` from the last 24 h
  turns 24 h old, plus one minute (`MARGEN_LIMITE_S`). With no such row, it comes in one hour.
- A retry that hits the limit again is retried every hour (`REINTENTO_LIMITE_S`), with no new
  notice.
- Meanwhile the service starts no check, render, upload or search for another album; a render
  already running ends and its album waits. When the upload goes through, the list goes on.
- The wait (`limite_canal` in `servicio.json`) survives restarts. Before each retry the
  service reads `pendientes.json`: an album that went up before a power cut is not uploaded
  twice.
- If a "✅ Subir" pressed for another album during the wait hits the limit too, that album
  gets one notice. It is offered again once the waiting album goes up.

Albums come from `01_limpieza_de_impurezas`, then `Album/`, then `EP/`
(`DIRS_ORIGEN_RENDER` in `config.py`), newest year first (`buscar` alternates this order with the
most downloaded band: see "Queue order" below). The render moves
each one to the SSD and the folder is deleted after publishing. When
DeathGrind does not know the release type, an `[EP]` suffix in the folder
name makes the title "Full EP".

`data/agente/ya_publicados.tsv` is the registry of albums that are already
published (`registro_publicados.py`). Each line holds a key, the name, the
origin (`canal`, `eliminar` or `subir`), the video id and the date. `eliminar`
records the album before moving the folder to the trash; `subir` records it after the
upload got a video id. `sembrar_publicados` loads the channel titles and the
albums the service already deleted or uploaded (not one that "↩️ Deshacer" put back after
its last deletion: it reads the `servicio_restaurar_*.out` logs too), and it can run again without
duplicating rows. The key is "band|album": no case, accents, signs, year, type
tag or `__N` suffix. A censored title ("C**") matches any letter of the same
length. `buscar` (and `renderizar` without `--carpeta`) moves every registered
album it finds on its way to `Ya publicados/` (under `BASE_DIR`, with `__N` when
the name is taken) and returns (or renders) the next one. A move that fails leaves
that album in place, unrendered. With `--carpeta` the registry is not checked. The service lists by
Telegram what was moved (up to 10 names and how many more) and, once per album,
what could not be moved. It is a name match, not proof: a reissue with the same
name is moved too, which is why nothing is deleted.

`lista_negra_bandas.txt` (project root) is the band blacklist, added on 2026-11-18 after the
channel got 3 copyright strikes: "no quiero volver a subir las mismas bandas que se contactaron
conmigo o me enviaron strike". It is separate from `lista_negra_reclamantes.txt` (Content ID
claimants). One band per line; blank lines and `#` lines are ignored.
- `registro_publicados.clave_banda` normalizes a line like a folder name (no case, accents, signs,
  year or type tag), so "Prophecy" matches "PROPHECY - Devastated by Mankind (2026) [EP]". The
  whole band name has to match: "Prophecy of Doom" is not blocked by "Prophecy".
- `buscar` (and `renderizar` without `--carpeta`) moves every album of a listed band it finds on
  its way to `Lista negra/` (under `BASE_DIR`, with `__N` when the name is taken), under the same
  `origenes` lock as the registry, and returns (or renders) the next one. An album that is also in
  the registry goes to `Lista negra/`.
- The moved names come back under `lista_negra_bandas` in the result, apart from `ya_publicados`.
  A move that fails leaves that album in place, unrendered. With `--carpeta` the list is not
  checked, as the registry is not.
- The file is read on every call, so adding a band needs no restart. Nothing is deleted.
- The service lists by Telegram what was moved ("⛔ Aparté N álbumes de bandas en la lista negra
  (Lista negra/)", up to 10 names and how many more) and, once per album, what could not be moved.
- It matches by band name only: a different band with the same name is blocked too, and that is
  accepted. The notice is the way to see it; move the folder back by hand if it was a namesake.

Albums already on YouTube (added on 2026-12-05). User: "ese resultado, cumple con las palabras claves que
tenemos para descartar", then "Si, hacelo así". The Chromium that takes the search screenshot also reads, in
the same visit, the title, duration and channel of every video result (`leer_resultados`: `a#video-title` and
the first `m:ss`/`h:mm:ss` of the thumbnail time badge, waiting up to 4 s for the durations). YouTube does not
return the same results on every visit: reading only the first screen saw the known full-album video in 3 of 10
visits. So, after the screenshot (which stays as it was), `cargar_mas_resultados` scrolls down until it has
`OBJETIVO_VIDEOS_BUSQUEDA` (40) videos or after `MAX_BAJADAS_BUSQUEDA` (5) scrolls, about 2.5 s more per search,
and the video was seen in 19 of 20 visits. YouTube sometimes serves another layout (`yt-lockup-view-model`, about
1 visit in 20); it is read too, skipping playlists and mixes (their id is not an 11-character video id), so a
"[FULL ALBUM]" playlist never counts. If scrolling fails, what the first read found is kept. A result counts as
"already on YouTube" (`video_del_album`) when its title has the band and the album name as whole segments AND
it says "Full Album", "Full EP", "Full-Length" or "Álbum completo", or
it lasts at least 80 % of the local album's audio. Segments: the title is split on ` - `, `|`, `/`, `:`,
brackets and quotes, the full-album marks and years are removed, and each segment is compared like the registry
(no case, accents or signs). One segment must be the band and another the album, or one segment both. A plain
"contains" match (until the review of 2026-12-05) took a self-titled album for any "Full Album" of the same
band, and "Disco" for "Disco Dos". A metal-tracker release has no folder, so only the title mark counts; an
album whose duration cannot be read (ffprobe fails, odd output) is treated the same way. `verificar` takes
the same screenshot without scrolling or reading the results. `buscar` then moves the album to `Ya en YouTube/` (under `BASE_DIR`, `apartar_album`, nothing is
deleted, no question) and picks another one for the same turn: a discarded album does not use up the turn and
`turnos_cola.tsv` gets a row only for the album offered. One call discards at most
`MAX_APARTADOS_YA_EN_YOUTUBE` (5); at that point the last album found is offered anyway. A release that
cannot be moved is offered too. The result has a new key, `ya_en_youtube`: `album`, `video` (the title),
`duracion` and `destino` (or `error`; a metal-tracker release adds `id_metal_tracker`). A metal-tracker release found
on YouTube is marked `ya_en_youtube` in the metal-tracker registry (never offered again), its cover is deleted and the turn falls back to a
queue album, like when metal-tracker has nothing to offer. Each move (or release mark) is written at once to
`data/agente/ya_en_youtube.tsv` (date, album, video, duration, destination or `metal_tracker:<id>`), before the
next YouTube visit. The service sends one line per new row, "📺 Aparté {album}: ya está en YouTube ({video})",
before the next question, and counts the rows already sent in `servicio.json` (`ya_en_youtube_avisados`).
Reading the file instead of the step result means a `buscar` that dies halfway (restart, time limit) still
gets its moves announced, with the next `buscar`. On the first start (no counter) the rows already there are
not announced again. A move whose row could not be written (full disk, a folder name that is not UTF-8) comes
marked `sin_anotar` in the result and is announced from there. A registry that exists but cannot be read is
skipped that time, without touching the counter, so a read error never re-sends the history. If the results cannot be read (an error,
an unknown layout) the offer goes out as before: screenshot only, nothing discarded. It is a title match,
not proof: a reissue or a namesake is moved too, and the notice is the way to see it.

Prefetching the next offer (added on 2026-12-05). User: "tener como una especie de cache, que ya haya hecho la
busqueda de anticipacion para yo no perder el flujo". `buscar` takes about 4 s and sometimes 45 s, and it used to start
only after an answer. Now, while an offer question is open (`renderizar`, `lista` or `metal_tracker`) and no album
step runs, the service launches the next `buscar` at once (`adelantar_busqueda`). Its `--excluir=` has the folder of
the album on screen plus the list; `--aleatorio` is kept. It runs only behind an offer, never behind `subir`,
`reintentar` or `fin_lista`, and under the same guards as a normal `buscar`: no `limite_canal`, no album pause, no
render, ollama analysis or country-video narration running (a running analysis also leaves the next offer without a
prefetch). It is tried once per open offer, and a restart tries once more. The result is not asked while the offer is
on screen: it is kept in `servicio.json` (`oferta_adelantada`, the `buscar` result without the moved-aside lists,
which are announced as soon as it arrives) and survives a restart. `avanzar_album` asks it, with the same functions
`tras_buscar` uses, as soon as no question is open and the answer step (`eliminar`, `a_censura`, a render...) ended;
if the prefetch is still running when the user answers, the service waits for it (it is an album step) and asks when
it arrives. It is never thrown away: `buscar` already spent the rotation turn and marked the metal-tracker release as
offered, so a held offer is asked even if `/aleatorio` or `/crear_lista` changed meanwhile (the question type
follows the mode at that moment). Before asking, it is checked: a queue album must still be in its folder and not
approved meanwhile (`lista`, `aceptados`); a release must not be downloading (`descargando_metal_tracker`), already
in the queue or in `aceptados`. An offer that no longer holds is dropped and a normal `buscar` follows. With ▶️ the
album that was on screen is asked first (`despues_de_lista`), then the held one. A failed prefetch (`sin_albumes`,
timeout...) holds nothing. While the offer is still on screen it sends no "no albums" question (`fin_lista`), no
"Reintento en 30 min" and no pause: the normal `buscar` that follows the answer repeats it and reports as always.
If the offer was already answered when the failure arrives and nothing holds the queue, it is handled like a
normal `buscar` (notice, pause or `fin_lista`) instead of launching a second full `buscar`. Only the result of
the prefetch process itself is treated this way (`buscando_adelantado` holds that process and is cleared when it
leaves the task list, by any path), so a failed launch never turns the next normal `buscar` into a prefetch.

Short Telegram wait (added on 2026-12-05). User: "siento que me manda los mensajes muy lento". `atender_telegram`
long-polls `getUpdates` for 20 s (`ESPERA_TELEGRAM_S`), so the result of a step that took 0 to 4 s was only
seen up to 20 s later. While a step launched less than `ESPERA_CORTA_DURANTE_S` (120 s) ago is running, the
wait is 1 s (`ESPERA_TELEGRAM_CON_PASOS_S`). After that it goes back to 20 s, so a render or an upload of
hours does not poll Telegram 20 times more. A message from the user always arrives at once either way.

Genre block (added on 2026-12-02): `subir` never uploads an album whose genre contains "porn". On
2026-12-02 the channel got its first Community Guidelines strike, under "Nudity and sexual content":
"En YouTube, se prohíben los audios con contenido sexual explícito". The video was a porngrind album,
"Lesbian Tribbing Squirt - Squirt Development Clinic Princesses", and the title the service built ended
"• [Porngrind] ⟨FULL ALBUM⟩". A day earlier a warning had come for "69 Squad - Depravada Orgia De Sangre •
[Goregrind/Porngrind]", and a previous channel was already terminated. The user approved blocking porngrind.
- The words are in `PALABRAS_GENERO_BLOQUEADO` (`pipeline_agente.py`, `"porn"`), matched without case, so
  Porngrind, Pornogrind, "Porn Grind" and "Goregrind/Porngrind" are all blocked. Only the genre list of the
  metadata `procesar_carpeta` builds is read (DeathGrind, or the audio tags when DeathGrind has none), never
  the band or the album name: a band called "Pornography" that plays death metal still uploads. An album
  with no genre is not blocked.
- The check sits in `subir` right after the metadata is built and before `videos.insert`; nothing is
  uploaded and no thumbnail, pending row or registry row is written. `subir` returns `ok: false`,
  `motivo = genero_bloqueado`, `album`, `genero` (as in the title, "Goregrind/Porngrind"), and `destino`
  or, when the move failed, `error`.
- Nothing is deleted. The folder is renamed to `Lista negra/` next to its root, on the same disk
  (`apartar_album`): `/mnt/Render/Lista negra/` for `Renderizando/`, and `BASE_DIR/Lista negra/` (the
  band blacklist's folder) for `upload_video/`. The trash is not used: it empties itself after 24 h and
  records the album as already published. `Lista negra/` and `Error404/` of `BASE_DIR` are on the NTFS
  drive, and moving the 4K video there from the SSD would be a copy.
- The service sends one notice ("⛔ No subí ... el porngrind está bloqueado desde el strike del
  2026-12-02. Moví la carpeta a ... y no la borré. Sigo con el próximo.") and asks nothing, since trying
  again never changes the genre. If the move failed, the notice says so, and the album is added to
  `rechazados` so it is not checked or offered again while it sits in `Renderizando/`.
- The genre is only known at upload, so such an album is still rendered once. To skip the render of a
  band, add it to `lista_negra_bandas.txt`. `3. subir_video_API.py`, run by hand, does not read this rule.

Queue order: one album from the most downloaded band, one in today's order (added on 2026-12-03).
`buscar`, outside random mode, alternates the album it offers. The user chose it on 2026-12-03,
"Alternar (Recomendado)", whose option text read: "De cada dos discos que ofrece, uno es el de la
banda más bajada en metal-tracker y el otro sigue el orden de hoy (el más nuevo). Así el canal
compara cuál rinde más, y no se llena de bandas grandes, que son las que traen más reclamos." The
albums still come from DeathGrind as always; metal-tracker only ranks the queue bands.
- The popularity file is `RUTA_POPULARIDAD_BANDAS` (`config.py`), `data/senales/popularidad_bandas.json`,
  written by `python -m senales metal-tracker bandas`: `{"actualizado": ISO, "bandas": {<clave_banda>:
  {"banda", "descargas", "lanzamientos", "estilo", "consultada"}}}`, where the key is
  `registro_publicados.clave_banda` (the same one the band blacklist uses). `buscar` reads it on every
  call (`leer_popularidad_bandas`), like the blacklist, so a new file needs no restart. Only bands with
  `descargas` greater than 0 count.
- The popular order (`siguiente_sin_publicar(popular=True)`) puts first the albums of bands with
  `descargas` > 0, the most downloaded band first. The sort is stable: within the same downloads, and
  for every band without data, the order is today's (`01_limpieza_de_impurezas`, `Album/`, `EP/`, newest
  year first). The skipped and set-aside albums work as always, in this order: one in the `--excluir`
  list is skipped, one of a blacklisted band goes to `Lista negra/`, and one already in the registry goes
  to `Ya publicados/`. A popular band's album that is set aside does not use up the turn: the next one in
  the popular order is offered.
- The turn lives in `data/agente/turno_cola.json` (`{"turno": "popular"}` or `"nuevo"`). A missing or
  unreadable file means "popular". `buscar` runs in a new process each time, so the turn is always read
  from the file: nothing stays in memory. Every time `buscar` returns an album it flips the turn and
  saves it (temporary file and rename), all under the same `origenes` lock as the choice, so two
  `buscar` at the same time never read the same turn. With no album to offer (`sin_albumes`) the turn is
  not used up.
- Each offered album adds a line to `data/agente/turnos_cola.tsv` (no header, tab separated): the date
  in ISO with the time zone, the slot (`popular` or `nuevo`), the downloads of its band (0 if unknown)
  and the album folder name. It exists to compare the views of each slot later. The slot is `popular`
  only when it was the popular turn and the band of the chosen album has downloads; a popular turn that
  found no known band (or the turn of today's order, even if its band is known) is `nuevo`. A turn or a
  record that cannot be written does not stop the offer: `buscar` prints why and goes on.
- The result of `buscar` gains `turno` (the slot above; it is absent in random mode) and
  `descargas_metal_tracker` (the downloads of the band of the album, or `null`; always `null` in random
  mode).
- The question of an album with `turno` = `popular` shows one more line under its name, "🔥 Popular en
  metal-tracker: 1.234 descargas" (a dot as the thousands separator; "1 descarga" for one). The
  downloads are saved in the question (`descargas`, in `servicio.json`) and in `despues_de_lista`, so
  the line survives a restart, the question that `/crear_lista` sends again and the one asked again
  when the list ends. Every other question (today's order, random mode, no data) is the one of
  always, byte for byte.
- Third turn, `metal_tracker` (added on 2026-12-04). User: "quiero empezar ya a descargar en metal traker y que
  me empiece a preguntar en el bot de telegram, recuerdo que tienen que ser albumes mas recientes para no perder
  tiempo y tambien tiene que hacer igual de las busquedas como en deathgrind osea las busquedas en youtyube". They
  chose "Un turno más (Recomendado)": the rotation is popular → nuevo → metal_tracker, and ⬇️ Descargar goes
  straight to rendering and uploading.
  - On that turn, `ofrecer_metal_tracker` asks `fuentes.metal_tracker.siguiente_candidato`. It walks the newest
    listing and takes the first release that passes these filters:
    - released this year or the previous one;
    - a style in `generos_activos.txt`, never "porn";
    - "320 mp3" or FLAC (no YouTube rips, VBR fakes or video);
    - not published, not of a blacklisted band, not already in a queue folder;
    - not already offered, skipped or downloaded (`data/agente/metal_tracker_ofrecidos.json`).
  - It saves the cover to the captures folder and runs the same YouTube search as a queue album, with the
    name "Banda - Álbum (año)" (`capturar_busqueda` only uses the folder name). It records the id as offered.
  - With nothing to offer, or with the site or the network down, it says why and offers a queue album as
    `nuevo`; the turn moves on to popular.
  - The question has only ⬇️ Descargar and ⏭️ Saltar. Saltar runs `saltar_metal_tracker --id N` and the next
    offer comes.
  - Descargar runs `descargar_metal_tracker --id N`, which:
    1. loads `.env` like `subir`;
    2. reads the release page;
    3. logs in with `METAL_TRACKER_USUARIO` and `METAL_TRACKER_CLAVE`, and fetches the .torrent. If the site
       answers with an HTML page that is not the login page, what the page says goes to the step log and
       the .torrent is asked once more after a minute (`ESPERA_REINTENTO_TORRENT_S`). Added on 2026-12-05:
       the site sent such a page once, and 15 minutes later the same request brought the .torrent;
    4. hands the .torrent to the user's qBittorrent (servarr container, Web API at `QBITTORRENT_URL`, category
       `metal-tracker`, `/mnt/Entretenimiento` seen as `/data`). The ratio and seeding-time limits are 0 with
       action Stop: sharing stops when the download completes (the tracker's rules ask for no ratio);
    5. when it completes, removes the torrent (keeping the files) and moves `metal-tracker/Banda - Álbum (año)`
       to the first render source, because `renderizar` only takes albums from `DIRS_ORIGEN_RENDER`. The
       files come out of every folder that is alone in the one above it: metal-tracker packs its torrents
       as `Banda (País)/Año - Álbum/`, and the render only looks for audio at the top of the album
       folder (fixed on 2026-12-05, on the first download that completed);
    6. then the album renders and uploads like an approved queue album. In list mode it joins the list
       instead, like ➕, and renders with ▶️. The question and the download notice say so. The mode that
       counts is the one when the download ends, as for an accepted censorship. Added on 2026-12-05,
       after "ahorita estoy en modo lista? osea aun estoy creando la lista": the download rendered and
       uploaded right away, outside the list.
  - With no progress for 30 min (no seeds) or after 6 h, it gives up, removes the torrent and cleans up a partial
    download. Paused or stopped torrents never count as stalled. Nothing that may hold the album is deleted:
    - a torrent at 100 % whose files are not in the host folder (`sin_archivos`, a wrong container path) stays in
      qBittorrent;
    - an `error` or `missingFiles` state seen 3 polls in a row keeps the folder;
    - a timeout at 100 % keeps the folder.
    A failure is told in one line, with the folder where the download stayed when there is one, and the next offer
    comes. The id stays recorded, so it is not offered again.
  - The question sends the YouTube capture first, then the cover with the release data (callback data
    `descargar:<qid>` and `saltar:<qid>`). It is kept in `servicio.json` like the other questions. If the
    service restarts while a download runs, it says so and does not launch it again. The torrent may still be in
    qBittorrent, under category `metal-tracker`.
  - Known gap: `avanzar_album` launches `buscar` only when `siguiente_album()` finds a queue album. With the
    queue folders empty, no release is offered even on its turn.
- Unchanged: `/aleatorio` (`buscar --aleatorio` ignores the popularity, does not read or flip the turn
  and records nothing) and `renderizar` without `--carpeta` (it picks the next album in today's order,
  with no alternation and no record), and so does `renderizar --carpeta`. With no popularity file (or an
  unreadable or malformed one) the order is today's and nothing fails; the turn still flips and the
  records say `nuevo` with 0 downloads.

`eliminar` never deletes: added on 2026-11-11, after two albums that were not on YouTube were
deleted by a mistaken press (the drive is NTFS and had no trash). It renames the album into
`Papelera/<date>-<id>/` next to its root, on the same disk (`BASE_DIR/Papelera` for the source
folders and `upload_video/`, `/mnt/Render/Papelera` for `Renderizando/`), with an `origen.json`
that says where it came from and when. "↩️ Deshacer" runs `restaurar --papelera <entry>`: it
first removes from the registry only the row `eliminar` added (same name, origin `eliminar`; a
`canal` or `subir` row stays), then renames the album back. It never overwrites a folder that is
already in its place (`ya_existe`), and an entry already emptied answers `ya_no_esta`.
`restaurar` and `buscar` share the `origenes` lock, so a `buscar` running at that moment never
sees the album back with the old row (it would move it to `Ya publicados/`). The service runs
`vaciar_papelera` once an hour (the first, one hour after it starts): entries older than 24 h
(`PLAZO_PAPELERA_S`) are deleted, and their notices lose the Deshacer button. A trash that
cannot be emptied is reported once. The same `restaurar` and `vaciar_papelera` also handle the
trash of the user's own videos (see "Own videos" below).

"🔞 Censurar" (added on 2026-11-13, after YouTube warned the channel about an explicit painted
cover) moves the album to `BASE_DIR/Censura/` (`a_censura`, `DIR_CENSURA`) and the next question
comes right away: the analysis runs apart and holds back nothing. `censurar --intento N` asks the
local Qwen 3.6 (`MODELO_CENSURA`, ollama at `OLLAMA_HOST` or `localhost:11434`) two questions about
each piece of the cover: where a penis, testicles, a vulva, an anus or a female nipple are, painted
or drawn ones too; and where there is gore: exposed organs or entrails, severed body parts,
severed heads, dead or mutilated faces and corpses, painted, drawn or photographed (gore added on
2026-11-13: "tambien aplica para imagenes gore o cadaveres reales, no solo sexuales"). Heads and
faces are named since 2026-12-05: without them one of the four heads of a photographed gore collage
was never detected. Their labels ("severed head", "dead or mutilated face") count as corpses
(`ETIQUETAS`), so on a drawn cover they are never covered whole, and the second look below drops
the face of a living person. A label that also names blood or a wound ("bloody face", "head
wound") stays blood or a wound, which is never covered. The two go apart because one question for both found
fewer sexual zones on 2026-11-13. The question lists what was found in Spanish (`etiqueta_legible`:
"pezón", "vísceras", "cadáver"...).
- Blood, wounds and boxes labeled only "gore" are not covered or listed (`se_tapa`), even when an
  earlier attempt saved them. Changed on 2026-12-04: on Implied - Life To Die the model boxed
  "blood" over half the cover and every attempt came out all black, title and logo included. The
  user: "yo solo quiero que censure esto", the naked, opened torso.
- `OLLAMA_HOST` is read as the ollama CLI reads it: with no scheme and no port it goes to port
  11434.
- Attempt layout (changed on 2026-12-04, see "More precise" below): attempt 1 sends nine
  overlapping 3×3 pieces (45 % of the side each) plus the whole cover; attempt 2, sixteen 4×4
  pieces (35 %) plus the whole cover. NudeNet found nothing on the two painted covers tried on
  2026-11-13; Qwen found one of them only in the pieces.
- Since 2026-12-05 every attempt up to the sixth cuts the cover another way (`REJILLAS`: 3×3 at
  45 %, 4×4 at 35 %, 5×5 at 28 %, 3×3 at 55 %, 4×4 at 42 %, 5×5 at 33 %), then the list starts
  over. The model answers at temperature 0, so with one grid for attempt 2 and later, "🔁 Volver a
  analizar" returned the same boxes however many times it was pressed. The user, on attempt 6 of a
  gore collage whose heads stayed visible: "Mejora este, porque mas que le doy en volver analizar
  sigue haciendo lo mismo". A 5×5 attempt took 92 s with the GPU free.
- Each box grows by `MARGEN_CENSURA` (15 % of its width and height on every side), but never more
  than 2 % of the cover's short side (`MARGEN_CENSURA_TOPE`), so a tall box over a torso does not
  reach the logo or the title. Each box is filled solid black on its own: never blur or pixelation,
  which a classifier sees through. Boxes are no longer merged into the rectangle around them (two
  boxes in a diagonal covered everything in between); boxes that touch still leave no gap, and they
  count as one zone in the message. A corpse box gets no margin at all.
- The margin never covers lettering (`buscar_texto`, `texto_de_censura`). When an attempt has
  something to cover, a third question asks once for the whole cover where the band logo, the album
  title and any other text are, and the answer is kept in `letras.json` for the next attempts. Inside
  those boxes only a sexual box the model gave (before the margin) is painted, so a genital under a
  letter is still covered. If that answer cannot be read or the call fails, the attempt still
  covers as before and the next attempt asks again. Added on 2026-12-04. On Chainsaw Dismemberment -
  Exquisite Corpse the corpse box started just below the title, and its margin covered the title.
- Since 2026-12-05 the question tells the model that metal logos are often stylized, spiky,
  dripping or hard to read. Without that sentence it missed the logo on 3 of 8 real covers
  (Blastocystia - Murder Circus, Implied - Life To Die, Filleted Whore); with it, it found the logo on
  all 8. The `texto.json` written by the old question is not read, so those albums ask again.
- Corpse and viscera boxes never cover lettering (`tapar`): the text boxes are cut out of them.
  Added on 2026-12-05, after "Mejoralo" on Blastocystia - Murder Circus: the corpse box over the
  lower half covered the title and the advisory label.
- A corpse or viscera box with at least 90 % of its area inside one of those text boxes
  (`son_letras`, `FRACCION_EN_LAS_LETRAS`) is the lettering itself: it is neither painted nor named
  in the question, so no thin black strip is left beside the letters. It stays in
  `confirmadas_N.json` and is left out again on each attempt. Sexual boxes are always painted, even
  entirely inside the lettering: a nipple left visible costs a strike, an extra box over a letter
  does not. Added on 2026-12-05, after the user's report "Aqui esta censurando el logo". On
  Detrimento - EP 2018 the model took the spiky logo for "severed body parts", and the two boxes, 97 %
  and 100 % inside the logo, covered it entirely. In the other stored analyses no box was even 50 %
  inside the lettering.
- A text box larger than half the cover (`TOPE_LETRAS`, `letras_creibles`) is ignored, for the cut
  and for the 90 % rule alike: with one, a wrong answer would leave every corpse under it visible and
  unnamed. On 8 real covers the largest one, logo and title together, was 37 %. Added on 2026-12-05,
  from the review of this change.
- The candidate and its boxes live in `data/agente/censura/`: nothing changes inside the album
  folder until Aceptar. An analysis stops after 25 min (`PRESUPUESTO_ANALISIS_S`); the photo
  question, every detection, every confirmation, every second look and the lettering question
  count against it.
- A piece where either reply cannot be read does not drop the other boxes, but it is counted:
  `censurar` returns `pedazos` and `sin_leer`, and if no reply can be read the attempt fails. A
  reply with items but no usable box counts as unreadable, not as "nothing to cover"; a bare
  object (no list around it) counts as one box. A reply whose JSON is cut off, has a stray comma
  or is followed by a second value is unreadable too: no box is taken from inside it.

More precise (2026-12-04). The user, after the six open questions came out wrong (the black covered
most of Tranq Wound, Holy Co$t, Chainsaw Dismemberment and Malignancy; on Waifu Smashed the explicit
parts stayed visible): "Es que no censuraron bien, puedes volver analizarlos y volver a preguntarme
pero esta vez que sea mas preciso". Whole-body "corpse" boxes and genitals hallucinated in one piece
(kept forever by every later attempt) were the cause. Now:
- Photo or art (`PROMPT_FOTO`, `es_foto`): asked once per analysis, on the whole cover. An answer
  that cannot be read counts as a photo: when in doubt, cover. Since 2026-12-05 photographed props,
  sculptures, masks, dolls and special-effects makeup count as a photo. Asked only about "real
  people", the model called a photographed prop head "art", so its corpse box was dropped before
  confirmation and the head was never covered, attempt after attempt.
- Each detected box is sorted by its label (`categoria_de`): sexual (penis, testicles, vulva, anus,
  nipple, genitals, and any label it does not recognize), visceras, or cadaver (corpses and severed
  parts). Blood, wounds and "gore" are never covered. A box already covered by an earlier box of
  the same category is not confirmed again (`zona_cubierta`). For a sexual box that means lying inside
  the earlier box's confirmation crop, since only what is tightened in that crop gets covered. Viscera
  and corpse boxes also cover the detected box itself, so a later one is skipped only when it lies
  inside the earlier detected box. A box that sticks out is confirmed, however much they overlap.
- Confirmation (`confirmar_caja`, `PROMPT_CONFIRMAR`): one call per box, on a crop centered on it,
  twice its size per side and at least 25 % of the cover's short side. The model must see the thing
  clearly and gives a tight box in the crop. Sexual: only the tight boxes are covered; none means the
  detection was false. Visceras and cadaver: the model only says yes or no, and the covered boxes
  are the detected one plus the tight ones. An answer that cannot be read keeps the detected box,
  plus the boxes skipped because they fell in its zone, and each one counts in `sin_confirmar`. A final box is dropped only when it lies inside one already kept of the
  same category. A box that sticks out is kept, so no confirmed area is left uncovered. Until
  2026-12-04 an overlap above half (IoU > 0.5) dropped it, and the review of that day showed a band
  of a confirmed corpse left visible.
- Second look (`que_hay_en`, `PROMPT_CLASE`, added on 2026-12-05): every confirmed box is shown to
  the model once more, on a crop four times the box and at least half the cover's short side
  (`CONTEXTO_SEGUNDA_MIRADA`) with the box framed in red, and the model picks what is inside from a
  closed list. The box is covered only when the pick is something that gets covered
  (`GRUPO_DE_LA_CLASE`): a penis, vulva, testicles, an anus or a female nipple, or a severed head, a
  dead body, organs or a bloody, wounded or murdered person. It counts even when it belongs to the
  other group: a corpse box whose pick is "penis" stays (when in doubt, cover). A mouth, a tattoo,
  other skin, a living person, lettering, an object or a texture drop the box. An
  answer that cannot be read, or names something outside the list, keeps the box and counts in
  `sin_confirmar`. The same box already dropped in its category is not asked again. Boxes whose
  confirmation could not be read are kept without this look, as before. Why: the confirmation
  alone accepted lips and a tattooed logo as a vulva (a shoulder photo came out almost all black,
  with a box inside the logo), and once photographed props counted as photos, corpse boxes over
  living people, lettering and textures were confirmed too. Without the mouth, tattoo, skin and
  bloody-person choices the model picked the closest of the others, and on the confirmation's
  tighter crop (twice the box) it called the skin of that shoulder a nipple and a penis. On the
  covers measured on 2026-12-05 the shoulder photo came out clean, the heads of the two gore photos
  were covered with their logos and titles clean, and the explicit parts of the drawn references
  stayed covered. It costs one more call per kept box.
- Corpses. User's answer: "Real entero, dibujo no (Recomendado)". Its option text: "Un cadáver
  fotografiado (como Chainsaw) se tapa entero, con una caja ajustada y sin margen. En pinturas y
  dibujos nunca se tapa el cuerpo entero, solo genitales, pezones, ano y vísceras abiertas." So a
  cadaver box is a candidate only on a photo, and is painted as it is, with no margin. On art it is
  dropped without asking.
- Accumulation: each attempt writes only its confirmed boxes to `confirmadas_N.json`
  (`[label, x1, y1, x2, y2, category]`), and a new attempt adds those of `confirmadas_1..N-1`, so the
  censorship still only grows, but only with what was confirmed. The `cajas_N.json` of the old
  analysis hold unconfirmed boxes and are never read again (Aceptar still takes an old analysis as
  done, so a question left open before this change can be accepted).
- `censurar` returns the same keys as before plus `foto` and `sin_confirmar`.

When it ends, the original comes as a photo and then the censored one, with "✅ Aceptar",
"🔁 Volver a analizar" (the next attempt) and "🗑 Eliminar". With nothing found, the question
says so and Aceptar keeps the cover as it is. With pieces that could not be read, the question adds
"⚠️ N de M pedazos no se pudieron leer: puede quedar algo sin tapar", and with nothing found it says
"no encontré nada que tapar en lo que pude leer" instead. A failed analysis asks with the reason,
and there "🔁 Volver a analizar" repeats the same attempt. When an earlier attempt of that album
did succeed, and when Aceptar itself fails (a folder with that name in the origin, a rename that
fails), the question also carries "✅ Aceptar" (`censura_reintentar`): it applies the last
censorship sent, without running the model again. Aceptar (`aceptar_censura`) writes the censored
cover as `cover.png`, so `elegir_portada` picks it for the render, the background and the
thumbnail; the old cover goes to `originales/` under `data/agente/censura/` and is never deleted.
`aplicada.json` keeps the sha256 of the candidate it applied: a second Aceptar after a failed move
does not apply that one again, but it does apply a newer candidate from a later analysis, and the
list of saved originals keeps growing.
The album then goes back to the folder it came from and joins `aceptados`, as with "Renderizar y
subir", or `lista` if list mode is on at that moment. Eliminar sends it to the trash, and
"↩️ Deshacer" puts it back where it was before Censurar, so it is asked again. None of these
questions holds back the queue, and the steps (`censura` in `servicio.json`) are taken up again
after a restart. If the restart comes after `eliminar` moved the album but before the service read
the result, the service finds its trash entry (`entrada_de_papelera`) and still sends the notice
with "↩️ Deshacer".

The model takes about 17 GB of VRAM (an ollama model made a render fail on 2026-11-03), so an
analysis and a render never run together: `renderizar` returns `analisis_en_curso` and `censurar`
returns `render_en_curso`. The service runs one analysis at a time, never while another session's
`censurar` runs (`analisis_en_curso`), and waits only for the render in progress, not for the whole
list; the next render waits for the analysis. The model is
unloaded after each analysis, and if it stays loaded the service says so.

The country-video narration (`video_pais_tts.py`, VoxCPM2, about 8 GB of VRAM) holds the GPU too.
While it runs, `renderizar` and `censurar` return `narracion_en_curso`, and the service starts
neither: an accepted album renders, and a queued analysis runs, when the narration ends. Neither
result sends a Telegram notice. `video_pais.narrar` already refused to start during a render or an
analysis. Added on 2026-12-03, before re-narrating six country videos in seven languages (about
14 hours of GPU): the service did not know the voice model existed.

Other programs can hold the GPU too, such as a Blender render from another project. `censurar`
returns `gpu_ocupada` in four cases:

- Before loading, too little VRAM: `nvidia-smi` reports less than `VRAM_LIBRE_CENSURA_MIB`
  (15 400 MiB) free (`vram_libre_mib`). VRAM the model itself already holds counts as free
  (`vram_en_uso_mib`): after a restart in the middle of an analysis, the model stays loaded for a
  few seconds.
- Before loading, a compute (CUDA) process holds `VRAM_PROGRAMA_PESADO_MIB` (2 048 MiB) of VRAM or
  more (`programas_pesados_en_gpu`, from `nvidia-smi --query-compute-apps`). Ollama is not counted:
  its runner is `/usr/lib/ollama/llama-server`, so the whole name is checked. The Blender render of
  2026-12-05 held about 2 900 MiB; the biggest desktop program, Brave, 1 162 MiB. nvidia-smi lists
  only compute processes: a graphics-only render (EEVEE) or a game is left to the next check.
- Before loading, the GPU is busy: over ten readings one second apart (`uso_gpu_pct`, the busiest
  GPU in each), the average is `USO_GPU_CENSURA_PCT` (50 %) or more, or the peak is
  `PICO_GPU_CENSURA_PCT` (80 %) or more. The desktop with a 4K video looping and the browser
  averaged 23 % with a peak of 47 % in 40 readings.
- After loading: `ClienteOllama.cargar` loads the model without a question and reads `/api/ps`. If
  `size_vram` is below `FRACCION_GPU_CENSURA` (80 %) of `size`, the model is unloaded. If
  `/api/ps` cannot be read, the analysis goes on.

If `nvidia-smi` cannot be read, none of the checks before loading stops the analysis.

The held VRAM and the peak cover the pauses of a render: the GPU sits almost idle while the scene is
built between frames, and 0, 0, 0, 100, 100 averages 40 %. The average covers an even load that never
peaks. Both came from the review of the change. Blender left open after a render, with its scene still
in VRAM, also holds the analysis: the notice names the program and its VRAM, so closing it lets the
analysis run.

A smaller part of the model on the CPU only makes the analysis slower. Measured on 2026-12-05 with
the service stopped and another program holding VRAM: with 17 531 MiB free the model fits whole
(15 473 MiB); with 16 925 MiB, 91 % goes to the GPU and each question takes 1.7 times longer; with
15 410 MiB, 83 % and 3.5 times longer. In all three the system latency did not change. Before that
day the threshold was 18 400 MiB with the whole model in the GPU, and the analysis waited even when
200 MiB were missing ("es increible que por poco no quiera trabajr, no importa que la compu vaya un
poco lenta, solo que no se apague o se trabe"). What froze the computer was the model next to a
Blender render, and the held VRAM and GPU use checks cover that case.

A model left loaded after a failed unload is reported ("sigue cargado en la GPU"), even when the
analysis stays queued waiting for the GPU. While that failure repeats, the notice goes out at most
once an hour (`AVISO_MODELO_CARGADO_S`) instead of on every 5-minute retry. A clean unload ends the
streak, so the next failure is reported right away.

The service keeps the analysis queued and tries again every `ESPERA_GPU_CENSURA_S` (5 min). It sends
one Telegram notice per wait, not one per try. Added on 2026-12-05, after "cuando le pongo censurar
la computadora se empieza a poner super lenta":

- With a Blender render holding the GPU, Ollama put the model 84 % in the GPU and 16 % in the CPU.
  It used all 8 physical cores, the VRAM was almost full, and a single question took more than 300 s.
- The first threshold, 18 400 MiB, was measured that day. With 15 797 MiB free, Ollama put 13 667 of
  the model's 16 267 MiB in the GPU and left 2 600 out.
- Later that day, with the service stopped and no render, 83 % in the GPU took 4.6 s per question
  on average instead of 1.3 s. The 300 s came from sharing the GPU with the render, not from the
  part on the CPU, so the threshold went down to 15 400 MiB and the GPU use check was added.

```bash
journalctl --user -u publicar-albumes -f         # what the service is doing
systemctl --user restart publicar-albumes        # after changing the code
```

Each step is a `pipeline_agente.py` subcommand that prints one JSON line;
logs, screenshots and state go to `data/agente/` (gitignored). A video id that starts with "-"
(YouTube gives some) goes as `--video-id=<id>`: written apart, argparse reads it as another
option and the step ends with "expected one argument". The service does it by itself.

```bash
env/bin/python pipeline_agente.py buscar [--aleatorio] [--excluir NAME]...  # next album (or a random one) (cola, Album/, EP/), skipping the excluded ones, without rendering: its folder, cover and YouTube search screenshot; already published ones → Ya publicados/, blacklisted bands → Lista negra/; outside `--aleatorio` it alternates the most downloaded band and today's order (see "Queue order"): the JSON adds `turno` (`popular` or `nuevo`; absent with `--aleatorio`) and `descargas_metal_tracker` (int, or null)
env/bin/python pipeline_agente.py renderizar             # next album (cola, Album/, EP/) → Renderizando/; already published ones → Ya publicados/, blacklisted bands → Lista negra/
env/bin/python pipeline_agente.py verificar --carpeta "<dir>"  # audio/duration/4K checks, screenshot + YouTube search screenshot
env/bin/python pipeline_agente.py subir --carpeta "<dir>"      # private upload, mid-video frame as thumbnail, then deletes the album folder; a porngrind genre uploads nothing and moves the folder to Lista negra/ (genero_bloqueado)
env/bin/python pipeline_agente.py eliminar --carpeta "<dir>"   # moves the album folder to the trash of its disk without uploading (already published); a direct child of Renderizando/, upload_video/ or a source folder
env/bin/python pipeline_agente.py restaurar --papelera "<entry>"  # puts back an album that eliminar moved to the trash and removes its eliminar row from the registry
env/bin/python pipeline_agente.py vaciar_papelera  # deletes the trash entries older than 24 h, albums and own videos (the service runs it every hour)
env/bin/python pipeline_agente.py siguiente_original [--excluir FILE]...  # the next own video to offer (finished lyric video or old "(Letra)" file), skipping the discarded and the already uploaded; or sin_originales
env/bin/python pipeline_agente.py subir_original --archivo FILE  # private upload of an offered own video + pending row for programar; the file stays where it is
env/bin/python pipeline_agente.py papelera_original --archivo FILE  # moves an own video that YouTube already processed to the trash of its disk (24 h, ↩️ Deshacer)
env/bin/python pipeline_agente.py a_censura --carpeta "<dir>"  # 🔞 Censurar: moves the album (a direct child of a source folder) to Censura/
env/bin/python pipeline_agente.py censurar --carpeta "<Censura/dir>" --intento N  # asks the local Qwen what to cover and writes the censored candidate outside the album (never during a render)
env/bin/python pipeline_agente.py aceptar_censura --carpeta "<Censura/dir>"  # makes the candidate the album cover, keeps the original and moves the album back to where it was
env/bin/python pipeline_agente.py programar --video-id ID --esperar  # claim check → monetization on (if ACTIVAR_MONETIZACION) → public now / first free moment, or +2 years if claimed
env/bin/python pipeline_agente.py eliminar_video --video-id ID [--retirado]  # deletes the video from YouTube (irreversible; the service only runs it from a Telegram button); --retirado skips the existence check for a video YouTube removed as a copy
env/bin/python pipeline_agente.py impugnar --video-id ID [--sin-enviar]  # disputes every claim of the video in Studio (a legal statement in the user's name); --sin-enviar fills the first form and closes it without sending
env/bin/python pipeline_agente.py impugnar_con_ventana --video-id ID [--video-id ID]... [--sin-enviar]  # the same for several videos, in one visible Brave window that waits for the user to pass "Verifica que eres tú"
env/bin/python pipeline_agente.py apelar [--sin-enviar] [--limite N]  # appeals age restrictions and limited ads in Hebrew (in the user's name); --sin-enviar fills one form of each kind and closes it
env/bin/python pipeline_agente.py seguir_impugnaciones  # reads /claims of the disputed videos and reports what changed (read-only)
env/bin/python pipeline_agente.py mapear_canal  # reads /claims of every video parked by a claim and sorts them; lists the private videos with no date (read-only)
env/bin/python pipeline_agente.py estado [--esperar-render]  # unscheduled uploads, rendered albums awaiting approval, render running
env/bin/python pipeline_agente.py sembrar_publicados  # loads the channel titles (1 quota unit per 50 videos) and the albums the service deleted or uploaded into the published registry
```

Scheduling: the videos stay at least one hour apart. An unclaimed video is
made public right away when no other video was published or is scheduled
less than one hour from now (published times come from the newest page of the
channel's uploads, scheduled ones from the API and `programados.jsonl`);
otherwise it is scheduled for the earliest moment that keeps one hour from
every published or scheduled video. Claimed videos go two years ahead, on the
first free hour, and monetization is not attempted for them.
`programar --reclamo no` keeps the date it already gave the video as an unclaimed one
(`fecha_ya_programada`) and says "ya estaba programado para ..., no lo muevo".
- That date is still in the future, and the video's last `programados.jsonl` row has no claim and
  the same date YouTube has. On 2026-11-14 that held for 38 of the 39 parked videos; the other one
  had been moved since.
- This was added on 2026-11-14: `mapear_canal` and `seguir_impugnaciones` freed the same video,
  and the second run moved it from 11-14 13:00 to 11-16 21:00, because its own date counted as
  taken.
- A video parked by a claim is not kept, even when its date is less than a year away: its last row
  has the claim. It still goes into the queue.
- Monetization is still attempted, since the run that set the date may have failed at it.
- The date is read again inside the `programar` lock, so a run that waited for the lock does not
  move a date another run has just set.

No unclaimed video goes public before `NO_PUBLICAR_ANTES` (`config.py`, a date at local
midnight; currently `None`, so there is no embargo).
- Until that day `programar` schedules the video, private, for the first moment from that
  midnight that keeps one hour from every other video. The upload notice then says
  "programado para ...".
- This holds for every path through `programar`: a new upload, a video freed from its claim, and
  "▶️ Programar" on a private video with no date.
- This was added on 2026-11-16 ("2027-01-06"), after the channel got a nudity strike and a
  copyright strike on the same day. It was removed on 2026-11-30, when the service moved to a new
  channel (see "Channel" below).
- Once the day has passed it changes nothing, and `None` removes it.
- `3. subir_video_API.py`, run by hand, does not read it.

Channel. Since 2026-11-30 the service publishes to `UCq7P63C7hEXTbBajaE99Y1Q`
(@DanielBanariba-c8t), on a different Google account. YouTube suspended the previous
"Daniel Banariba" channel: every token got 403 `authenticatedUserAccountSuspended`.
- The new channel is also named "Daniel Banariba", so check any new token with
  `channels.list(mine=True)` against that id, never against the name.
- Studio uses the Brave profile "Profile 1", which is signed in to the new account. `.env`
  carries `PLAYWRIGHT_PROFILE_NAME=Profile 1`, with no quotes: `cargar_env` does not strip them.
- Signing out of that profile breaks every Studio step.
- `token_upload_1` and `token_upload_2` cannot be authorized with the new account. Their Google
  Cloud projects are in testing mode, which blocks any account that is not a test user
  (Error 403 `access_denied`) and expires tokens after 7 days. The other 3 upload and 5
  playlist credentials are enough.
- The old channel's state, which describes videos and playlists that no longer exist, is in
  `data/agente/canal_suspendido_2026-11-30/`:
  - `programados.jsonl`, `impugnaciones.json`, `apelaciones.json` and `mapeo_canal.json`;
  - `pendientes.json`, with 5 videos the old channel uploaded that were still waiting to be
    scheduled. Left in place, `programar` relaunched them on every start and sent one ❌ each:
    the API no longer finds them, and Studio does not report them as gone;
  - the playlist cache and checkpoint;
  - a copy of `servicio.json` taken before its 35 video questions were removed.
- The old tokens are in `credentials/canal_suspendido_2026-11-30/`.
- `rechazados` was kept. The rest of the old channel's state was moved out the same day:
  - The registry rows with origin `canal` and `subir` (2527) were removed. They named videos of
    the closed channel, and `buscar` kept moving those albums to `Ya publicados/` (Mutilated By
    Zombies was the first notice). The full registry is backed up in the folder above.
  - The 451 `eliminar` rows stay: they are the user's own "🗑 Eliminar (ya está publicado)".
  - The 25 albums in `Ya publicados/` no longer matched any row and went back to `Album/`.
  - `subidos` in `servicio.json` now only holds uploads to the new channel. With the 522 old
    names, `sembrar_publicados` (which reads that list) would have written them back as `subir`
    rows.

Own videos (added 2026-12-01). Besides albums, the service asks by Telegram whether to upload a
video the user made himself, to empty the hard drive little by little. Asked on 2026-11-30 "tambien
que me salga como pregunta si quiero subir algunos de los videos originales miso, osea los videos
liricos, y el video de los conciertos en vivo para ir vaciando poco a poco el disco duro".
- Which files are offered (`candidatos_originales`, roots in `config.py`: `DIR_LYRIC_VIDEOS`,
  `DIR_LETRAS_VIEJAS`):
  - A finished lyric video: for each folder `~/lyric-videos/songs/<slug>/`, only the file
    `out/<slug>.mp4`. Drafts, `.whatsapp`, `.v1…`, `pre-…` copies and `out/reels/` are never
    offered. Title = first non-empty line of `<slug>/work/youtube-description.txt`; description =
    the rest, without the blank lines at its start. A song with no video, no such file or no text in
    it is not offered (nothing is uploaded with an invented title).
  - An old lyric video: each `* (Letra).mp4` directly inside `~/Downloads/DIsco Duro de 500GB/Daniel
    Banariba/`. Title = the file name without `.mp4`; description empty.
  - Concerts are never offered, and neither is any other folder. On the arsenal-media concerts the
    user said "Aleja eso, eso no tiene nada que ver con el canal"; the commercial concerts
    (`Videos/Conciertos`: AC/DC, Metallica…) are out too. `subir_original` uploads only a file that
    `candidatos_originales` lists, so a path put by hand in `--archivo` cannot send one.
  - Title and description follow the channel rule of `3. subir_video_API.py`: `<` and `>` become
    `‹` and `›` (YouTube rejects them), the title has at most 100 characters and the description
    at most 5000 bytes.
- The question (type `original`) shows the title, the file, its size and the start of the
  description, with "⬆️ Subir" and "🚫 No subir". It is asked one at a time: no other question is
  asked while one is open or one of these videos is being uploaded. It does not hold back the album
  flow (it is not in `PREGUNTAS_QUE_FRENAN`) and an album question and an own-video question can be
  open together. With nothing to offer (or no root folder present) the service looks again after an
  hour (`INTERVALO_ORIGINALES_S`).
- "🚫 No subir" is saved in `originales_descartados` (`servicio.json`) and passed back to
  `siguiente_original --excluir=...` on every search, also after a restart: it is never asked again.
- "⬆️ Subir" (`original` in `servicio.json`: file, title, `paso`, video id):
  1. `subir_original` uploads it private and writes the pending row (`pendientes.json`, no album) and
     `data/agente/originales_subidos.json` (file → video id, title, time). It does not touch the
     published registry (`ya_publicados.tsv`): its names are not album names, and `buscar` must not
     compare them. A file in `originales_subidos.json` is never offered again, not even one that
     "↩️ Deshacer" put back.
  2. The usual `programar --video-id ID --esperar` (processing wait, claim check, monetization,
     publish or schedule). Its claim, copy and dispute questions work as for an album.
  3. When `programar` ends well, YouTube has processed the video and `papelera_original` moves only
     that file to `Papelera/` next to its root (`~/lyric-videos/Papelera`, `.../DIsco Duro de
     500GB/Papelera`: the same disk, so it is a rename). The song's other files stay. The notice
     "🗑 Pasé … a la papelera" carries "↩️ Deshacer".
  4. `papelera_original` refuses a file that is not in `originales_subidos.json`, and a file whose
     size or modification time differs from the upload's (`archivo_cambiado`: a new render made
     while `programar` waited is not the copy on YouTube). If `programar` ends without a published
     video (`fallo`, `no_existe`, `copia_retirada`, `inexistente`, `no_es_privado`), the file stays
     in place and the service says so. After `inexistente` or `fallo` YouTube has no usable copy, so
     the row gets `"reofrecer": true` and the file is offered again; its `subido_en` still counts for
     the daily limit. `no_existe` without an answer from Studio is not proof, so it is not offered
     again. An unreadable `originales_subidos.json` makes the three steps answer
     `registro_ilegible` (nothing is offered, uploaded or moved) and the limit counts albums only. Once the service restarts it
     takes the video up where it was: `subir_original` again (it returns the same video id if the
     upload had finished), `programar` from `pendientes.json`, or the trash move; if `programar`
     finished while the service was down it checks `programados.jsonl`, and with no trace of the video it
     leaves the file in place.
  5. A failed upload (no credentials, no network) is reported and the video is asked again 30 min
     later; it is not discarded.
- The trash decision, "Papelera 24 h (Recomendado)": "Pasa a una Papelera y se borra a las 24 h,
  con botón Deshacer en Telegram. Lo que queda es la copia de YouTube, que está recomprimida: se
  pierde la calidad del archivo original." Entries have an `origen.json` with `tipo`
  `video_propio`: `restaurar` puts the file back without touching the album registry (only to a
  place under the own-video roots, never over an existing file), and `vaciar_papelera` deletes the
  entry after `PLAZO_PAPELERA_S` (24 h), the same hourly run as for albums.
- These trash folders sit next to the user's own folders. There `vaciar_papelera` deletes only
  the entries whose `origen.json` carries `"tipo": "video_propio"`, never another folder the
  user keeps in a `Papelera/`. Added on 2026-12-01: the first version emptied every entry older
  than 24 h there, as it does in the album trash; the independent review caught it before the
  first run, when neither folder existed.
- Daily upload limit: an own upload is written in `originales_subidos.json` with its time, and
  `subidas_recientes` counts it with the album uploads, so the retry time after `limite_canal` is
  computed from the oldest upload of the last 24 h of both kinds. No own upload starts while an
  album or an own upload waits for the limit. If an own upload hits the limit, the service reports
  it once, keeps the wait in `limite_canal` (with `original: true` and the file) and retries
  `subir_original` (not `subir`) at the same times as for an album; meanwhile no album is uploaded
  either.

Studio (claim check and monetization) runs Brave headless with a copy of the
signed-in profile (`.runtime_browser_profiles/agente`). It must launch without
Playwright's `--password-store=basic` / `--use-mock-keychain` flags (so Brave
can read the cookies from KWallet) and with a normal Chrome user agent; see
`abrir_contexto_studio`. The account has several channels, and YouTube sometimes
opens "Selecciona un canal" (`www.youtube.com/signin_prompt`) instead of Studio:
`pagina_de_studio` opens Studio first and, when that question shows, clicks the
exact, visible "Daniel Banariba" (`CANAL_DE_STUDIO`; "Daniel Banariba Drummer" is
another channel). If it is not listed, the step fails with `canal_no_disponible`.
Claim detection reads `/video/<id>/claims`; an unclear
page returns `reclamo_desconocido` and the service asks the user instead of
guessing, and a missing session returns `sin_sesion_en_studio`. The one exception
is `detalle = error_navegador` (the browser failed, so the page was never read):
the service counts it like any other `programar` failure (`fallos_programar`), says
"No pude revisar los reclamos de ... (falló el navegador). Reintento en 30 min." and
runs the same command again, and asks the question only after `INTENTOS_PROGRAMAR` (3)
failures in a row; that video's count then starts again, as it does after a success.

The claim rows carry no claimant name. `extract_claimants_from_video`
(`11. apelacion.py`) waits up to 30 s for the "Ver detalles" buttons, opens each
one (up to 20 claims), waits for the visible "Reclamantes" header and reads the
block under it. Since 2026-12-04 Studio titles that block "Solicitantes" ("CD Baby CO", "en
representación de Carnic") and the next section "Consecuencia en el video"; both titles count.
Before that change was handled no claimant was read, so every claimed video went to `fallos` and
the "⚖️ Impugnar" question never came. Studio keeps every closed dialog in the DOM, hidden, and appends a
new one per click, so only the visible header counts; a navigation during the wait
(`/copyright` redirects to `/claims`) is treated as "not ready yet". It is read-only (it never clicks "Tomar medidas") and
a browser error leaves that claim out instead of stopping the scheduling.

`lista_negra_reclamantes.txt` (project root, one label per line, `#` lines are
ignored) is the claimant blacklist. For a claimed video, `programar` checks each
claimant line against it, case-insensitively and by containment ("umg" matches
"Believe Music, UMG"), and returns the matches in `reclamantes_en_lista_negra`.
The match never changes the schedule: the video still goes two years ahead. A
missing or unreadable file means no matches.

When `programar` returns matches, the service sends one Telegram question for
that video with its title, the matching claimants, the `/video/<id>/claims` link
and the Studio screenshot (`captura_studio`). "Conservar" only closes the
question. "🗑️ Eliminar video" runs `pipeline_agente.py eliminar_video`, which
checks the video exists, calls `videos.delete` through `ejecutar_api` and prints
one JSON line; the service reports the result. A video that is already gone
(`no_existe`) is reported as already deleted, not as a failure. Deleting cannot be undone, so
nothing deletes a video without that button press. The question is persisted in
`data/agente/servicio.json` like the others, so it survives restarts.

YouTube sometimes removes a fresh upload because it is a copy of another video that was
taken down for copyright (seen on 2026-11-04: the band itself had filed the takedown). The
API then does not list the video, not even to its owner, so `programar` sees `no_existe`.
Only then it reads Studio, inside the `programar` lock (`leer_retiro_en_studio`): it opens
`/video/<id>/edit` and clicks only the "Retirado" notice and the "Revisar problemas" button
of its tooltip. That tooltip says "...es un duplicado de otro que se ha retirado...". The dialog
says who filed the takedown ("De:"), for which content, and when. Anything else, or a page that
cannot be read, keeps the old `no_existe` notice. Once the tooltip has confirmed the copy, a
screenshot that fails (browser or disk error) does not lose it: the result is still
`copia_retirada`, with `captura_studio` None, and the question goes without the photo. For a copy, `programar` returns
`motivo = copia_retirada`, removes the video from `pendientes.json` (it can never be published)
and adds its album to the published registry if it is not there yet. `album_registrado` says
whether there was an album to add: a video with no entry in `pendientes.json` (one released from
a claim) has none. The service sends one
Telegram question with only "🗑️ Eliminar video": "No se puede publicar porque es copia de
otro video que YouTube retiró por derechos de autor", the title, those lines, the Studio link and
the screenshot. Only when `album_registrado` is true does it add that the album is in the
registry and is not rendered or uploaded again. The button runs `eliminar_video --retirado`,
which calls `videos.delete` without
the `videos.list` check (it would always answer `no_existe`). The question keeps the title and
the notice that the video was deleted names it, because `--retirado` returns the id as title (a
question saved before this keeps the id). If YouTube refuses, the failure
notice gives the Studio link to delete it by hand. A 404 from `videos.delete` returns
`motivo = no_encontrado`: the notice says YouTube does not find the video (it may have been
deleted already) and gives the Studio link, instead of "Sigue en YouTube", which any other API
error keeps.

A video that is not in the channel at all (deleted) is neither a copy nor something to wait for.
Studio then shows only "Vaya, se ha producido un error." instead of the video, as it does for a
made-up id. This was added on 2026-11-15: Mithras (lrDI8fXgEjY) and Chaos Inception (byiO8xdI_IQ)
were gone, and their "rechazó o perdió" notice came back on every restart, 38 times for one of them.
- That page is Studio's generic error page, which a passing failure also shows. So it counts only
  when `leer_retiro_en_studio` sees it on two loads of `/video/<id>/edit` in a row. On a load where
  the "Retirado" notice and the error text show together, the notice wins. Only then `programar`
  returns `motivo = inexistente`, and the video leaves `pendientes.json`, so a restart does not
  launch it again.
- The album is not added to the registry, since the video is not on YouTube.
- The service sends one notice ("🗑 YouTube ya no tiene ...") and never retries.
- A page that cannot be read keeps the old `no_existe` notice, and the video stays pending.
- If such a video did exist after all, `/mapear_canal` lists it among the private videos with no
  date.
- Studio took 22 to 42 s to load `/video/<id>/edit` that night, so the read waits up to 90 s for
  it (`ESPERA_PAGINA_STUDIO_MS`) instead of the default 30 s.

A claimed video with no blacklist match gets a different Telegram question: its
title, the claimants, the `/claims` link, the Studio screenshot and a note that
the dispute goes out with the reason "Licencia" and the configured text and
signature. "⚖️ Impugnar" runs `pipeline_agente.py impugnar --video-id <id>` and the
service reports "Impugné N de M reclamos" with the failures and the `/claims`
link; "Conservar" only closes the question; "🗑️ Eliminar video" runs
`pipeline_agente.py eliminar_video`, as in the blacklist question. Nothing is disputed or
deleted without that press, and a blacklisted video keeps only the delete question.

Nothing appeals a claim. The user's decision is: dispute yes, appeal never. Appealing a rejected
dispute risks a copyright strike, and the user has had bad experiences with it.
- After "Tomar medidas", `impugnar` goes on only when the menu offers an option named "Impugnar"
  (`P_DISPUTE_MENU_OPTION` in `10. inpunar_video.py`). An "Apelar" option never matches, so that
  claim fails without anything being sent.
- The dispute form itself says "puedes apelar la decisión" (seen in `data/impugnar_evidencia/`).
  So a text check for "apel" would also stop real disputes.
- The service asks "Conservar" or "🗑️ Eliminar video" about a rejected dispute
  (`impugnacion_rechazada`).
- The scheduling notice of a claimed video says "programado para ..., hasta que se resuelva el
  reclamo".
- On 2026-11-10, PR #63 removed disputing after a misreading of "ya tuve malas experiencia con
  apelar". It came back on 2026-11-11.

The daily `apelar` step is a separate thing: it appeals age restrictions and limited ads, not
claims.

When a dispute fails with `verificacion_de_identidad`, the notice carries "🖥 Impugnar con
ventana" and how to use it (be at the PC, pass the verification in the window, touch nothing
else). The press runs `impugnar_con_ventana` for that video, and the service reports the
result in one message. If the verification was not passed in time, the report offers the window
again for what was left. A window run that ends with no result (`sin_respuesta`) may have
sent something, so the notice lists the `/claims` links to check and offers nothing.
`seguir_impugnaciones` also reads the `servicio_impugnar_con_ventana_*.out` logs. The notice of
a single dispute that asks for the verification keeps the step's `Log:` line, like the other
failure notices. The press drops the videos that are already in the running «Impugnar todos»
batch or in another running window (if none is left, one line says they are already being
disputed and no window opens). The window's videos stay in `ventanas_en_curso`
(`data/agente/servicio.json`) until it ends. If the service restarts meanwhile, the window died
with it: the service sends one notice with each video's `/claims` link and does not launch it
again, since it may have sent a dispute.

Disputing (`impugnar`) reuses the recipe of `10. inpunar_video.py`: for each claim
whose "Tomar medidas" is visible and enabled it opens the form, picks "Licencia",
ticks the permission and the three declarations, fills `mensaje` and `firma`, and
presses "Enviar". It opens `/claims` directly (Studio redirects `/copyright` there from the browser, and
an `evaluate` caught in that navigation fails with "Execution context was destroyed";
the count also retries when that still happens). It runs inside the `programar` lock (same Studio profile copy)
and never waits for a 2FA (the service is headless): a verification page (also the
small "Verifica que eres tú" dialog Studio stacks over the form a few seconds after it opens:
it is looked for in the whole page, and for `VERIFY_DIALOG_DELAY_S` (6 s) more once the form
shows), a missing form or any unexpected page fails that claim without sending and dumps evidence to
`data/impugnar_evidencia/`. It never disputes more claims than there were
disputable claims at the start. A dispute counts as done only when `/claims`,
reloaded, shows exactly one enabled "Tomar medidas" fewer. Studio sometimes leaves
the form open after "Enviar" (`form_persistente`), with no error, and registers
nothing. Only in that case, and only when `/claims` still shows the same count, the
step waits `PAUSA_REINTENTO_IMPUGNAR_S` (30 s) and looks again: one fewer counts as
done (Studio was just slow), and the claim is sent once more only if both the
disputable count and the number of claim rows are unchanged (a new claim would
otherwise be disputed in its place). With the retry form ready, it checks `/claims`
once more and does not press "Enviar" if anything changed (that tab may have opened
the next claim). A form that closed is never resent. If the retry
is not registered either, the list cannot be read (no proof that nothing went out)
or the count is anything else, the claim is `no_confirmado` and the run stops. Any
failure stops the run, and the
JSON reports `reclamos`, `impugnados`, `fallos` and a `captura` of `/claims`. A
video with no disputable claims returns `motivo = sin_reclamos_impugnables`.

`seguir_impugnaciones` follows the disputes once a day; the service launches it right after
`apelar`, unless `apelar` failed with `sin_sesion_en_studio` (the follow-up would fail the same
way and repeat the notice). It takes the videos from the `servicio_impugnar_*.out` logs with at least one claim
disputed, opens their `/claims` and only reads it (it never presses anything). Each claim is
a `ytcr-video-content-list-row`: its name is the song and the artist, and its status is the
text of `#impact-container` without its buttons. The first read of a video is the baseline,
kept in `data/agente/impugnaciones.json`. After that, a status that changed (the day count
of "Caduca dentro de N días" does not count, nor does "1 día" instead of "N días") or a claim
that is no longer listed is a change: it is written there and reported once in one Telegram message, with the old and new text and
the `/claims` link. A page with neither the list nor Studio's "no claims" notice, or with
rows that do not match the "Ver detalles" buttons, is a failure and changes nothing. The list
draws in parts and Studio may show the "no claims" notice for a moment first, so a read
with a claim missing, or with none, counts only when a re-read of the same page
`PAUSA_RELECTURA_RECLAMOS_S` (10 s) later sees the same, and 30 s later when the list is empty
(an empty list frees the video, and the service then publishes it by itself); two re-reads that
keep changing are a failure. A video with no claim "en proceso" is no longer followed, unless
the service disputes another of its claims later (a `servicio_impugnar_*.out` log written after
its last read): then it is followed again. The run holds the `programar` lock, looks
first at the videos checked longest ago and stops after 30 min (`TIEMPO_MAXIMO_SEGUIMIENTO_S`).
A video whose read fails (a browser error, or a `/claims` that cannot be read) gets its check
time updated, so it goes to the end of the next run and does not hold back the rest; if the
browser or the session is not available, which fails every video, none is marked.

When a video stops being followed, the run reports it once. If `/claims` shows no claims, it
goes in `liberados` and the service runs `programar --video-id <id> --reclamo no` without
asking: monetization on and published now or at the first free moment, like an unclaimed
video (the title comes from `programados.jsonl`, since the video is no longer pending). If
it still has a claim (the dispute was rejected, or another claim remains), it goes in
`rechazados` with each claim's status and a `/claims` screenshot, and the service asks
"Conservar" or "🗑️ Eliminar video"; Eliminar runs `eliminar_video` with its usual check. The
screenshot is taken before the video is saved as finished: if it fails with a disk or browser
error, the video is not closed and its question comes in the next run.

`/mapear_canal` (also written `/mapear-canal`; in the bot's menu) runs `mapear_canal` once.
The step takes the parked videos from the API: the private ones scheduled more than a year
ahead among the last `ESCANEO_PROGRAMADOS` uploads (claimed videos go two years ahead, whoever
scheduled them). It reads each `/claims` under the `programar` lock and presses nothing.
- No claims, in two reads 30 s apart: the video goes in `liberados`, and the service runs
  `programar --reclamo no` (unless one is already running for that video).
- An enabled "Tomar medidas": the step reads the claimants. If they cannot be read, the video
  goes in `fallos`: without them the blacklist cannot be checked. A blacklist match goes in
  `lista_negra`, and the service asks the usual blacklist question unless one is already open
  for that video. Anything else goes in `sin_impugnar`.
- Claims, none disputable: `en_proceso`. A page that cannot be read: `fallos`. A browser error
  stops the run, and the video being read goes to the end of the next run (if the browser did
  not even open, nothing was read and no video is marked).

The run stops after 30 min (`TIEMPO_MAXIMO_MAPEO_S`); the rest comes back in `sin_revisar`.
`data/agente/mapeo_canal.json` keeps when each video was last read, so the next run starts
with the others. The service then sends one message: the counts, the videos that could not
be read, and every video left to dispute with its claimants and `/claims` link. If anything
is left to dispute, the message carries one button, "⚖️ Impugnar todos (N)". A message longer
than Telegram's 4096 characters is split, and the button goes on the last part.

Nothing is disputed without that press. The press stores the batch in `lote_impugnar`
(`data/agente/servicio.json`) and runs `impugnar` for one video at a time. A second press
adds to the running batch the videos that are not in it yet. At the end the service sends one
report: claims disputed per video, and failures with their `/claims` link. A
`verificacion_de_identidad`, `sin_sesion_en_studio` or `canal_no_disponible` stops the batch,
since the rest would fail the same way, and the report lists what was left. When it was
the verification, the report carries "🖥 Impugnar con ventana" for the video that asked and
the ones left: one window, one verification. After a restart,
the video in progress is not run again: it may have sent a dispute that Studio does not show
yet. The report marks it as interrupted, with its `/claims` link, and the batch goes on.

`mapear_canal` also returns `privados_sin_programar`: the private videos with no
`status.publishAt` among ALL the channel's uploads (not only the last `ESCANEO_PROGRAMADOS`)
whose id is not in `pendientes.json`, as `[{"video_id", "titulo", "subido"}]` (`subido` is
`snippet.publishedAt`). Such a video is never published and nothing waits for it. It comes from
the API only (`privados_sin_fecha`): Studio is never opened for these videos, and the parked-video
scan does not change. Reading every upload costs about 2 quota units per 50 uploads (one
`playlistItems.list` page and one `videos.list`), so a channel of 1,000 uploads spends about 40
units per run, on top of the parked-video scan. The list is in the result whenever `aparcados`
is, also when no video is parked (Studio is then not opened) or when Studio fails. This search
runs after the parked-video scan and on its own (each page and each `videos.list` through
`ejecutar_api`): if it fails, the parked videos are still reviewed, the list comes empty with
`motivo_privados`, and the summary says "❌ No pude buscar los privados sin fecha (...)". The service
adds one line to the summary, "🔒 Privados sin fecha de publicación (te pregunto aparte por cada
uno): N", and then one question per video (kind `privado_sin_programar`): title, upload date,
`/video/<id>/edit` link, "▶️ Programar", "Conservar" and, on its own row, "🗑️ Eliminar video". A
video that already has an open question of that kind, or whose `programar` is running, is not
asked again. "▶️ Programar" runs
`programar --video-id ID --esperar`, the command an upload gets (60-minute margin, claim check,
monetization, publish or schedule); that step adds the video to `pendientes.json`, and its
notices name it by id, since the title is only known for videos this pipeline uploaded.
"🗑️ Eliminar video" runs `eliminar_video`. "Conservar" only closes the question, so the next
`/mapear_canal` asks again. Nothing is scheduled or deleted without a press.

`impugnar_con_ventana` disputes one or several videos, one after another, in one visible
Brave window (`pagina_de_studio(visible=True)`) on the user's desktop. Passing "Verifica que
eres tú" in the everyday Brave does not help: the service's profile copy does not get it. When
the dialog shows, each claim waits up to `ESPERA_VERIFICACION_VENTANA_S` (10 min) for the user
to pass it in that window; once passed, it holds for the next claims of the same window (seen
on 2026-11-07). A verification not passed in time, a missing session or channel, or a browser
error stops the run (`FRENAN_LA_VENTANA`); the videos left come back in `sin_revisar`. It prints
one JSON line with `videos`, one dispute result each.

Monetization (`studio_monetizacion.py`) turns ads on at
`/video/<id>/monetization`. After opening it, Studio navigates several times and ends
on `/monetization/ads`; a read of the ads state caught in one of those navigations
("Execution context was destroyed") counts as not loaded yet, and any other browser
error fails the step. Studio then asks for the ad-suitability
questionnaire; its answers cannot be changed afterwards. The user's decision
(`RESPUESTA_CUESTIONARIO`) is to always answer "Nada de lo anterior" (his videos
are art) and select no radios. The step sends it (Enviar, then Guardar, then
reloads to confirm ads are on) only if the side panel reads "Adecuado para
anuncios"; with anything else, or no checkbox, it cancels and the video is left
as it was. A failure after Enviar returns `motivo = cuestionario_ya_enviado`.
Any monetization failure never stops the video: the service sends a Telegram
notice with the `/monetization` link of that video.

`ACTIVAR_MONETIZACION` (`config.py`) turns this step on or off.
- It has been off since 2026-11-30. The new channel is not in the YouTube Partner Program: the
  API reports `isChannelMonetizationEnabled: False`.
- With the step on, it failed on every unclaimed video. Each failure added minutes of Studio to
  the publication and sent the notice above.
- While it is off, `programar` does not open Studio for ads. It returns
  `monetizacion = {"estado": "omitida", "motivo": "canal_sin_monetizacion"}` and sends no notice.
- Turn it on once YouTube accepts the channel.
- A test that passes its own `activar` to `programar` always runs it, whatever the setting.

Appeals (`apelar`, `studio_apelaciones.py`) run once a day, launched by the service
without asking (the user's decision: "Mandalo solo"); the time of the last run is
`ultima_apelacion` in `data/agente/servicio.json`. The step walks the Studio content
list filtered by age restriction (`AGE_RESTRICTION`) and then by limited ads
(`MONETIZATION` `LIMITED`), page by page, and sends a fixed text in modern Hebrew
(`TEXTO_APELACION_EDAD`, `TEXTO_COMENTARIOS_ANUNCIOS`; the age field takes 300
characters):

- Age: the "Avisos" tooltip cause "YouTube ha limitado la audiencia...", "Ver todas
  las opciones", and in "Apelar la decisión" the checkbox, "Tu explicación" and
  "Enviar apelación". "Entendido" (confirm the problem) is never pressed. An already
  resolved appeal ("Apelación rechazada") is recorded as `ya_apelado`. Some tooltips
  show only "Revisar y tomar medidas" instead of the cause: it opens the same problem
  dialog, but only a resolved appeal is recorded from it. An appealable form opened
  that way does not say which problem it is about, so nothing is sent: it is recorded
  as `revisar_a_mano` and the service lists it with its Studio link.
- Limited ads (rows without an age restriction): "Ver comentarios", "Enviar
  comentarios", and the Google feedback panel. The panel is an `about:blank` iframe
  inside the `google.com/tools/feedback` one; its box is the textarea labelled
  "Explica tus comentarios (obligatorio)". This is not a formal appeal. A tooltip with
  no "Ver comentarios" (no manual review) is recorded as `sin_opcion`, without sending.
- A video YouTube removed stays in both filtered lists, and its only notice is "Retirado", or
  "Se quitó" since 2026-12-03 (`P_RETIRADO`). Nothing is appealed or followed up for it. Until
  "Se quitó" was recognized, the age list never counted as loaded and `apelar` failed every day
  with `lista_no_disponible`.
  - It still counts as a row of the list, so its page is not taken as half-loaded.
  - It also counts as present, so a pending appeal on it is not taken as accepted.
  - This was added on 2026-11-14. From 2026-11-08, Pigto - The Collector (removed after its
    appeal was rejected) stopped every run with `lista_no_disponible`, and nothing was sent.

`data/agente/apelaciones.json` keeps one entry per `<tipo>:<video_id>`. Each one is
written before the send button is pressed (`enviando`), so a cut or crash never sends
twice, and nothing is ever sent twice to a video in that file. A send whose form does
not close is `no_confirmado`. It sends at most `LIMITE_APELACIONES` (10) per run, age
first. It runs under the `programar` lock and stops after 3 failures in a row, except
a dialog that does not open (`dialogo_desconocido`), which is counted apart and stops it only
after 10 in a row (`MAX_SIN_ABRIR`): it is usually a passing Studio failure, the video is
not recorded and it is tried again the next day. Appealing a video well resets both counts.
The "Revisar un problema" dialog does not close with Escape: it is closed with its X and
then "Salir". The service reports what was sent, what was not confirmed and what failed
in one Telegram message, and stays silent when there was nothing to appeal. This report and the
follow-up's are saved in `avisos_pendientes` (`data/agente/servicio.json`) before they are sent
and leave it only when Telegram accepts them: a message Telegram refuses goes out again on the
next steps, and after `INTENTOS_AVISO` (5) refusals while Telegram answers it is dropped, so a
text Telegram never accepts cannot block the next ones. With Telegram down it waits and spends
no attempts.

The same daily walk follows up what was sent (`enviando`, `enviado`, `no_confirmado`
with no `resultado`), also after the send limit is reached. Following up has its own
cap of 15 min (`TIEMPO_MAXIMO_SEGUIMIENTOS_S`) inside the 45 min of the run
(`TIEMPO_MAXIMO_S`): once it is spent the follow-ups are skipped, the list is still walked,
and the sends keep the rest of the time. For age, it opens the
problem dialog and only reads it: a first line "Apelación rechazada" is `rechazada`.
Limited ads have no formal rejection. A followed-up video that is missing from a list
walked to its last page is first marked `ausente` (a date in its entry; `estado` and
`resultado` stay as they are, and `--sin-enviar` writes nothing). It is `aceptada` only if
the next run finds it missing again: a video also leaves the list when it is deleted or
made private, and the result is written once. If it shows up in the list again, the mark is
removed (an empty list proves nothing, so nothing is marked or accepted from it). The
result is written to the entry (`resultado`, `detalle_resultado`,
`fecha_resultado`) and reported once in the same Telegram message, with the Studio link.
A follow-up that cannot be read is listed apart ("No pude ver cómo va la apelación") and
does not count toward the 3 failures that stop the run. The follow-up opens the tooltip's
cause or "Revisar y tomar medidas", which only opens the problem dialog (not the "Tomar
medidas" of `/claims`), and presses nothing in it.
