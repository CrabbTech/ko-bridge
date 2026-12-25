# ko-bridge

An MCP server that lets an AI model drive a Teenage Engineering **EP-133 K.O. II** from a Mac: the sample library and
project slots over the SysEx FILE protocol, pads and transport over USB MIDI, and the OS 2.5 USB audio stream for
listening back and grading timing.

ko-bridge is a **standalone project**: its own repository, its own files under `~/Music/ko-bridge`, its own secrets, no
imports from and no reads of any other project. It began as a copy of the generic pieces of op-bridge (the OP-1 Field
server: recorder with sample-accurate marks, jobs, onset analysis, server conventions) and has moved on independently.
Each server binds only its own MIDI ports and audio device, so both can run side by side.

## What it does

| Area | Tools |
|---|---|
| Orientation | `get_status` (connection, active project, today's spend, sounds without a vector), `get_guide` (quickstart, device, project, library, sampling, listening, human, manual), `search_manual`, `human_steps`, `set_config` |
| Sounds on the device (slots 1-999, 128 MB) | `list_sounds` (in pages), `describe_sound`, `audition_sound`, `upload_sound` (any WAV, converted and byte-verified), `upload_sounds` (a crate, as a job), `load_sound` (from the library, a take or a WAV, whole or a stretch, and onto a pad in the same call), `delete_sound`. Replacing or deleting a sound needs an acknowledgement string, and what the slot held is copied into the library first |
| The library on this computer | `library_status`, `search_sounds` (words, labels, measured features; `semantic=True` ranks by meaning with Gemini Embedding 2), `find_similar_sounds` (by example: a slot, a take, a WAV, a window of one, or words), `list_labels`, `describe_library_sound`, `tag_sound`, `import_sounds`, `extract_sounds` (cut a recording into single sounds and index each), `forget_sound`, `sync_library`, `rebuild_library` |
| Making sounds | `generate_sounds` (any sound from a description, with Lyria 4: a paid call), `chop_sample` (a loop, or a window of a longer file, across up to 12 pads of one group from a single sample slot via trim start + length, choke, the turnaround reversed) |
| Projects (slots 1-9) | `describe_project` (a summary; full patterns and pads on request), `write_project` (pads, patterns, fader lanes, scenes, song, BPM, FX, compressor and sidechain from a typed spec, compiled over the slot's current archive), `assign_pads` (whole pads, or single fields with `keep_unset`), `write_pattern`, `select_project`, `list_checkpoints`, `restore_checkpoint`, `backup_device` |
| Playing and listening | `play_notes` (live pads with measured latency), `play_pattern` (MIDI START + clock, records and grades onsets against the grid), both with live bend, vibrato, sustain and effect knobs, `render_song` (a whole song, scene by scene, into one WAV), `record_audio`, `panic` (silence) |
| Takes | `list_takes`, `get_take`, `measure_take`, `critique_take` (measurements, and with `GEMINI_API_KEY` Gemini 3.1 Pro listens to the recording), `listen` (what a model hears in a take, a library sound or a file: an opinion, often wrong on single drum hits), `vibe_distance` (how far a take, per song position, sits from descriptions or reference audio in Gemini Embedding 2's space) |
| Jobs | `job_status`, `list_jobs`, `cancel_job` |

Every project write is checkpointed, read back and compared file by file, byte for byte (the device may list the files in another
order), then reloaded on the device; a write that reads back differently is taken back, and `restore_checkpoint` makes a slot exactly what it was before the last write. If that slot is the
active project, the device is switched to another project for the write and back, because the active project always has a file
for each of its 48 pads, also for those a written archive lacks. Playback keeps a
6 s distance from FILE traffic (see [docs/spike-results.md](docs/spike-results.md) for why). System settings cannot be
reached over USB; `human_steps` gives the exact key presses (MIDI clock receive is `SHIFT+ERASE`, `1 0 1`, `MAIN`).

Answers are short by default (a test holds every tool under 20,000 characters on a large device and library); the lists of
single events come when asked for.

The measurements in the guides were made on OS 2.5.x. OS 2.6 (2026-12-04) changes how pads answer MIDI and has not been
checked with this bridge yet.

## Running

```bash
uv sync
uv run ko-bridge status
uv run ko-bridge serve            # stdio MCP server
uv run ko-bridge register         # prints the Claude Desktop entry; --write merges it into claude_desktop_config.json
uv run ko-bridge backup           # projects + every sound + a .pak into ~/Music/ko-bridge/backups/<timestamp>/
uv sync --extra gemini            # google-genai for the Lyria 4 and Gemini tools (imported lazily)
```

Files live under `~/Music/ko-bridge` (`KO_BRIDGE_HOME`): `backups/`, `backups/checkpoints/`, `takes/`, `library.json`,
`config.json`, `spend.jsonl` (what generated sounds and listening cost), `library/` (the index, imported WAVs, the vector store).
Secrets go in `secrets.env` there (KEY=VALUE
lines, read into the environment at server start without overriding what is already set), never in the repo and never
from another project's folder.

What carries over between sessions is the sample library and its vector index, and nothing else: takes are recordings to
listen to and measure, not material the tools choose from; notes, song scripts and prompts live outside the repository
and the server never reads them.

## Sounds from a description (Lyria 4)

`generate_sounds(brief, kind)` has Google's Lyria 4 make a piece from a description, cuts it into single sounds (`notes`,
`phrases`, `hits`, `texture`) or bar-aligned loops (`loop`), measures them and files them in the library; nothing reaches the
device until `load_sound` or `chop_sample`. It needs the `gemini` extra and `GEMINI_API_KEY`. Each request costs about $0.10 and
is written to `spend.jsonl`; once a day's recorded spend would pass `daily_spend_limit_usd` in `config.json` (default $2.00), the next
request is refused before it is sent. No tool changes that limit. Without a key, or when a request fails, the tool reports the
error; nothing is synthesized in its place. `get_guide("sampling")` tells the model how to use it.

## Semantic layer (Gemini Embedding 2)

The library's measured features (length, attack, pitch, brightness, energy shares) answer what a number can; the
semantic layer answers what a sound is like. `scripts/embed_sounds.py` embeds every library record (device slots from
the newest backup's PCM or the cached device reads, imports, generated and extracted sounds) with `gemini-embedding-2`
(text and audio in one 768-dimensional space) into `library/embeddings.npz`,
incrementally: a content hash per file skips what is unchanged, identical content under two paths is sent once, audio
over 180 s is cut into equal windows, the store is saved after every request, and records that left the library leave the
store. Nothing outside the library is indexed: takes and other recordings are never part of it. Audio is billed at
$0.00016 per second (about 25 tokens a second at $6.50 per million), and a later run only pays for what is new. Every file is
sent as mono 24 kHz 16-bit WAV at -1 dBFS peak, one-shots padded to a second, so queries and the corpus are prepared alike.

```bash
uv sync --extra gemini
uv run python scripts/embed_sounds.py --dry-run     # what would be sent and what it costs; no request
uv run python scripts/embed_sounds.py               # embed what is new or changed; asks before spending
uv run python scripts/embed_sounds.py --yes         # does not ask; needed where there is no terminal to ask at
uv run python scripts/embed_sounds.py --status      # the store and its freshness; no request
```

The script is for a human to run; the server never embeds the library itself. The server uses the vectors: `search_sounds(
semantic=True)` embeds the words of a query by one request inside the server process (a fraction of a cent, cached by
the words in `library/embedding-cache.npz`) and ranks the sounds by cosine similarity with the usual filters still
applied; `find_similar_sounds(like=...)` takes a slot, a library id, a take id, a WAV path (with `start_s`/`seconds`
for a window) or words, using the stored vector when the example has one, and returns library sounds only;
`vibe_distance(take_id, references)` reports 1 - cosine of a take, per song position, to genre descriptions or reference
audio, next to the 4-band spectral report. Results carry `index`: when the store is missing or stale (sounds added or changed
since the script ran) the tools say so and what to ask the human for, and without a store `search_sounds` answers by words.
In `ko_bridge.loops`, `pick_loops_on_brief` (or `pick_loops(..., prompt=...)`) re-ranks the eight best windows of a
generated piece by how much each sounds like the piece's brief, blended with the acoustic score; it is for scripts, no tool
uses it. `get_guide("library")` tells the model when to use features, meaning or an example.

## What costs money

`generate_sounds` (about $0.10 a request); `listen` (a fraction of a cent to about a cent); `critique_take` unless `use_gemini=False` (one
Gemini request with the recording, a few cents); `search_sounds(semantic=True)`, `find_similar_sounds` and
`vibe_distance` for whatever has no stored vector or cached query (a fraction of a cent, about a cent for a minute of audio);
and `scripts/embed_sounds.py`. The daily limit counts every request the bridge makes for music or listening, the first three; what is
embedded, queries included, is not counted. All of them need `GEMINI_API_KEY`, and without it nothing is sent.

## The manual

`search_manual` and `get_guide("manual")` read a local copy of Teenage Engineering's own guide. It is not part of this repository;
`uv run scripts/fetch-manual.py` fetches it into `docs/reference/` (about 20 requests; [docs/reference/README.md](docs/reference/README.md)).

## Tests

```bash
uv run pytest                              # offline: device and paid tests skip
KO_BRIDGE_DEVICE_TESTS=1 uv run pytest     # with the EP-133 connected and nobody else driving it
KO_BRIDGE_PAID_TESTS=1 uv run pytest tests/test_embeddings_paid.py   # one real embedding request, about $0.0002
```

The offline tests are isolated: each has a home folder of its own, the server runs on an EP-133 made of software
(`tests/virtual_ep133.py`), and a test that tries to open the instrument, a MIDI port, an audio stream or the network fails.
Without `KO_BRIDGE_PAID_TESTS=1` the Gemini key is removed from the test process.

The device tests run only with `KO_BRIDGE_DEVICE_TESTS=1` and the EP-133 connected, because several bridge processes share the
hardware. They write to the instrument: to the scratch project (`KO_BRIDGE_SCRATCH_PROJECT`, default 9), whose archive is put
back afterwards, and to free sound slots from 600 up, which are deleted again. They use the real `KO_BRIDGE_HOME`, so checkpoints,
takes and library records of these runs land there. The playback tests need MIDI clock set to receive on the device.

## Spike (2026-10-16)

Project round trip, sample upload (~24 KB/s), 3.5 ms note-to-audio latency and a clocked 4-bar pattern with a fader lane
were all verified on hardware before the server was written; numbers, protocol facts and the human steps are in
[docs/spike-results.md](docs/spike-results.md). `scripts/` holds the scripts of the spike and of the songs made since, as they were
used then; not all of them still run against the current server.

## Protocol credit

Project and sample I/O use [epsysex](https://github.com/kmorrill/ep-series-sysex) (MIT), the community
reverse-engineering of TE's EP-series SysEx FILE protocol.
