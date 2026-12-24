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
| Orientation | `get_status`, `get_guide` (quickstart, device, project, human), `human_steps`, `set_config` |
| Sample library (slots 1-999, 128 MB) | `list_sounds`, `describe_sound`, `audition_sound`, `upload_sound` (any WAV, converted and byte-verified), `upload_sounds` (a crate, as a job), `delete_sound` (acknowledgement string, factory banks protected) |
| Finding and growing the library | `library_status`, `search_sounds` (words, labels, measured features; `semantic=True` ranks by meaning with Gemini Embedding 2), `find_similar_sounds` (by example: a slot, a take, a WAV, a window of one, or words), `extract_sounds` (cut a Lyria piece or a recording into hits, notes or phrases and index each), `list_labels`, `describe_library_sound`, `tag_sound`, `import_sounds`, `load_sound`, `sync_library`, `rebuild_library` |
| Projects (slots 1-9) | `describe_project`, `write_project` (pads, patterns, fader lanes, scene, BPM, FX from a typed spec, compiled over the slot's current archive), `assign_pads`, `write_pattern`, `select_project`, `list_checkpoints`, `restore_checkpoint`, `backup_device` |
| Playing and listening | `play_pattern` (MIDI START + clock, records and grades onsets against the grid), `play_notes` (live pads with measured latency), `record_audio`, `list_takes`, `get_take`, `measure_take` |
| Chopping, groove and producer tools | `chop_sample` (slice a loop across 12 pads of one group from a single shared slot via trim start + length, choke, the turnaround reversed; verified on the device), `generate_lyria_chop_group` (an instrumental loop from Lyria 3.5, a paid call), `critique_take` (Gemini 3.1 Pro listens to a recorded take when `GEMINI_API_KEY` is configured, otherwise the measurements alone, labelled as DSP-only), `vibe_distance` (how far a take, per song position, sits from genre descriptions or reference audio in Gemini Embedding 2's space, beside the spectral report). Nothing is synthesized in place of a sample: without Lyria the tool reports the error |
| Jobs | `job_status`, `list_jobs`, `cancel_job` |

Every project write is checkpointed, read back and compared byte for byte, then reloaded on the device. Playback keeps a
6 s distance from FILE traffic (see [docs/spike-results.md](docs/spike-results.md) for why). System settings cannot be
reached over USB; `human_steps` gives the exact key presses (MIDI clock receive is `SHIFT+ERASE`, `1 0 1`, `MAIN`).

## Running

```bash
uv sync
uv run ko-bridge status
uv run ko-bridge serve            # stdio MCP server
uv run ko-bridge register         # prints the Claude Desktop entry; --write merges it into claude_desktop_config.json
uv run ko-bridge backup           # projects + every sound + a .pak into ~/Music/ko-bridge/backups/<timestamp>/
uv sync --extra gemini            # google-genai for the Lyria 3.5 / Gemini 3.1 Pro tools (imported lazily)
```

Files live under `~/Music/ko-bridge` (`KO_BRIDGE_HOME`): `backups/`, `backups/checkpoints/`, `takes/`, `library.json`,
`config.json`, `library/` (the index, imported WAVs, the vector store). Secrets go in `secrets.env` there (KEY=VALUE
lines, read into the environment at server start without overriding what is already set), never in the repo and never
from another project's folder.

What carries over between sessions is the sample library and its vector index, and nothing else: takes are recordings to
listen to and measure, not material the tools choose from; notes, song scripts and prompts live outside the repository
and the server never reads them.

## Semantic layer (Gemini Embedding 2)

The library's measured features (length, attack, pitch, brightness, energy shares) answer what a number can; the
semantic layer answers what a sound is like. `scripts/embed_sounds.py` embeds every library record (device slots from
the newest backup's PCM or the cached device reads, imports, and the sounds `extract_sounds` cuts out of longer
recordings) with `gemini-embedding-2` (text and audio in one 768-dimensional space) into `library/embeddings.npz`,
incrementally: a content hash per file skips what is unchanged, identical content under two paths is sent once, audio
over 180 s is cut into equal windows, the store is saved after every file, and records that left the library leave the
store. Nothing outside the library is indexed: takes and other recordings are never part of it. Audio is billed at
$0.00016 per second (about 25 tokens a second at $6.50 per million); the library today is about 1,000 s, a few tens of
cents, and a later run only pays for what is new. Every file is sent as mono 24 kHz 16-bit WAV at -1 dBFS peak,
one-shots padded to a second, so queries and the corpus are prepared alike.

```bash
uv sync --extra gemini
uv run python scripts/embed_sounds.py --dry-run     # what would be sent and what it costs; no request
uv run python scripts/embed_sounds.py               # embed what is new or changed; asks before spending (--yes skips)
uv run python scripts/embed_sounds.py --status      # the store and its freshness; no request
```

Only a human runs the script (a Claude session cannot make paid calls). The server then uses the vectors: `search_sounds(
semantic=True)` embeds the words of a query by one request inside the server process (a fraction of a cent, cached by
the words in `library/embedding-cache.npz`) and ranks the sounds by cosine similarity with the usual filters still
applied; `find_similar_sounds(like=...)` takes a slot, a library id, a take id, a WAV path (with `start_s`/`seconds`
for a window) or words, using the stored vector when the example is a library sound, and returns library sounds only;
`extract_sounds(wav_path, mode)` cuts a Lyria piece or any recording into hits, notes or phrases and adds them to the
library as records, which is how generated material enters a song (as sounds the sequencer places on its grid, not as
loops played back); `vibe_distance(take_id, references)`
reports 1 - cosine of a take, per song position, to genre descriptions or reference audio, next to the 4-band spectral
report. Every result carries `index`: when the store is missing or stale (sounds, pieces or takes added since the script
ran) the tools say so and fall back to word matches, and the model is told to ask for the script. In
`ko_bridge.loops`, `pick_loops_on_brief` (or `pick_loops(..., prompt=...)`) re-ranks the eight best windows of a Lyria
piece by how much each sounds like the piece's brief, blended with the acoustic score; song scripts opt in by passing
the prompt. `get_guide("library")` tells the model when to use features, meaning or an example.

## Tests

Functional tests on the real device, plus surface tests that never touch it (the MCP tool list and annotations, path
confinement, name validation, the secrets loader, the producer layer's parsing and error paths, the semantic layer's
store, staleness report, cost estimate, batching and tools through a fake request). The device tests run only with
`KO_BRIDGE_DEVICE_TESTS=1` and the EP-133 connected, because several bridge processes share the hardware; otherwise
they skip. No test may spend money: without `KO_BRIDGE_PAID_TESTS=1` the Gemini key is removed from the test process;
with it, `tests/test_embeddings_paid.py` makes one embedding request (a text and a one-second sound, about $0.0002). Writes go to the scratch slot (`KO_BRIDGE_SCRATCH_PROJECT`, default 9) and to free
sound slots from 600 up, and the scratch slot is restored from its checkpoint afterwards. The playback tests need MIDI
clock set to receive on the device. `tests/test_chop.py` reads a factory sample from the device, chops it into the
scratch project from one shared slot and checks the trims on the readback, the reversed pad and the choke cut in a
recording, and the clocked chops' timing on high-band onsets.

```bash
uv run pytest                              # surface tests; device and paid tests skip
KO_BRIDGE_DEVICE_TESTS=1 uv run pytest     # with the EP-133 connected and nobody else driving it
KO_BRIDGE_PAID_TESTS=1 uv run pytest tests/test_embeddings_paid.py   # one real embedding request
```

## Spike (2026-10-16)

Project round trip, sample upload (~24 KB/s), 3.5 ms note-to-audio latency and a clocked 4-bar pattern with a fader lane
were all verified on hardware before the server was written; numbers, protocol facts and the human steps are in
[docs/spike-results.md](docs/spike-results.md), and the scripts in `scripts/` reproduce every step.

## Protocol credit

Project and sample I/O use [epsysex](https://github.com/kmorrill/ep-series-sysex) (MIT), the community
reverse-engineering of TE's EP-series SysEx FILE protocol.
