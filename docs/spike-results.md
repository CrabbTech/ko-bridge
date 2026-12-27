# EP-133 K.O. II write-path spike (2026-10-16)

Status: **complete.** Every planned write verified byte-for-byte; no device error, status rejection or unsolicited
debug frame appeared at any point. The one skipped item is the write-during-playback test, skipped at Tyler's decision.

Goal: prove, from this Mac, that an EP-133 K.O. II can be driven the way ko-bridge needs before any UI work: project
round trip over SysEx, sample upload, note-to-audio latency over USB audio, a clocked pattern with a fader lane.
Tools: [epsysex](https://github.com/kmorrill/ep-series-sysex) at commit `891a905c` (MIT) for the FILE protocol,
`ko_bridge.*` for MIDI, audio and the checkpoint-before-write rule. Raw results: `docs/spike/*.json`; captures:
`~/Music/ko-bridge/spike/*.wav`; backups and checkpoints: `~/Music/ko-bridge/backups/`.

## Device

| Item | Value | Source |
|---|---|---|
| MIDI ports | input `EP-133`, output `EP-133` | mido port list |
| USB audio | `EP-133`, 2 in / 2 out, CoreAudio 48,000 Hz | sounddevice |
| Identity reply | `f0 7e 33 06 02 00 20 76 20 00 02 00 00 00 00 00 f7` → TE, family 0x0020, member 2, **version bytes all zero** | MIDI Universal Identity Request |
| Firmware | OS 2.5.x: USB audio is present and the identity version is zeroed, both OS 2.5 behaviours; the exact point release has to be read from the device's own screen (not done) | behaviour, epsysex sysex-protocol.md |
| Sample memory | **128 MB edition** (Tyler); TE guide: "up to 999 samples, or 128 MB". The protocol exposes no total: STAT on `/`, `/sounds`, `/projects` returns flags 0x0e, size 0. 52.26 MB in use before the spike | Tyler, TE guide, STAT |
| Sound library | 610 occupied slots, 52.26 MB; 1-599 factory banks, **700-792, 800-870, 900-978 also occupied**; free before the spike: 600-699, 793-799, 871-899, 979-999. Metadata census: 489 mono 46,875 Hz, 62 stereo 46,875 Hz, 58 mono 48,000 Hz, 1 stereo 44,100 Hz, all `s16` | FILE LIST + metadata |
| Projects | P1 81,920 B (48 pads, 24 pattern members, 17 non-empty, scenes, 126 BPM); P2 57,856 B (48 pads, one empty pattern, scenes, 114 BPM; the active project when the spike began); P3-P5 40,960 B (36 pads, no patterns, no settings member); P6-P9 4,096 B (directory skeleton only) | FILE GET |
| Scratch slot | **P9**, the only slot written (Tyler, via the parent session: P9 over P6; P1-P8 untouched) | Tyler |
| Write during playback | **Skipped at Tyler's decision** ("Skip it" over "Try once on the scratch slot"). The epsysex docs call `--fast-live` opt-in, not safe: it drops the checkpoint and the immediate readback | Tyler, epsysex live-deployment.md |

## Backup (before any write)

`~/Music/ko-bridge/backups/20261016-132738/`: `identity.json`, `projects/P01-P09.tar`, `sounds-list.json`,
`sounds/NNN.pcm` + `NNN.json` (raw PCM plus the slot's 19-field metadata) for all 610 slots, verified against the
listed sizes, `manifest.json`, `stat.json`, `sounds-progress.jsonl`, and `ep133-backup.pak` (41.6 MB ZIP in the Sample
Tool layout, WAVs built from the PCM; acceptance by TE's tool not tested). Every later project write left a checkpoint
in `backups/checkpoints/` (`<time>-P09-before-<label>.tar`). The sample backup took 29.3 min.

## Throughput

| Transfer | Bytes | Seconds | KB/s | Notes |
|---|---:|---:|---:|---|
| Project GET P1 | 81,920 | 3.25 | 24.6 | 324 B GET pages |
| Project GET P2 | 57,856 | 2.19 | 25.8 | |
| Project GET P9 skeleton | 4,096 | 0.19-0.23 | ~20 | session overhead dominates |
| Sound GET, whole library | 52,255,024 | 1,758.5 | 29.0 | 610 slots, per slot 20.8-30.7 KB/s |
| Sound GET slot 600 (readback) | 187,500 | 5.93 | 30.9 | |
| Project PUT P9 ← own skeleton | 4,096 | 2.13 | 1.9 | fixed cost ≈ 2 s: 1.2 s debug-loop preflight + init/open/EOF/re-init |
| Project PUT P9 ← P1 copy | 81,920 | 6.85 | 11.7 | 433 B pages, 6 ms pacing |
| Project PUT P9 ← pads archive | 57,856 | 5.19 | 10.9 | |
| Project PUT P9 ← pattern archive | 60,928 | 5.55 | 10.7 | |
| Sound PUT slot 600 (46,875 Hz, 2.0 s mono) | 187,500 | 7.69 | 23.8 | includes metadata write |
| Sound PUT slot 601 (26,250 Hz, 3.0 s mono) | 157,500 | 6.48 | 23.7 | |
| Reload / activation dance | — | 2.5-2.9 | — | project cycle + readbacks |
| Whole 60 KB project cycle: checkpoint, write, readback, reload | 60,928 | 12.9 | — | 2.22 + 5.55 + 2.45 + 2.70 |

Projection for a 12-chop crate of 2 s mono 46,875 Hz chops (2.25 MB): **about 92 s** of upload at 23.8 KB/s, plus
about 71 s if every chop is read back for verification, plus one ~13 s project cycle to assign the pads: roughly 3 minutes
verified, 1.75 minutes unverified. Sound reads are ~2.5× faster than project writes per byte.

## Latency (MIDI note → USB audio)

Method: input-only `sounddevice` stream on `EP-133` at 48 kHz, 128-frame blocks; the stream's ADC clock is pinned to a
sample index at the first block and a mark is taken right before each note-on (op-bridge's probe method). The test
samples open with an 8 ms noise burst, so onsets are read on a 2.5 kHz high-passed copy.

| Measurement | Result |
|---|---|
| Pad C "." (slot 600, 46,875 Hz), 20 trials, first non-zero sample (trial 1 starts from digital silence) | 2.96 ms |
| Same, burst crossing -20 dBFS, per trial | 3.08-4.21 ms, **mean 3.62 ms, std 0.28 ms, peak-to-peak 1.12 ms** |
| Pad C "0" (slot 601, 26,250 Hz), 10 trials, 2 ms-frame detector | all in the 2-4 ms frame, same as pad "." |
| Full-duplex stream (silence out), 10 trials | input works identically; its clock origin differs by a few ms (onsets read as -2..0 ms), so numbers from a duplex stream are not comparable. **Full duplex is not needed**: the input-only stream delivers audio |
| PortAudio-reported input latency | 88 ms (CoreAudio's buffer estimate; the ADC timestamps are compensated for it) |
| Cross-check of the audio clock base | during pattern playback the device's own MIDI note-out arrives 1.2-2.2 ms after the grid and the audio onset 1.6-2.0 ms after that MIDI arrival, measured on one clock; consistent with the 3.5 ms figure |
| Idle noise floor | digital zero (-240 dBFS); hits peak at -0.03 dBFS without clipping at amplitude 100, velocity 110 |

So the EP-133 renders a MIDI-triggered pad in about 3.5 ms with a third of a millisecond of jitter, about half the
8 ms measured on the OP-1 Field with the same method.

## Pattern timing (4 bars, two pads, one fader lane, Mac clock)

Project written to P9: pads C "." ← slot 600 (root 60) and C "0" ← slot 601 (root 61); pattern C01, 4 bars, 10 note
events (ticks 0, 192, 384, 576, 768, 864, 960, 1152, 1344, 1440 at 96 PPQN, notes 60/61 = pad roots, durations 24)
plus three low-pass fader records (parameter 3: 32767 at tick 0, 14000 at 384, 32767 at 768); empty B01 and D01; scene 1 =
[1,1,1,1] 4/4 with the cursor on scene 1; settings BPM patched to 120 on P2's genuine settings member. Readback identical,
reload OK, 6 s settle, then MIDI START plus 24 PPQN clock for 5 bars at 120 BPM from the Mac (clock send jitter std 0.12 ms).

| Measurement | Result |
|---|---|
| Expected hits found | **12 of 12**, including the two in bar 5 after the pattern looped |
| Audio onset after the grid time, 10 clean fine measurements | 2.96-4.21 ms, mean 3.54 ms, std 0.36 ms (the two low-passed hits fell below the fine detector's threshold; the 2 ms detector found them on time) |
| Jitter relative to the first hit | std 0.36 ms, peak-to-peak 1.25 ms |
| Device MIDI note-out after the grid time | 1.16-2.18 ms, mean 1.53 ms, channel 1, notes 60/61 as authored, velocities as authored |
| Pitch | pad "." hits are 880 Hz, pad "0" hits 440 Hz: both samples play at native pitch with root = event note, and the 26,250 Hz sample is resampled correctly |
| Low-pass lane | hits at 576 and 768 have 30-40 dB less energy above 2.5 kHz than the others; the hit at tick 384 (same tick as the 14000 record) is unfiltered and the hit at 768 (same tick as the re-open record) is still filtered: **the group fader latches but slews**, so a change is not complete within the first ~60 ms and is complete 500 ms later. Place automation ahead of the hit it should shape |
| Silence | none between start and the stop message (0.0-9.99 s of continuous programme) |

## Writes (each with checkpoint, readback and diff)

| # | Target | Bytes | Result |
|---|---|---:|---|
| 1 | P9 ← its own 6-directory skeleton | 4,096 | identical |
| 2 | P9 ← copy of P1's archive, then reload | 81,920 | identical; device switched to P9 |
| 3 | sound slot 600 ← kob-test-46875 PCM + metadata | 187,500 | identical; device filled `sound.*` defaults (amplitude 100, oneshot, root 60, release 255, `sample.end` 93750, crc) |
| 4 | sound slot 601 ← kob-test-26250 PCM + metadata | 157,500 | identical; `samplerate` 26250 kept |
| 5 | P9 ← P2's archive with pads C p10/p11 reassigned (compiler base-archive mode), reload | 57,856 | identical; pad records decode to slots 600/601, trim 93750/78750 frames, roots 60/61 |
| 6 | P9 ← same plus pattern C01, empty B01/D01, scene, BPM 120, reload | 60,928 | identical; played as authored |
| — | fast-live write during playback | — | skipped (Tyler) |

Failed writes: none. Debug frames: none. Status rejections: none. The device was left with P9 holding the test project
and P2 active again (`scripts/restore_active.py 2`); slots 600 and 601 hold the two test samples (delete with
`epsysex` `delete_sound` and the acknowledgement string if unwanted).

## Protocol facts checked against this device

Confirmed (source in parentheses):
- Product byte 0x33, request-id framing, packed7, FILE INIT/GET/PUT/LIST/STAT/METADATA shapes: `epsysex.FileClient` worked unmodified for every operation (sysex-protocol.md, file-protocol.md).
- Identity Reply carries zeroed version bytes on OS 2.5.x (sysex-protocol.md).
- Project write flags 0x06, parent 2000, name "09"; reload by `{"active": fid}` on node 2000 plus group/pad re-selection; a never-activated slot reports no active group or pad (file-protocol.md).
- Native-shaped archives read back byte-exact after a write, including compiler-built archives in base-archive mode (file-protocol.md normalization note). Their files were in the device's order already; in another order only the files are byte-exact (addendum "2026-12-24, live controls and fine pitch", fact 8).
- The compiler's TAR dialect: zero-change rebuilds of P1 and P2 are byte-identical to the device's archives (project-format.md, tar.py).
- Pattern header `[0, bars, count, 0]` on all 24 device-written members of P1 (project-format.md).
- Scenes: 712 B, header `[0,0,0,0,0,4,4]`, trailer byte 3 = cursor (2 on P1, 1 on P2), song length at byte 11 (project-format.md). External MIDI START plays the cursor scene (coverage.md).
- fx_settings 160 B; sidechain routing words on P1/P2: A = 0x0600 (source pads 10, 11), B/C/D = 0x8000 (destinations), matching the documented bit layout (project-format.md).
- MIDI note → pad map: notes 60/61 trigger `pads/c/p10` (".") and `pads/c/p11` ("0"); event pad bytes `(pad-1)*8` played the right pads (midi-reference.md).
- Event note is emitted as the MIDI note and sets pitch relative to the pad root; root = note gives native pitch (measured-curves.md).
- Device sends on channel 1 (TE guide setting 110; observed).
- MIDI clock in (setting 101) + START + clock from the Mac drives the sequencer; MIDI stop ends playback (midi-reference.md, TE guide).
- Sound upload flags 0x05 with `samplerate`/`channels`/`format`/`name` metadata; byte-exact readback; 26,250 Hz content accepted and played correctly (file-protocol.md).
- All FILE I/O serialized through `/tmp/ep-device.lock`; one process at a time throughout (file-protocol.md).

Contradicted or extended:
- "Slots 600-999 appear free" (ko-bridge brief, memory): **false on this unit**, 700-792, 800-870 and 900-978 held user content. LIST first, always.
- Pad records are **27 bytes** on every device-made archive here (P1, P2, P3 pads), where project-format.md calls 26 B native and 27 B a Sample-Tool artefact. Either OS 2.5.x writes 27 B natively or these projects passed through the Sample Tool; 27 B is what the compiler emits and the device accepted and played.
- Settings member is **224 B** on both P1 and P2 with bytes 220-223 = `[0, 4, 3, 0]`, not the `[0, 1]` tail the docs report for 2.5.1. TE's OS 2.5 notes say scale and key are **saved per project** (whats-new), which answers coverage.md's open "scale/root scope" question in favour of the project; bytes 220-223 are the candidates, not decoded here.
- Fader automation **slews** rather than switching at its tick (see Pattern timing); the docs describe latching only.
- Setting 101 applied as soon as "1 0 1" was typed after SHIFT+ERASE ("IN" flashed); TE's guide says to press ENTER after the code. MAIN returns to the normal screen.
- Memory size is not visible to the protocol (STAT sizes are 0 on directories); TE's guide gives only the 128 MB ceiling.
- The device populates a fresh slot's `sound.*` metadata itself after an upload (amplitude, playmode, root, release, sample.end, crc); the client only needs the stream fields.
- The identity family/member pair is 0x0020 / 2 (not in the docs).

Not tested (CC 12/13 were later, see the addendum "2026-12-24, live controls and fine pitch"): Program Change, bank select, CC 12/13, keys mode, song-mode playback, the EP Sample Tool's acceptance of the generated .pak, deleting a slot, the ~6 s post-reload settle window the docs recommend (honoured, not probed).

## Human steps

Only one setting had to be changed at the device; everything else (project switch, pad assignment, sample upload,
playback start/stop) was done from the Mac.

1. Before the pattern test, Tyler set MIDI clock to receive: **SHIFT+ERASE**, then typed **1 0 1** on the pads; the display showed **IN** briefly and returned to the system-settings entry screen (no ENTER was needed). **MAIN** returned the device to its normal screen. The previous value was not recorded; TE's default is 100 (off).
2. Tyler chose to leave MIDI clock on receive (101) after the spike; to restore: SHIFT+ERASE, type the previous code (1 0 0 for off), MAIN.
3. The device must be on its normal screen (MAIN) for MIDI notes and clock to play pads; it was.

## Recommended device-layer API (MCP tools)

1. `get_status` — ports, audio device, active project/group/pad, library count and bytes, lock holder, last backup.
2. `backup_device` — full projects + sounds + metadata backup as a job (about 30 min for 52 MB), or projects only in seconds.
3. `list_sounds` — occupied slots with size, name, rate, channels; the only way to find a free slot.
4. `upload_sound` — WAV in, native PCM out, free slot (or explicit overwrite acknowledgement), byte-verified, returns frames for the pad record.
5. `describe_project` — decoded view of a slot: pads with slots and trims, patterns, scenes, cursor, BPM, FX, sidechain.
6. `write_project` — JSON (pads, patterns, fader lanes, scenes, BPM, FX) compiled over the slot's current archive; checkpoint, write, readback-diff, reload; returns timings.
7. `assign_pads` — slots to group/pad with trim, root, play mode and release (a thin `write_project`).
8. `write_pattern` — one group pattern with notes and fader lanes, plus the scene cursor (a thin `write_project`).
9. `select_project` — the activation dance, later the double-buffer deploy (write an inactive slot, switch at a bar).
10. `play_pattern` — MIDI START + clock at a BPM for N bars (device in clock-in mode), optional USB-audio recording with marks.
11. `play_notes` — timed note events on the pad map for live auditioning and finger-drumming from the model.
12. `record` — input-only USB capture for N seconds to WAV with marks; levels and onsets.
13. `measure_timing` — onsets against an expected grid (the oracle used here) for latency and jitter reports.
14. `human_steps` — exact key presses for the settings the protocol cannot reach (clock 100-102, channel 110-127, USB audio 510/511, sample rate 500-502).
15. `restore_checkpoint` — write a saved TAR back to its slot (undo for 6).
16. `job_status` — progress and result of long operations (backup, crate upload).

## Addendum: server build (same day)

The MCP server (27 tools, `src/ko_bridge/server.py`) and 11 functional tests were written after the spike. Two findings
from running the tests against the device:

- **Playback right after FILE traffic misbehaves.** Twice, when a note or MIDI START followed a FILE session (a project
  GET, or a project switch) within about 3 s, the USB audio output froze on one repeating 49-sample packet (a constant
  -8 dBFS buzz at 48,000/49 ≈ 980 Hz with a DC offset) and, in the START case, the sequencer fired three note-ons at
  t = 0 and nothing more; the following metadata session then timed out. A passive listen showed no debug frames, the
  idle stream returned to digital silence, and a power cycle (Tyler) cleared the state. The epsysex docs already advise a
  ~6 s settle between write/reload and transport; ko-bridge now waits 6 s after **any** FILE session before playing or
  recording, describes the project before that wait, warns when a take's level is constant for 1.5 s, and warns when the
  device's notes all arrive within 50 ms of START. With that rule all tests pass.
- **Latency re-measured by the server's live-note path:** hits arrive 1.8-3.3 ms after the note (high-passed onset above
  -30 dBFS), consistent with the spike's 3.0-4.2 ms burst-crossing figure.

Human steps added: one power cycle (hold the power switch off, wait, power on) after the timed-out session.

## Addendum: first songs, the sample library, song mode (same day, later)

- **A jungle track through the server.** `scripts/jungle.py` (170 BPM, E minor, factory sounds, one 4-bar scene) and
  `scripts/jungle_song.py` (four scenes: intro, drop, breakdown with a melody, second drop; song order 1-2-3-4-2) were
  written to P9 with the normal checkpoint, write, readback, reload cycle (61,440 and 71,680 bytes, identical). Under the
  Mac's clock the device returned exactly the expected note-ons (282 for eight bars of the drop, 78 for four bars of the
  breakdown), transpositions included. Sounds were chosen from TE's display names (read from the backup's slot metadata,
  since FILE LIST only carries node names) and the key was set by measuring the samples' pitch.
- **Companion sample library** (`ko_bridge.library`): 613 sounds indexed in about a second from the backup PCM, with
  measured length, attack, decay, sustain, brightness, pitch and confidence, low/high energy shares; a category from the
  name where TE's names say something (283 sounds), otherwise guessed from features and bank (327, marked "guessed");
  descriptors; free tags; search by words, labels, length, pitch class, bank. Pitch estimation agrees with TE's
  `sound.rootnote` metadata on pitch class for the bass and melodic banks once the autocorrelation search starts past the
  first dip (the first version read 60 Hz subs as 2 kHz and, with an "octave rule", the reese an octave low; for a
  periodic tone the autocorrelation at twice the period is as high as at the period, so no such rule is safe). Events
  can now be written in concert pitch (`concert: "E4"`) and the bridge computes the note byte from the sample's pitch.
- **Fader slew confirmed in use:** the low-pass lane shaped the drop as written; automation placed on the same tick as a
  hit does not reach that hit.
- **Song mode plays the written order.** With MIDI clock set back to internal (SHIFT+ERASE, 1 0 0, MAIN), hold MAIN +
  ENTER opens the song list editor and SHIFT+PLAY plays the song from the start; the device ran the five positions at
  169.1 BPM by its note stream (170 nominal), stopped by itself after the last position, and the recorded MIDI shows
  intro-like, drop-like, breakdown-like and drop-like positions in the written order. The Mac's START still plays only
  the cursor scene, as the epsysex docs say. **Start burst:** at the first SHIFT+PLAY the device emitted about 140
  note-ons within 50 ms (several bars' worth of hats and shakers) and the intro position came out two bars short; the
  rest played normally. The epsysex docs report note floods when transport starts soon after a write; here the last FILE
  session was minutes earlier, so the cause is open (a second start was not taken). `scripts/record_song.py` records a
  song-mode run from its first note, measures the tempo from the hats, and flags such a burst.
- **Mix:** per-band RMS over the recording put the sub 25-30 dB above the hats in the first mix; raising the hats and
  shaker and lowering the reese and sub by 6-18 amplitude units brought the high band up 6 dB. A per-group mix report
  and MIDI-based grading for dense beats are proposed as follow-ups.
- Device state at the end: P9 holds the four-scene song (cursor on the drop), slots 600/601 hold the spike's test tones,
  MIDI clock is internal (100) after the song-mode test, P2 was the active project before the day's work.

## Addendum: dubstep, hands-free rendering, fader slew by rate (same day, evening)

- **On internal clock the device ignores the Mac's START entirely** (measured: two bars of START + clock produced no
  notes and digital silence). Mac-driven playback therefore needs MIDI clock on receive (101), set once and left; the
  device's own song mode needs internal clock and can only be started on the device, so the bridge never relies on it.
- **render_song** records a whole song with nobody at the device: per song position a cursor-only project write (the
  scenes member changes in exactly one byte, verified offline and on the device), a 6 s settle, START + clock for the
  scene's longest pattern, recording, MIDI grading, then the pieces are stitched. The 32-bar dubstep song rendered in
  about 2.5 minutes to a 54.9 s WAV with 666 of 669 expected note-ons (the three missing are same-tick collisions).
- **Wobble depth versus rate** (low-pass fader lane on the bass group, square between 0.18 and 0.95, 140 BPM, measured
  as 300-1500 Hz energy per 16th): quarter-note wobble swings about 25 dB (the fader closes and opens fully), eighth-note
  wobble 5-12 dB, eighth-note triplets about 3 dB, 16ths flatten out. So the group fader slews fully in under ~200 ms
  but not in ~100 ms; for an audible wobble keep the lane period at an eighth or slower at this tempo.
- **Sidechain routing** is written from the spec (`fx.sidechain_sources`, `sidechain_destinations`, length, shape); the
  fx member's routing words read back as authored (kick pads p07+p08 as sources, groups B and C ducked, D cleared).
- **Concert pitch** worked across three instruments at once (buzz bass at E1 = note 43, reese E2 = 49, sub E1 = 46,
  cello pluckz E4 = 71), confirmed by the device's note output.
- Mix: v2 raised the high band about 5 dB by lifting hats, rims and ride and trimming the sub layers; the sub band stays
  about 8 dB above the low-mids, which suits the genre. No clipping (peak -0.7 dBFS), no gaps between stitched positions.
- Human steps today: one setting change (MIDI clock to receive, SHIFT+ERASE, 1 0 1, MAIN), done once. The two earlier
  requests to time a SHIFT+PLAY were a mistake and will not recur; `scripts/record_song.py` remains for recording the
  device's own song mode when Tyler wants to use it himself.

## Addendum: synthesized sound set, drum and bass render, and three more device facts (same day, night)

- **Original sounds instead of factory ones.** `scripts/synth.py` renders a 34-sound set at the device's 46,875 Hz in under two
  seconds: drums (sine-sweep kicks with click transients, snare body plus band-passed rattle, a four-burst clap, 808-style
  metallic hats and ride, shaker, rim, tom, FM zap), basses with the wobble baked in (detuned band-limited saws through a
  resonant 24 dB low-pass swept by an LFO whose period is a 16th-note multiple of the song tempo, one bar long, plus FM
  growls), a sub, an FM electric piano, an FM bell, a Karplus-Strong pluck, a detuned-saw pad and a formant "vowel" pad
  (stereo via per-channel chorus), a two-bar riser, an impact and a crackle texture; pedalboard supplies chorus, reverb,
  compression. `scripts/upload_set.py` uploaded them byte-verified into slots 602-635 in 7 minutes and tagged them in
  the library. Baked wobble measured on a 5 ms grid: 20-30 dB of filter modulation at every rate (the device's fader
  slew made eighth-note wobbles 5-12 dB and triplets inaudible), and 23 dB survives in the full mix.
- **Which scene the Mac's START plays is device-state dependent.** Four controlled probes on the same project: swapping
  scenes 1 and 2 swapped what played; cursor 2 and cursor 3 (cursor-only and full writes, verified) still played scene 1.
  Earlier the same day the cursor byte did select the scene (dubstep render, jungle breakdown test), so the device's own
  screen state decides. `render_song` and `play_pattern(scene=n)` now copy the wanted scene into slot 1 for the play and
  restore the scene list afterwards, which works under both behaviours (checked: restore is byte-identical).
- **Notes vanish silently under voice pressure.** A breakdown with three stereo pad voices plus two stereo choir voices
  held a bar each with long releases, a 5.5 s crackle loop, ride, arpeggio, sub and electric piano lost 12-19 of 172
  note-ons per render, including a lone piano note at a quiet moment; staggering same-tick events by 1-6 ticks recovered
  7, thinning to two-note voicings, one choir voice, shorter releases and no crackle recovered the rest (162/162). The
  device emits no MIDI for a trigger it refuses, so MIDI counts are the oracle.
- **The output compressor's drive adds gain.** With drive 0.45 the drops sat at 0 dBFS with clipped samples whatever the
  pad levels; drive 0.22 plus pad levels about 6 dB lower gave -1.4 dBFS peaks and no clipping. Clipping shows in the USB
  capture as samples at full scale.
- `scripts/dnb.py` (six 8-bar scenes, 174 BPM, E minor; group level lanes carry the dynamics: intro 0.75 rising, drop
  0.8, breakdown with a one-beat silence) rendered hands-free four times while the mix was tuned; v4 matched every
  expected note-on (95, 236, 267, 162, 272, 117) with a 24 dB dynamic range between intro and drop.

## Addendum: reading the library, and riddim from library sounds only (same day, late)

- Tyler's verdict on the synthesized drum-and-bass track: strange timing, hollow small drums, stiff synth; the factory-only
  jungle remains his favourite; no more synthesis. Likely causes, now avoided: synthesized drums, equal velocities and static
  timbres, and 1-6 tick staggers that fall between the Mac's 24 PPQN clock pulses (a tick is 1/4 of a clock; the device
  must interpolate anything off a clock multiple). Rule: every event on a multiple of 4 ticks; swing is +8 ticks, triplets
  16 or 32 ticks; movement comes from velocity, the mute group, pitch and filter lanes.
- **The library now reads its own character.** Each sound has spectral flatness, bandwidth, body and presence shares,
  crest factor, decay shape and stereo width, a one-line character description ("short, unpitched, noisy, very bright,
  clicky attack, decays fast") and an automatic name for the 238 placeholder-named slots (Pocket Operator imports, per
  Tyler). The 243 user slots cluster into eight groups: 17 hats and cymbals, 28 kicks and low tones, 20 C-pitched bass
  tones, 63 short pitched hits around C and F, 45 snares and percussion, 22 long C2 sustains, 12 bright pitched shorts,
  36 long textures; tagged po-group-N; `docs/library-catalog.md` lists all 655 sounds.
- **Riddim from library sounds only** (`scripts/riddim.py`): factory kick, snare, clap and cowbell layered with PO hats
  (28 and 89 ms), a PO kick click, a PO snare and tick ghosts; basses from "wlobb wobb", "growly", "tb3x3 punch", "mud",
  "phonec grr", "tock", "uggbass", "rude twang", a native-F1 PO bass tone and the boop; sub from "thirty seven sub".
  Gating: every bass pad in the mute group, so each hit cuts the last. Drops and sub drops: the group pitch lane
  (0.5 is neutral, 0.0 an octave down). Risers: pitch and high-pass lanes on held strings. Six scenes rendered hands-free
  with every note-on matched (72, 190, 217, 233, 82, 231), no clipping, 8 dB between break and drop, a written silent
  beat before the last drop. The ten synthesized riddim basses uploaded earlier sit unused in slots 636-645.
- **Sample names: 19 characters were rejected.** Uploading "reverse_crash_1_bar" (19 ASCII characters) failed at the
  metadata write with status 1 "invalid length" after the PCM had already landed, leaving a nameless slot ("644.pcm");
  16-character names had all succeeded. The epsysex docs give 20; ko-bridge now clamps names to 16. The nine synthesized
  riddim slots (636-644) were deleted at Tyler's request after confirming each one's name.

## Addendum 2026-12-24: what a project write leaves in the slot, and START plays the cursor's scene

Measurements on the same instrument. The firmware version of the unit on that day was not read, so whether the differences
from October come from an update is not known.

- **A project write replaces the slot's files with the archive's. The active project, in addition, always has a file for each
  of its 48 pads, also for those the archive lacks.** Eight writes to project 8, with project 9 or 8 active, each read back:

  | Slot | Archive written | Slot before | Slot after | Identical to what was sent |
  |---|---|---|---|---|
  | not active | a device-written full archive, 57,856 B, 52 files | 62,976 B, 57 files | 57,856 B, 52 files | yes |
  | not active | a sparse archive, 10,752 B, 6 files | 57,856 B, 52 files | 10,752 B, 6 files | yes |
  | not active | the empty archive, 4,096 B, 0 files | 10,752 B, 6 files | 4,096 B, 0 files | yes |
  | not active | the sparse archive again | 4,096 B, 0 files | 10,752 B, 6 files | yes |
  | active | the empty archive | 58,880 B, 53 files | 53,248 B, 48 files (the 48 pads; no pattern) | no |
  | active | the full archive, 52 files | 53,248 B, 48 files | 57,856 B, 52 files | yes |
  | active | the sparse archive, 6 files | 57,856 B, 52 files | 58,880 B, 53 files | no |
  | not active | the empty archive | 58,880 B, 53 files | 4,096 B, 0 files | yes |

  A second trial on project 8, with the names of the files read back each time. The archives hold one pad file, the patterns
  named and, going by their size, the scenes:

  | | Slot | Archive written | Read back | Identical to what was sent |
  |---|---|---|---|---|
  | A | not active | A01, A02, A03, B01, C01, D01 (12,800 B) | 12,800 B; after the project was selected 60,928 B, with 48 pad files and the same six patterns | yes |
  | B | active | A01, B01, C01, D01 (10,752 B) | 58,880 B: 48 pad files and those four patterns; A02 and A03 were gone | no |
  | C | active | the archive of A again | 60,928 B: 48 pad files, six patterns | no |
  | D | active | the 58,880 B read back in B | 58,880 B | yes |
  | E | not active | the empty archive (4,096 B) | 4,096 B, no file | yes |

  So pattern, scene, settings and effect files are replaced exactly, active or not, and an archive with all 48 pad files reads
  back identical either way. Selecting a project has the device write out a file for every pad. Whether a pad file that an
  archive lacks is kept or written out anew, and with what bytes, is not known. `restore_checkpoint` therefore writes with the
  slot not active, requires every file to read back identical (in whatever order: the next addendum, fact 8), and then makes the project active again if it was. October's
  "Writes", row 5, agrees: a 57,856-byte archive over the 81,920-byte copy from row 2, on what was then the active project, read
  back identical, since it held all 48 pad files.
- **An external MIDI START plays the scene under the scene cursor**, four trials out of four: with the cursor on scenes 2,
  3, 1 and 2 the device played scenes 2, 3, 1 and 2. This corrects "Which scene the Mac's START plays is device-state
  dependent" in "Addendum: synthesized sound set, drum and bass render, and three more device facts", where cursor 2 and
  cursor 3 still played scene 1. The copy of the wanted scene into slot 1 described there is gone: `render_song` and
  `play_pattern(scene=n)` move the cursor for the play and move it back. "Protocol facts" and "Addendum: first songs, the
  sample library, song mode", which say that START plays the cursor scene, stand.

## Addendum 2026-12-24, live controls and fine pitch

Measurements on the same instrument, later the same day. Test sound: a 220 Hz band-limited sawtooth, 4 s, in a free slot; pad A "." of
project 8 in play mode key; the device's USB audio recorded on the Mac; pitch read from the strongest partial with a 2^18-point FFT.

1. **CC 12 and CC 13 are the active effect's knobs X and Y**, at once, on the group's ordinary channel (channel 1 was used). With the
   filter and the group's send at 1.0:

   | X | Centroid | Level |
   |---|---:|---:|
   | written as 1.0 | 4590 Hz | -37 dBFS |
   | CC 12 = 1 | 569 Hz | not noted |
   | CC 12 = 64 | 2030 Hz | -17.1 dBFS, the level without an effect |
   | CC 12 = 127 | 4563 Hz | -36.6 dBFS |

   So the filter is open at X 0.5, a low-pass below it and a high-pass above it. CC 13 at 1, 64 and 127, with CC 12 at 40, gave centroids
   of 1778, 2298 and 2831 Hz.
2. **The device stores those moves in the project.** After CC 12 = 64 and CC 13 = 127 the project's fx_settings read back with the
   filter's X = 0.504 and Y = 1.0, where 0.5 and 0.2 had been written: close to value/127, not exactly. In the check below CC 13 = 25
   was stored as 0.1953 and 102 as 0.8047, where value/127 gives 0.1969 and 0.8031. A tool's `effect.left` reports value/127, so it
   can be 0.002 off what the project holds.
3. **CC 12 = 0 and CC 13 = 0 are knob moves too.** After the bridge's reset of the controllers, which sent them, the filter that had
   been written at X 1.0 played at a centroid of 1050 Hz and -45.9 dBFS, and stayed so for the following plays. `panic` and the end of
   clock automation sent the same messages and so changed the project's effect. None of them sends CC 12 or 13 any more; a tool that
   moves the knobs sends them back to where the project had them.
4. **Pitch bend, CC 1 and CC 64 do nothing on a pad's ordinary note** (note 36 on the group's channel, play mode key): the pitch stayed
   within 0.7 cents, and a 0.3 s note with release 20 ended at its note-off with sustain or without.
5. **They work when the pad has a MIDI channel of its own** (pad `midi_channel` 2, messages on channel 2). Notes are then chromatic
   from the pad's root: with the root left at the pad's own note 36, notes 48, 43, 29 and 60 played +1200.0, +699.8, -701.9 and +2400.0
   cents. Pitch bend +8191, -8192 and +4096 gave +199.8, -199.9 and +100.1 cents; CC 1 = 127 a vibrato of 114.5 cents from peak to peak
   without a change in level; CC 64 = 127 held a 0.3 s note until it was set to 0. A note far above the root shortens the sample, which
   plays faster.
6. **Velocity** 127 against 40 was -15.3 against -24.7 dBFS on both routes.
7. **Fine pitch is byte 26 of the pad record, in cents upwards, unsigned.** Written 50: +50.4 cents, and the byte reads back 50. Pitch 1
   with 25: +125.7 cents. -50 as epsysex's compiler encodes it (`pitchFraction` in two's complement, byte 206): +205.6 cents. So a
   negative value must never be sent; tuning down is one semitone lower and the cents up, which is what the bridge writes.
8. **A write to a project that is not active is stored whole, but its files come back in the device's own order.** An archive with the
   files pads/a/p10, settings, fx_settings read back as fx_settings, pads/a/p10, settings, each byte for byte the same, 7,168 B both. The
   order is the byte order of the full names, directories included; all 436 project archives read from this device since October have
   it. The bridge compared the whole archives, called this a failed write and took it back. It now compares file by file.

**The new code on the instrument, through the tools (2026-12-25, project 8, all put back afterwards).** A write that added effect
settings to project 8 while it was not active was verified with `same_files` and loaded. `panic` left the stored filter at X 0.5,
Y 0.2. `play_notes` with fx_x 0.1 and then 0.9 moved the centroid from 2032 to 624 to 4600 Hz and sent the knobs back (stored 0.5039,
0.1953). `assign_pads(keep_unset=True)` with cents 30 changed byte 26 alone and played +30.7 cents; cents -30 wrote pitch -1 and 70
and played -31.3. With the pad on channel 2, bend 1.0 and -0.5 gave +199.8 and -100.1 cents and the next note was centred again.
`load_sound` put a stretch of a take into a slot and onto a pad in one call. `play_pattern` with fx_x 0.1 at step 6 played the first
hit at 2029 Hz and the second at 689. A first run of this check stopped when a file request made half a second after `panic` timed
out; with three seconds between them it did not. Whether `panic` was the cause was not established. The stuck-audio warning fires
on a held, steady test tone, which is a false alarm.

Not measured: CC 12 and 13 on a channel other than 1; what the other five effects do with X and Y beyond the names of their knobs;
whether sustain and bend act in the device's own keys mode; a pad whose own channel is also the device's.

## Addendum 2026-12-25: Lyria 4 stem edits against Google's documentation

Google's pages for Lyria 4 (the music generation guide, the prompt guide and the model page at ai.google.dev/gemini-api/docs) were read
in full and compared with the 23 requests of 24 December; 13 more requests then used Google's own wordings. 36 requests in all, 14
accepted ($1.40), 22 refused with the code `recitation` and not billed.

**Documented.** The call the bridge makes is the documented one: `lyria-4` on API version `v1beta`, `interactions.create`, an edit
through `previous_interaction_id`, WAV through `response_format`. One stem for each request: isolate, remove, add or swap. Pieces stay
editable for 55 days; a reference clip sent through the Files API ends that after 48 hours. Filters check the prompt, an uploaded clip
and the generated song, and a blocked request carries one of five codes (`prohibited_content`, `recitation`, `safety`, `blocklist`,
`content_blocked`) and is not billed. Results differ between calls with the same prompt. A song is about 45 seconds to 5 minutes long.
A reference clip can be used in two ways, chosen by the wording: as the style of a new piece, of which about 30 seconds are used, or
kept on its own timeline while something is built around it. The bridge offers the first.

**Measured.** Two pieces were edited: a 45 s groove of drums, bass guitar and electric piano, and the 90 s synthwave song with a singer
that Google's guide uses as its example, made from the guide's own prompt.

| The result would contain | Accepted | Requests |
| --- | --- | --- |
| Drums alone | 0 of 14 | 13 edits in eight wordings, among them the guide's own "Isolate only the drum kit and percussion." four times, twice on the guide's own song; 1 new piece following a reference clip |
| Bass alone | 2 of 9 | one wording accepted twice and refused once; the guide's pattern refused on both pieces; once from an uploaded clip |
| Drums and bass (electric piano removed) | 0 of 1 | the guide's pattern |
| One melodic part alone | 3 of 3 | electric piano, lead vocal, arpeggio synths |
| The piece with one part removed | 3 of 3 | bass, lead vocal, drums |
| The piece with a part added or swapped | 2 of 2 | a bass added; electric piano swapped for a vibraphone |
| A new piece | 4 of 4 | two from words, two following a reference clip |

Two of these were predictions made from the first five rows before the requests were sent: the arpeggio alone and the song without its
drums would be accepted. Both were. A 37th request went through the changed tool afterwards, "Remove the synth bass across the entire song while keeping
everything else unchanged." on the song, and was accepted ($1.50 in all).

- The seven refusals that were timed took 17 to 21 s; the accepted requests took 17 to 27 s and once 42 s.
- Lyria returns a text with every piece. For an edit it is the edit restated in the model's own words, whatever was sent: "Isolate the
  electric bass stem (in the sections where it occurs), removing the boom-bap drum kit and clean electric guitars. Keep the sections
  without electric bass silent." The piece had an electric piano and no guitar.
- A stem is rendered anew: the piece minus a stem is not the same audio as the rest. The isolated lead vocal of the 89.9 s song was
  80.7 s long.

**Inferred, not documented.** The refusals come from a check of the generated audio, not of the words, and drums or bass on their own
are too close to many existing recordings to pass it. Google does not say what `recitation` measures for music.

Not measured: whether another genre or an unusual kit changes the result for drums; the second way to use a reference clip; edits by
timestamp or section name, extending and prepending; a clip sent inside the request instead of through the Files API.

## Addendum 2026-12-25: hits land to the tick, and a beat made with the tools alone

**The rule "every event on a multiple of 4 ticks" was an assumption, and it is wrong.** It was written in October as a likely cause of
timing that sounded strange (see the addendum on reading the library), on the reasoning that the Mac's clock ticks once every 4 ticks and
the device has to guess anything between. It was never measured. Two measurements on project 7, which was empty and is empty again:

1. One pad, 84 BPM, 16 hits a beat apart, written 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 13, 14, 17, 22 and 23 ticks after the beat. Every
   hit matched; the offsets from the written times were 3.2 to 6.2 ms, standard deviation 0.8 ms. A tick at 84 BPM is 7.4 ms.
2. Two pads, a kick on each beat and a closed hat written 0 to 15 ticks after it, at 170 and at 90 BPM. The kick was found below 150 Hz and
   the hat above 6 kHz. The hat came after the kick by the written number of ticks: the difference from the expected gap was 0.7 ms on
   average with a standard deviation of 0.9 ms at 170 BPM (a tick is 3.7 ms; from -0.8 to +2.3 ms), and -0.1 with 1.5 at 90 BPM (a tick is
   6.9 ms; from -2.5 to +2.5 ms). Each single hit sounded 5.8 to 9.9 ms after its written time.

So a hit plays where it is written, to the tick, with about 2 ms of scatter. Swing and a pad placed a few ticks late or early are real,
and the grid of 4 ticks only made every groove coarser. The bridge's own timing grade read the second test as up to 50 ms early, because
it matches onsets one after another and two hits a few milliseconds apart confuse it: it is evidence for single hits only.

**A beat made with the tools alone.** A fresh agent that knew nothing of the bridge was given the server's tools, its guides and the
sounds on the device, and asked for the best beat it could make in project 8. In 27 minutes, 94 tool calls and no tool error it made an
80 s boom bap track at 84 BPM: a soul loop cut by trim into half-bar chops and reordered, layered snares, ghost notes, hats swung by 4
ticks, a bass line in key mode, the kick ducking bass and chops, low-pass lanes, six scenes and a song of seven positions. All written
notes played in the render; peak -1.3 dBFS. What it reported as missing, in the order of what it cost: timing finer than 4 ticks (see
above), any guidance on making a beat, a way to copy a pattern and change one bar (its two verses share one drum pattern, and its hook
pattern is 143 hand-written events), a reading of the key, chords and tempo of a sample (two models named different chords for one loop,
and a vocal went in 55 cents sharp), levels or a solo of one group, and effect moves in a rendered song. Nobody had judged the track by
ear when this was written.

**The pattern features built on this, on the instrument (2026-12-25, project 7, emptied afterwards).** A two-bar pattern was written from
a drum grid with swing 62, the snare shifted 3 ticks late, velocities humanised by 8 and a four-hit snare roll, and a second pattern as a
copy of it with another second bar. Read back from the device: the off sixteenths of the hats stood 6 ticks late, the snares at ticks 99,
291, 483 and 675, the roll at 699, 723 and 747 after its first hit gave way to the louder snare on the same tick, and the copy held the
first bar unchanged and the new second bar. Played at 90 BPM, all 47 and 44 notes sounded, and the first twelve note-ons the device sent
back for each scene came 0.6 to 3.1 ms after the places the grid had given them.

**A second beat with these features, and two more device facts from it (2026-12-25).** A second fresh agent, with the grid, the feel
fields, `copy_of` and the beats guide, made a 120 s track at 88 BPM in project 6: seven scenes in a song of eleven positions, swing 60,
the snare 2 ticks late, ghost notes, rolls, and variations made by copying a pattern and changing bars. 100 tool calls, one tool error (a
wrong argument name), 28 minutes. It no longer reported the writing of patterns or missing guidance as a cost. What cost it most was
again a reading of the loop's key, tempo and bass notes, then the lack of a solo or mute for one group. It found two things, both then
measured on project 7:

- **The last three ticks of a pattern are lost on the last pass of a play.** A one-bar pattern with hits on ticks 0, 96, 376, 380 and
  383, played for one bar at 100 BPM, sent back four note-ons, and for two bars nine: tick 383 played when the pattern went round (2.397 s)
  and not at the end. The Mac's last clock pulse of a play comes at tick 380. A negative `shift` had carried the hat of the first beat
  round to exactly that tick. A shift now stops at the first tick and four ticks before the end.
- **A note can be held longer than a bar.** The bridge refused durations over 384 ticks. A pad in key mode with a 12.6 s sample and
  release 10, played at 100 BPM, sounded for 4.85 s with a duration of 768 ticks and for 2.45 s with 384. The limit is 16 bars now; two
  bars are what was measured.

## Addendum 2026-12-25: why one beat was a tangle and the next was not, measured group by group

The owner heard both beats of the day. Of the first: "the sounds chosen are generally good", but "a spaghettified mess", "the rhythm and
melody are bizarre and unpleasant". Of the second: "substantially better". Both use the same soul loop (slot 646) under new drums and a
new bass. To find the difference, each project was copied into project 7, a scene was added for each group alone, and the hook was
recorded four times. The notes below were read from those recordings by spectral peaks (tuning and pitch classes) and by autocorrelation
below 260 Hz (the bass note of each beat). The method read an Em7 chord sample as E, G, B, D and five single-note factory sounds as the
notes in their names, and synthetic chords at 0, +35 and -20 cents within 1 cent.

**The loop.** 12.632 s: 4 bars at 76.0 BPM, starting on a beat. C minor, 33 cents sharp. Bars: C#maj7, G7, Cm, Cm. It has a bass line of
its own.

| | First beat (84 BPM, loop +1.62 semitones) | Second beat (88 BPM, loop +2.54 semitones) |
| --- | --- | --- |
| Loop as it sounds | D minor, 6 cents flat; bars in the hook Dm, Am7, Dm, F (slices reordered) | D# minor, 13 cents flat; bars E, A#7, D#m, D#m (the loop's own order) |
| Loop's own bass, per beat | D A A A# C . . F, twice | E E E . G+ G+ G+ D# D# A# D# D# D# A# A# B (G+ is halfway between G and G#) |
| Added bass, per beat | F F A A C C . E, then F F A A C C G G# | E+ E E E A# . G A# D# B D# E D# A A# B (E+ is halfway between E and F) |
| Both basses on different notes | 9 of the 13 beats where both sound, two of them a semitone apart | the added bass starts every bar on the root of the loop's chord (E, A#, D#, D#), within half a semitone in the first |
| Lead | 24 notes on an electric piano and a voice; in two of four bars its strongest notes were G, D, G#, B against the loop's A, F, D, C | 2 events: a sung phrase and a saxophone lick from the same recording, 8 dB under the drums |
| Hits in the hook pattern | drums 143, bass 20, loop 11, lead 24 | drums 118, bass 21, loop 9, lead 2 |
| Levels alone, RMS dBFS | drums -19.0, bass -20.9, loop -20.0, lead -21.8 | drums -18.9, bass -20.7, loop -20.2, lead -27.3 |

So the first beat had two bass lines that disagreed and a lead written without knowing the loop's notes; the second had one bass line in
effect, because the added one kept to the loop's chords, and no invented melody. Neither agent could read the loop: two listening models gave two
different chord progressions for it, and neither matched what is measured here.

**Time stretch keeps the key.** The loop on a pad with time_mode "bpm" and sample_bpm 76, in a project at 88 BPM, sounded for 10.95 s
(12.632 * 76 / 88 = 10.91) and still read as C minor, 32 cents sharp; unstretched, 12.65 s and 33 cents. The agreement of the spectral
peaks on one tuning fell from 0.81 to 0.21 under the stretch: the pitch is smeared. How that sounds was not judged.

**Lyria does not keep the key it is asked for.** Read the same way, the groove asked for in E minor at 90 BPM (24 December) is in F
minor at 90.0 BPM, and the example song asked for in A minor at 112 BPM reads as F# major or D# minor at 112.0 BPM. Tempo was kept both
times, the key neither time. The older note that the bridge's rough key estimate "has been wrong on pieces with a clear key" compared it
with the key that was asked for, not with the key that was played.

**The tools built from this, on the instrument (2026-12-25, project 7, emptied afterwards).** `analyze_music` on slot 646 answered with
the reading above in about 2,000 characters, and with a target of 88 BPM gave the loop as it sounds there: D# minor, 13 cents flat, bars
Emaj7, A#7, D#m, D#m, which is what the recording of the second beat's loop group had shown. `play_pattern(scene=4, stems=True)` on copies
of both beats played each group alone in turn, about three minutes for four groups of four bars, and each time left the project at
exactly the bytes it had held, with its song and scene cursor. For the first beat it reported the bass and the loop on different bass
notes in 7 of the 11 beats where both sound, and the lead a semitone from the others' notes in two of four bars. For the second it
reported the bass and the loop on different notes in 8 of 15 beats (F against E, G against G#, B against A#) and nothing about the lead.
So the beat that was preferred is not clean by this measure either; whether a beat with one bass line sounds better still is the next
thing to hear. A first version of the rule called a lead that dipped to D3 a second bass; a bass is now a note below C3.

**A third beat, with these tools (2026-12-25, project 7).** A third fresh agent read the loop with `analyze_music` twenty seconds into its
session, pitched it by 3 semitones less 27 cents for 89 BPM, and wrote the bass with `tuning_cents`. 91 tool calls, 31 minutes, a 140 s
song of nine scenes in thirteen positions. It left no record in the library; the first two agents had left 47 and 127 clips there from
guessing at notes. Its hook, recorded group by group: loop and bass 4 cents apart (15 in the second beat), the bass on the root of the
loop's chord at the start of every bar (E, A#, D#, D#), bass and loop on different notes in 9 of the 13 beats where both sound. Above
8 kHz the whole song is 11 dB stronger than the second beat. How it sounds had not been judged when this was written.

What the run corrected in the tools:
- The warning about notes a semitone apart called a loop on Emaj7 wrong against a bass on E, because of the chord's own D#. A semitone
  that one group plays inside its own bar is harmony and no longer counts. With that, the warning is given for the first beat (its lead's
  G# and B against A and C) and for neither of the two later ones.
- Two bass lines on different notes are in all three beats, the preferred one included, in 7 of 11, 8 of 15 and 9 of 13 beats. The
  sentence about it now states the fact and no longer tells the agent to keep one bass. What does separate the first beat from the
  second: its bass began no bar on the root of the loop's chord (F, C, F, C under Dm, Am7, Dm, F), and the second's began every bar on it.
- A slot number given as a number instead of text was refused six times; it is accepted now.
- `render_song(positions=[3, 4, 10])` played two scenes and then failed on the third, because `positions` are scene numbers and the
  agent meant places in the song. The numbers are checked before anything plays, and the message says what they are.

**A verdict on the third beat, and a jam to order (2026-12-26, project 5).** The owner on the third beat: "it's better! Its unclear what
the beats are trying to achieve. They need a strong direction from the beginning." Asked for one, he gave it: a lo-fi hip hop jam in
A flat minor with room to improvise guitar over. Before the run the beats guide got an opening part, "Direction before sounds" (four
lines to write first: style and mood, the one idea, the key, what the beat is for; the idea alone first, heard in bar one, other sections
made by taking parts away), a part "A beat to play over", and a lo-fi tempo range and grid. Checked on the instrument first: five
`concert` notes at one step on one pad in key mode sound as a chord (the recording read G# B D# F#, 4 cents flat). C flat and F flat,
which A flat minor needs, were refused as note names and are accepted now.

A fresh agent with only the server and the owner's sentence made a 5 minute 28 song at 76 BPM: six scenes of eight bars in thirteen
positions, one electric piano loop (Abm9, Emaj7, Dbm9, Ebm7, home in bar 8), no lead, bar 8 nearly empty. 97 tool calls, no errors,
about 45 minutes. Read from the recording section by section: G# minor in all thirteen, 2 cents flat, the bass on the chart's roots.
Between 250 Hz and 1.2 kHz the song has 5 dB less of its energy than the third beat, and 5 dB less between 1.2 and 2 kHz. A blind
`listen` beforehand had called the third beat's idea "clear in the first four bars", which the owner did not find: a model's word on
direction is worth little. How the jam sounds had not been judged when this was written.

What the run corrected:
- The library had the factory electric piano (slot 515) at C3. It sounds at C5: 522 Hz at full level, 131 Hz at -55 dB. The agent's
  chords came out two octaves high, in the guitar's range, and tuning, note names and the clash report all looked right, since none
  of them reads octaves; it noticed from the missing energy below 250 Hz. Cause: the period, 89.8 samples, is sampled off its top at
  lag 90 (0.981) and nearer it at lag 358 (0.986), and the estimator took the highest sample. It now takes the shortest period whose
  peak, read between the samples, is within 3 % of the highest. Of 711 library sounds 35 moved, all upward by one or two octaves
  (or from one unpitched reading to another); the 19 confident ones were checked against their spectra, where the old pitch lay 17
  to 83 dB under the strongest partial in all but one. Among them: "string_pluck_A3" from A2 to A3, "mute strato" and "high pan" onto
  the device's own root notes. The index was corrected in place, with a copy beside it.
- A first voicing of the chords read as B major, the relative major, and cost a render: the guide says to keep the key's own note
  lowest and frequent.

Not built, from the agent's log: a chord helper (names in, voicings out), the names of the notes that were not played when the voices
ran out (only their number is given), an argument the server does not know is dropped without a word (`text` for `query`), fader
values in Hz, a pitch wobble on the keys, a faster song render.

**The jam's verdict, and a second one (2026-12-27, project 3).** The owner on the jam: "safe rather than distinctive is a perfect summary.
The main instrument on the track is clanging and atonal as well."

Why it clanged, measured on the take of the electric piano alone:
- The factory "epiano 360" (slot 515) has a hammer partial at 5.76 times its note (3,010 Hz over 522.8), 12.5 dB under the note in the
  first 150 ms. Played one to two octaves down in five-note chords, it put partials at 597, 1,063, 1,339, 1,423 and 1,790 Hz, 11 to 19 dB
  under the strongest one. Those are D, C, E, F and A, each 25 to 34 cents sharp: none is in the chord, four are not in the key.
- 11.9 dB under the whole was the energy more than 30 cents from any harmonic of the written notes in the attack, 19.0 dB in the sustain.
- Nothing had said so. analyze_music read the right key and a tuning of -2 cents, because the fundamentals were right; `listen`, asked
  for anything "harsh, metallic or out of tune", found nothing in it, before the verdict and again after it.
- Correcting the octave the day before had also filed the sound 25 cents flat (515.3 Hz): the hammer pulls the first peak of the
  autocorrelation. Concert notes written after that would have been sharp by as much. The jam was written before it and was in tune.

What changed: the period is read from the longer lag divided by the periods in it (523.1 Hz); a sound with a partial between its
harmonics less than 20 dB under its strongest gets the label "clangy" and a sentence in its character (26 of 727: congas, bongos, a
cowbell, and some melodic sounds); the beats guide says never to build chords from one, and that a style is not an idea.

The second jam, written by hand on this machine and not by a fresh agent: 74 BPM, one chord a bar, E flat held in every chord while
the bass sinks a half step a bar (Abm(add9), Eb7/G, Abm9/Gb, Db9/F, Emaj9, Eb7sus4 to Eb7, Abm(add9), Abm), a chord that skips like a record and a
record that brakes to a stop, cut from the jam's own recording, and a breakdown with the chords an octave down. The chords are nine rendered
stereo samples of a piano with harmonic partials only (slots 668-676, one pad each), with tape wobble of 6 cents. Off the written
notes in the recording: 30 to 35 dB under the whole in the attack, 34 to 36 in the sustain. The first version held B flat and E flat through every
chord and read as D# minor; more A flat in three chords and two bars of home at the end made it G# minor, by a small margin, since the held E flat stays strong: of
the full recording's thirteen sections eleven read G# minor and two D# minor, all within a cent of concert pitch.

Met on the way, not fixed: replacing a stereo sample that pads of the active project use makes the device store those pads' trim length doubled
(225,000 for 112,500 frames). It corrects that in the next write, so the write reads back differently, and the bridge reports a slot in an
unknown state. Writing the pads again cured it.
