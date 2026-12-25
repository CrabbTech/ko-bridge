"""What a model needs to know to wield the EP-133 through ko-bridge: guides and exact human key presses."""
from __future__ import annotations

import os
import re
import unicodedata

from . import config as C

REFERENCE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "reference")
MANUAL_FILE = "ep-133-guide.txt"
MANUAL_MISSING = ("manual not found: Teenage Engineering's EP-133 K.O. II guide is not distributed with ko-bridge. In a checkout run: "
                  "uv run scripts/fetch-manual.py (about 20 requests to teenage.engineering; docs/reference/README.md says more). An installed "
                  f"copy reads the same file from the folder reference in KO_BRIDGE_HOME: add --out <KO_BRIDGE_HOME>/reference/{MANUAL_FILE}. "
                  'get_guide("device") holds what was verified on the real device.')

QUICKSTART = """ko-bridge quickstart: a beat on the EP-133 in five moves.

1. get_status: the device must show midi and audio connected. Read midi_clock; play_pattern needs "in" (setting 101),
   which only the human can set: human_steps("midi_clock_in").
2. list_sounds: the shared library (slots 1-999, 128 MB). Factory banks: kicks 1-99, snares 100-199, hats 200-299,
   perc 300-399, bass 400-499, melodic 500-599. User sounds live above 600 but the range is NOT free by default:
   the list shows what is occupied and the first free slots. upload_sound puts a WAV into a free slot (byte-verified).
   To choose sounds, search_sounds (words, labels and measured features; semantic=True for meaning), find_similar_sounds
   (by example) and describe_library_sound: get_guide("library") says which to use when.
3. describe_project(n): what slot n holds. Pick an expendable slot (ask the human; get_status shows one if declared).
4. write_project(n, spec): pads (group A-D, keypad label "." "0" "enter" "1".."9", slot, trim, root, release, play
   mode), patterns (group, number, bars, events by 16th step or tick, fader lanes), the scene, BPM, FX. The bridge
   checkpoints the slot, compiles your spec over its current archive, writes, reads back, compares and reloads. The
   whole cycle is about 13 s for a 60 KB project. write_pattern and assign_pads are the short forms.
5. play_pattern(bpm, bars): MIDI START + clock from the Mac, recording the USB audio and the device's own note output;
   the result grades onsets against the grid (expected within ~4 ms, jitter well under 1 ms). play_notes plays pads
   live (3.5 ms latency). render_song(project) records a whole song position by position and stitches it, with nobody at
    the device. Listen with get_take / the WAV path, and run critique_take(take_id) for 4-band spectral balance plus a
    Gemini 3.1 Pro critique of the audio when GEMINI_API_KEY is configured (get_status shows it; without the key the
    result says no model was used). Never ask the human to arm or time a recording: the bridge drives playback; the
    one setting it needs is MIDI clock on receive (101), set once.

Musical & Chopping Rules (DO NOT synthesize raw math sine/saw WAVs or treat the K.O. II as a static ROMpler):
- Use chop_sample(wav_path, group="C", shared_slot=True) to slice a real breakbeat, a library sound or a recording across
  12 pads (pads 1..8 = structural beat-grid chops, 9/0/. = transient accents, enter = reversed REV pickup chop)
  referencing ONE shared sample slot via trim_start/trim_end (a LENGTH) and choke=True. generate_lyria_chop_group does
  the same with an instrumental loop from Lyria 3.5 (paid, needs GEMINI_API_KEY); when Lyria is unavailable it reports
  the error and nothing is synthesized in its place.
- External MIDI clock runs at 24 PPQN (1 MIDI clock pulse = 4 internal 96-PPQN ticks). Always snap sub-step offsets to
  multiples of 4 ticks (ko_bridge.groove.snap_tick_to_clock) so the clock follower never interpolates mid-pulse.
- Group faders slew over ~100 ms: pre-lead step jumps by 0.5 steps (12 ticks) using groove.compensate_fader_slew and
  never write 1/16th LFO spam on group faders (use live MIDI CC 12/13 or pitchwheel for fast modulation).

Rules the bridge enforces: every project write is checkpointed and read back; when what is read back differs, the
previous archive is put back and the write reports an error. restore_checkpoint(project) puts the slot back to its state
before the last write that was asked for, however often it is called; older states go by name (list_checkpoints). Sound
slots are never overwritten or deleted without the acknowledgement string, and what they held is copied into the library
first (load_sound puts it back). panic() stops whatever plays or runs and silences the device. Factory slots 1-599 are protected; system settings are
never touched (there is no protocol for them); one FILE operation at a time (long ones run as jobs: poll job_status)."""

DEVICE = """EP-133 K.O. II as verified on Tyler's unit (128 MB edition, OS 2.5.x) on 2026-10-16; see docs/spike-results.md.

Transport: USB MIDI (ports "EP-133") carries notes, clock and the TE SysEx FILE protocol; USB audio (OS 2.5+) is the
stereo main mix at 48 kHz on the Mac side (46,875 Hz inside the device). No mass-storage mode.
Pads: notes 36-83 trigger the 48 pads of the ACTIVE project: group A 36-47, B 48-59, C 60-71, D 72-83; inside a group
the keypad order is . 0 enter 1 2 3 4 5 6 7 8 9. The device receives on all channels by default and sends on channel 1.
Latency: note-on to audio 3.5 ms (0.3 ms jitter). Pattern hits under Mac clock: within ~4 ms of the grid, jitter 0.4 ms.
Pitch: an event's note byte is pitch relative to the pad's root byte (default root 60); root = pad note gives native
pitch, and any sound becomes a melody instrument by varying the note byte (KEYS mode by hand, semitones/concert events
here). A 26,250 Hz sample plays correctly (the device resamples per slot).
Fader lanes: level pitch time lowpass highpass fx attack release pan tune velocity modulation (ids 0-11), values latch
and SLEW: a change is not complete within ~60 ms, so place it ahead of the hit it should shape. The group FX send gates
the master effect entirely.
Project archive: TAR with 48 pad records (27 B here), pattern members (4-byte header + 8-byte records, 96 PPQN),
scenes (712 B, cursor = the scene external START plays), settings (224 B: BPM, fader bases, assignment; never fabricated,
only patched), fx_settings (160 B). Writes replace the whole archive; the bridge compiles your spec over the current one.
Throughput: sound upload ~24 KB/s, project write ~11 KB/s (+2 s fixed), reads ~25-29 KB/s; a 2 s mono chop uploads in
8 s, a 12-chop crate in ~1.5 min (3 min verified); a full 52 MB library backup takes 29 min.
After select_project or a write's reload, wait about 6 s before playing: the sequencer settles, and once the USB audio
output was caught stuck on one repeating 49-sample packet (constant -9 dBFS buzz) when a pad was hit 3 s after a switch;
takes carry a warning when that happens.
Not reachable from the Mac: every system setting (MIDI clock mode, channel, USB audio input mode, record sample rate,
swing...), so human_steps gives the exact key presses. Program Change is unmapped since OS 2.0.2: sounds and patterns
are chosen by writing the project, not by MIDI.
Hazards (epsysex docs, honoured here): pattern header byte 0 and pad byte 0 must be 0; a defined scene must reference a
pattern for all four groups (use an empty pattern for silence); automation values 0..32767; never fabricate settings;
never run two FILE sessions at once; an unsolicited debug SysEx frame means stop and power-cycle."""

PROJECT_FORMAT = """write_project spec (JSON):
{
 "bpm": 120,                                   // optional; patches the settings member (a device-written template is used if the slot has none)
 "pads": [ {"group": "C", "pad": ".", "slot": 600, "trim_start": 0, "trim_end": null, "release": 255, "play_mode": "oneshot",
            "root_note": null, "amplitude": 100, "pitch": 0, "pan": 0, "attack": 0, "time_mode": "off", "choke": true} ],
 "patterns": [ {"group": "C", "number": 1, "bars": 4,
                "events": [ {"pad": ".", "step": 0, "velocity": 120}, {"pad": "0", "step": 8, "velocity": 100, "note": 63} ],
                "lanes": [ {"parameter": "lowpass", "points": [ {"step": 0, "value": 1.0}, {"step": 15.5, "value": 0.4} ]} ]} ],
 "scene": {"patterns": {"C": 1}, "time_signature": [4, 4]},   // optional: changes scene 1 for the groups named, nothing else;
                                   // without it the scenes stay as they are (a slot with no scene gets scene 1 from the patterns)
 "fader_bases": [ {"group": "C", "parameter": "fx", "value": 0.3} ],
 "fx": {"type": "reverb", "x": 0.4, "y": 0.5, "output_compressor_drive": 0.2, "clear_sidechain": true}   // the slot's routing survives a write unless cleared or replaced
}
step = 16th notes from the pattern start (24 ticks); tick is the alternative (96 per beat, 384 per bar). trim_start is the
first frame and trim_end the trimmed LENGTH in frames, both at the sample's native rate (the device stores a length and
resets a pad whose start + length exceeds the sample to the whole sample); trim_end=null means the whole sample from
trim_start (looked up on the device). Shared-Slot Chopping: chop_sample(wav_path, group="C", shared_slot=True) uploads a
loop once and sets trim_start/trim_end across all 12 pads of the group with choke=True and time_mode="reverse" on pad "enter".
Melody on any sound (what KEYS mode does by hand): give an event "semitones" (offset from the sample's native pitch),
"concert" (a note name such as "E3" the sound should actually sound at, resolved through the library's measured pitch of
that sample; search_sounds shows each sound's pitch), or the raw "note" byte (the pad's root = native). Chords are the
same idea on a chord sample: "liquid chord em7" at semitones -5 is Bm7. Use play_mode "key" with a release below 255 when
note lengths should matter.
Arrangements: "scenes": [ {"patterns": {"A": 1, "B": 1}}, {"patterns": {"A": 2}} ] writes scenes 1..N and removes any beyond N
(groups left out keep their current reference, missing patterns become empty members), "song": [1, 2, 1] is the order the device's own song
mode plays (hold MAIN + ENTER for the song list editor, SHIFT+PLAY plays from the start), "current_scene" is the cursor byte. The Mac's
START plays scene 1 on this unit (the cursor byte selected the scene earlier the same day, so the device's own screen
state decides); render_song and play_pattern(scene=n) therefore copy the wanted scene into scene 1 for the play and
put the slot's archive back afterwards, however the play ends. Unmentioned pads, patterns and members survive."""

HUMAN_STEPS = {
    "system_settings": "System settings: press SHIFT+ERASE. Navigate with - and + and ENTER, or type a setting's code on the pads (e.g. 1 0 1); the display shows the new value briefly. SHIFT+ENTER goes back a page; MAIN returns to the normal screen.",
    "midi_clock_in": "MIDI clock receive (needed for play_pattern and render_song; set it once and leave it): SHIFT+ERASE, type 1 0 1 on the pads; the display flashes IN; press MAIN. (Observed 2026-10-16: no ENTER needed.) Then tell the bridge with set_config(midi_clock=\"in\"). On internal clock the device ignores the Mac's START entirely.",
    "midi_clock_out": "MIDI clock send: SHIFT+ERASE, type 1 0 2, MAIN. The device then clocks the Mac; play_pattern cannot start the sequencer in this mode.",
    "midi_clock_off": "MIDI clock off (TE default): SHIFT+ERASE, type 1 0 0, MAIN.",
    "midi_channel": "MIDI channel: SHIFT+ERASE, type 1 1 0 for receive-all/send-1 (default), 1 1 1 .. 1 2 6 for channels 1-16 in and out, 1 2 7 to send only pads with a channel assigned in sound edit; MAIN.",
    "usb_audio_input": "USB audio input mode (what the sampler records from USB): SHIFT+ERASE, 5 1 0 sampler only (default) or 5 1 1 sampler + live monitoring; MAIN. USB audio OUT to the Mac needs no setting.",
    "record_sample_rate": "Recording sample rate: SHIFT+ERASE, 5 0 0 = 26,250 Hz, 5 0 1 = 32,000 Hz, 5 0 2 = 46,875 Hz (default); MAIN. Imported sounds keep their own rate.",
    "select_project": "Select a project: hold MAIN and press pad 1-9 (the bridge can also do this: select_project).",
    "select_group": "Select a group: press GROUP A, B, C or D. Hold a group button to pick its pattern.",
    "sound_edit": "Sound edit for the selected pad: SHIFT+SOUND. Hold SHIFT+SOUND two seconds to save edits.",
    "sample_mode": "Sampling on the device: press SAMPLE (LEDs blink), hold a pad to record, +/- to choose mic/line/resample/USB input, MAIN to exit. Hold SOUND, type a slot number, ENTER, then SAMPLE to sample into a chosen slot.",
    "play_stop": "Transport: PLAY starts, STOP stops (also MIDI STOP from the Mac chokes voices). RECORD arms recording of pads into the pattern.",
    "song_mode": "Song mode (plays the song order the bridge wrote): hold MAIN and press ENTER to open the song list editor; - and + move between song positions; SHIFT+PLAY plays the song from the start, PLAY from the current position; STOP stops; MAIN returns to the normal screen. The device's own transport runs it, so MIDI clock must be internal (SHIFT+ERASE, 1 0 0, MAIN) unless the Mac is sending clock.",
    "commit": "Commit (SHIFT+MAIN) duplicates the current scene into the next one so you can vary it; the bridge writes scenes directly, so commit is only needed when composing by hand.",
    "keys_mode": "Keys mode: select a pad, press KEYS; the 12 pads play that sound chromatically. Hold KEYS and press - or + for the octave; hold KEYS and press a pad to transpose the scale. Record notes with RECORD + pad (step) or RECORD then PLAY (live). The bridge writes the same thing as events with semitones or concert pitches.",
    "power_cycle": "If the display shows an error or the bridge reports a debug SysEx frame: stop everything, hold the power switch off, wait, power on, then run get_status and describe_project before any write.",
    "never": "Never: SHIFT+ERASE while powering on (formats the drive and erases all sounds). The bridge never writes settings and never formats.",
}

LIBRARY = """Finding sounds: three views of the same library, each right for a different question.

1. Measured features (search_sounds with words, labels and filters; describe_library_sound for one sound). The library
   measured every sound from its audio: length, attack and decay, sustain, brightness (spectral centroid), low/high
   energy shares, flatness (tonal vs noisy), pitch with its confidence. Labels come from TE's names when they say
   something ("closed hat mid", label_source "name") and from the measurements otherwise ("guessed"). This is the
   ground truth for anything a number answers: a kick under 0.3 s, a sub in E, a hat brighter than 5 kHz, a stereo pad
   over two seconds, what is loaded on the device (on_device), pitch_class for concert events. Pitches are measured,
   not read from the device's root note, and can be a semitone off on low subs: say which slot you chose and why.
2. Meaning (search_sounds with semantic=True). Every library sound has a Gemini Embedding 2 vector (gemini-embedding-2,
   text and audio in one space) built by Tyler's scripts/embed_sounds.py; the index holds the library and nothing
   else, so no past song steers a choice. A query in words
   ("a dusty boom bap snare with vinyl crackle", "warm Rhodes stab", "a shaker that sits behind a trip hop groove") is
   embedded by one request inside this process (a fraction of a cent, cached) and ranked by cosine similarity, with the
   same filters applied, so "semantic=True, labels=['snare'], max_seconds=0.4" is the usual shape: the filters keep the
   numbers honest and the meaning picks the character. `similarity` is relative: compare rows against each other, not
   against a threshold. Meaning cannot see the length, pitch or level of a sound; the features can.
3. Example (find_similar_sounds). Give a slot number, a library id, a take id, a WAV path or words, with
   start_s/seconds for a moment inside a long file: the nearest library sounds come back, the example itself left out.
   A library sound as the example costs nothing; a take, a file or a window is embedded now (about $0.00016 per
   audio second).

Growing the library (extract_sounds). Generated or recorded material belongs in a song as library sounds, never as a
loop played back: a Lyria piece, a sampled break or a recording goes through extract_sounds (hits: transient one-shots;
notes: held pitched notes; phrases) and each cut becomes a library record with measured features, ready for
search_sounds, load_sound and the sequencer's grid. The sequencer places every hit itself (16th steps, 4-tick clock
positions, measured within 2 ms); a chopped loop carries its own timing and tempo error into the track, which is what
"the rhythms do not line up" means. After extracting, ask Tyler to run scripts/embed_sounds.py (incremental, cents).

The vector index lives beside the library (library/embeddings.npz). Every semantic result carries `index`: when it is
missing or stale (sounds added or changed since the script ran; `missing`, `changed`, `action`), say so and ask
Tyler to run `uv run python scripts/embed_sounds.py` (incremental, under a dollar for the whole corpus; a Claude
session cannot run paid calls). Until then the tools fall back to word matches (`mode` says "words") or answer from
the vectors that exist. Without GEMINI_API_KEY no request is made and `note` says why.

Judging a render: critique_take gives the measured 4-band balance (and a Gemini 3.1 Pro listening critique when the key
is set), measure_take the timing against the grid, vibe_distance the character: distance (1 - cosine) of a take, per
song position when it is a song, to references you choose, in words ("1990s Bristol trip hop, dusty and slow") or as
audio (a Lyria piece, a reference WAV, an earlier take). Read distances relatively: which reference is nearest, which
position drifts, how v2 moved against v1 with the same references. Spectral numbers answer mix questions (dull top,
thin sub); distances answer whether it sounds like the brief. Neither replaces listening: listen_to_take / the WAV path.

Window picking for Lyria pieces (ko_bridge.loops): pick_loops ranks bar-aligned windows acoustically (level, attacks,
a clean close); pick_loops(..., prompt=<the piece's brief>) or pick_loops_on_brief re-ranks the best eight by how much
each window sounds like the brief (one text embedding, eight audio embeddings, about a cent a piece), `score` becoming
the blend and `acoustic_score` / `similarity` / `brief_weight` kept beside it. Song scripts opt in by passing the prompt."""

GUIDES = {"quickstart": QUICKSTART, "device": DEVICE, "project": PROJECT_FORMAT, "library": LIBRARY,
          "human": "Topics for human_steps: " + ", ".join(sorted(HUMAN_STEPS))}


def guide(topic: str, section: str | None = None) -> str:
    if topic == "manual":
        return manual(section)
    return GUIDES.get(topic, "unknown guide; known: " + ", ".join(sorted([*GUIDES, "manual"])))


def human_steps(topic: str) -> str:
    return HUMAN_STEPS.get(topic, "unknown topic; known: " + ", ".join(sorted(HUMAN_STEPS)))


# ------------------------------------------------------------------ Teenage Engineering's guide, if fetched locally

def manual_path() -> str:
    """Where the guide's text is: docs/reference of the checkout, or the folder reference of KO_BRIDGE_HOME, which an installed
    copy without a checkout can use. The first of them when it is in neither."""
    places = [os.path.join(REFERENCE_DIR, MANUAL_FILE), os.path.join(C.HOME, "reference", MANUAL_FILE)]
    return next((p for p in places if os.path.exists(p)), places[0])


def _read_manual() -> str | None:
    path = manual_path()
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _manual_pages(text: str) -> list[tuple[int, str, list[tuple[str, str]]]]:
    """The pages as (number, slug, sections), a section being (anchor, text); what stands before the first anchor is "top"."""
    parts = re.split(r"^===== PAGE (\d+) (\S+) =====$", text, flags=re.M)
    pages = []
    for n, slug, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        cuts = re.split(r"^--- (\S.*?) ---$", body, flags=re.M)
        pages.append((int(n), slug, [(anchor, t.strip()) for anchor, t in zip(["top", *cuts[1::2]], cuts[::2])]))
    return pages


def _label(n: int, slug: str, anchor: str) -> str:
    return f"[page {n} {slug} · {anchor}]"


def _manual_contents(text: str, pages: list) -> str:
    head = [line for line in text.split("\n===== PAGE ", 1)[0].splitlines() if line.startswith(("# version:", "# fetched:"))]
    out = ["Teenage Engineering's EP-133 K.O. II guide, a local copy. search_manual finds a word or phrase.", *head, "",
           f'{len(pages)} pages; read one with get_guide("manual", section=<number or name>), or a section of one with its anchor or the '
           'number before it (section="8.2.3"). A whole number is a page of this list, not a chapter of the guide:', ""]
    for n, slug, sections in pages:
        out += [f"{n}. {slug}", *(f"   {anchor}" for anchor, _ in sections if anchor != "top")]
    return "\n".join(out)


def manual(section: str | None = None) -> str:
    """The guide by page (number or slug) or by section (anchor, or the number it starts with); without a section, or with one it
    does not have, its contents."""
    text = _read_manual()
    if text is None:
        return MANUAL_MISSING
    pages = _manual_pages(text)
    wanted = (section or "").strip().lower()
    if not wanted:
        return _manual_contents(text, pages)
    for n, slug, sections in pages:
        if wanted in (str(n), slug.lower()):
            return "\n\n".join(f"{_label(n, slug, anchor)}\n{body}" for anchor, body in sections if body)
    every = [(n, slug, anchor, body) for n, slug, sections in pages for anchor, body in sections if anchor != "top"]
    number = wanted.rstrip(".")
    found = ([s for s in every if s[2].lower() == wanted]
             or [s for s in every if (m := re.match(r"[\d.]*\d", s[2])) and m[0] == number])
    if found:
        return "\n\n".join(f"{_label(n, slug, anchor)}\n{body}" for n, slug, anchor, body in found)
    return f"the manual has no section {_shortened(section)!r}; these are its pages and sections.\n\n" + _manual_contents(text, pages)


# What a question is made of rather than about; a page need not have these words.
_QUESTION_WORDS = set("a an the i my me we you your it its this that these is are was be do does did can could should will would how what when where which why who "
                      "to in into on of for from with at by as and or if there".split())
_PASSAGES, _BEFORE, _PASSAGE_CHARS, _RESULT_CHARS = 6, 150, 600, 5900
# What may stand between two words of a phrase: the guide writes its keys in parentheses, table cells are parted by "|"
_BETWEEN = r"[\s()\[\]|-]"


def _shortened(text: str, longest: int = 80) -> str:
    return text if len(text) <= longest else text[:longest] + "..."


def _plain(text: str) -> str:
    """Text as somebody would type it: ligatures as letters, dashes and quotes as plain ones, words broken at the end of a line
    whole again, line breaks as spaces."""
    text = re.sub("[\u2010-\u2015]", "-", re.sub("[\u2018\u2019]", "'", unicodedata.normalize("NFKC", text)))
    return " ".join(re.sub(r"(\w)-\n\s*(\w)", r"\1\2", text).split())


def _in_text(*words: str) -> str:
    """A pattern for words in a row, with a space, a hyphen, a parenthesis or a line end between them ("count-in" is also "count
    in", "hold shift" also "hold (SHIFT)"). It starts at the start of a word, and a short last word is whole: "cut" is in
    "cutoff", but "eq" is not in "sequencer"."""
    return r"(?<!\w)" + f"{_BETWEEN}*".join(map(re.escape, words)) + (r"(?!\w)" if len(words[-1]) < 3 else "")


def manual_search(query: str) -> str:
    """Passages of the guide with their page and section: where the phrase stands, across line breaks, or, when it stands nowhere,
    the pages that have all the words it is about, those that say them most often first. Always under 6,000 characters."""
    text = _read_manual()
    if text is None:
        return MANUAL_MISSING
    q = _plain(query).lower()
    words = re.findall(r"[\w'#]+", q)
    if not words:
        raise ValueError("give a word or a phrase to look for")
    phrase = re.compile(_in_text(*(w for w in re.split(f"{_BETWEEN}+", q) if w)), re.I)
    pages = [(n, slug, [(anchor, _plain(body)) for anchor, body in sections]) for n, slug, sections in _manual_pages(text)]

    def passage(body: str, at: int) -> tuple[str, int]:
        start, end = max(0, at - _BEFORE), max(0, at - _BEFORE) + _PASSAGE_CHARS
        return ("..." if start else "") + body[start:end] + ("..." if end < len(body) else ""), end

    hits, lead = [], ""
    for n, slug, sections in pages:
        for anchor, body in sections:
            shown = 0
            for m in phrase.finditer(body):
                if m.start() >= shown:                                # a second place inside the passage before it is already shown
                    found, shown = passage(body, m.start())
                    hits.append((_label(n, slug, anchor), found))
    if not hits:
        words = list(dict.fromkeys([w for w in words if w not in _QUESTION_WORDS] or words))
        patterns = [re.compile(_in_text(w), re.I) for w in words]
        ranked = []
        for n, slug, sections in pages:
            places = [[[m.start() for m in p.finditer(body)] for p in patterns] for _, body in sections]
            if all(any(section[i] for section in places) for i in range(len(patterns))):
                # the passage comes from the section that has most of the words, then says them most often
                best = max(range(len(sections)), key=lambda i: (sum(map(bool, places[i])), sum(map(len, places[i])), -i))
                anchor, body = sections[best]
                first = min(at for found in places[best] for at in found)
                ranked.append((-sum(len(found) for section in places for found in section), n, _label(n, slug, anchor), passage(body, first)[0]))
        hits = [(label, found) for _, _, label, found in sorted(ranked)]
        named = _shortened(" and ".join(map(repr, words)), 300)
        lead = f"no section has {_shortened(query)!r} as a phrase; these pages have {named}, the ones that say it most often first:\n\n"
    if not hits:
        return f"no match for {_shortened(query)!r} in the manual"
    out = lead + "\n\n".join(f"{label} {found}" for label, found in hits[:_PASSAGES])
    shown_labels = {label for label, _ in hits[:_PASSAGES]}
    also = list(dict.fromkeys(label for label, _ in hits[_PASSAGES:] if label not in shown_labels))
    if also:
        out += "\n\nalso in: "
        fits = [label for i, label in enumerate(also) if len(out) + sum(len(x) + 2 for x in also[:i + 1]) < _RESULT_CHARS - 20]
        out += ", ".join(fits) + (f" and {len(also) - len(fits)} more" if len(fits) < len(also) else "")
    return out[:_RESULT_CHARS]
