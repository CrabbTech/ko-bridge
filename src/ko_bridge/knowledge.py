"""What a model needs to know to wield the EP-133 through ko-bridge: guides and exact human key presses."""
from __future__ import annotations

import os
import re
import unicodedata

from . import config as C
from . import gemini_producer as GP
from . import listening, sampling

REFERENCE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "reference")
MANUAL_FILE = "ep-133-guide.txt"
MANUAL_MISSING = ("manual not found: Teenage Engineering's EP-133 K.O. II guide is not distributed with ko-bridge. In a checkout run: "
                  "uv run scripts/fetch-manual.py (about 20 requests to teenage.engineering; docs/reference/README.md says more). An installed "
                  f"copy reads the same file from the folder reference in KO_BRIDGE_HOME: add --out <KO_BRIDGE_HOME>/reference/{MANUAL_FILE}. "
                  'get_guide("device") holds what was verified on the real device.')

QUICKSTART = f"""ko-bridge quickstart: from an idea to a beat on the EP-133.

Making a beat? This page is the mechanics; get_guide("beats") is how to make it move.

The K.O. II is a sampler: its sounds are whatever is sampled into it. Sounds live in slots 1-999 (128 MB) that all nine
projects share; a project puts slots on its pads (groups A-D, 12 pads each) and plays the pads from patterns.

1. get_status: the device must show connected, with an audio_device. Read midi_clock: play_pattern and render_song need "in"
   (setting 101), which only the human can set, once: human_steps("midi_clock_in").
2. Find the sounds. search_sounds looks through the library on this computer, by words, labels, length and pitch, or with
   semantic=True by meaning; get_guide("library") says which to use when. list_sounds shows what the device's slots hold:
   kicks 1-99, snares 100-199, hats 200-299, perc 300-399, bass 400-499, melodic 500-599 from the factory, the human's own
   from 600 up. Do not assume that a slot from 600 up is free: the result lists the first free ones.
3. Nothing fits? generate_sounds(brief="...", kind="notes") makes any sound you can describe, about $0.10 a request, and
   files the cuts in the library: get_guide("sampling"). extract_sounds cuts a recording the human has into single sounds.
4. load_sound(id) puts a library sound into a free slot of the device and reads it back, and with assign= onto a pad as well.
   It also takes a take or a WAV, whole or a stretch of it (start_s, seconds). upload_sound takes any WAV.
5. describe_project(n): what project n holds. Use one the human calls expendable (get_status: scratch_project); else ask.
6. assign_pads(n, pads) puts slots on pads (with keep_unset=True it changes single fields), write_pattern(n, pattern) writes one group's pattern, and write_project(n, spec)
   writes everything in one go: pads, patterns, fader lanes, scenes, song, BPM, effects. get_guide("project") has the format.
   Drums are quickest as a `grid`, one string per pad and bar, and a variation as `copy_of` another pattern.
   Each is a write of about 13 s, so for more than one change use write_project.
7. Play it. play_notes plays pads live and records them (3.5 ms from note to sound). play_pattern(bpm=..., bars=4, scene=1)
   plays scene 1 under the Mac's clock, records it and grades the timing (hits land within about 4 ms of the grid); without
   scene= it plays the scene under the scene cursor.
   render_song(n) records the whole song, scene by scene, into one WAV with nobody at the device. record_audio records
   what the human plays. Apart from the clock setting nobody has to arm or time anything at the device.
8. Judge it. measure_take has the numbers, critique_take the spectral balance and, with a key, a model's opinion; listen asks a
   model what it hears (get_guide("listening") says how far to believe it). analyze_music reads tempo, tuning, key and notes by measurement, and
   play_pattern(stems=True) plays each group alone. The human's ears outrank them all: give them the WAV path of the take, or play it to them, and ask.

Rules of thumb, measured on the device:
- Timing is yours to write, to the tick. A tick is 1/96 of a beat: 6.9 ms at 90 BPM, 3.7 at 170. Hits play where they are written
  (measured 2026-12-25 at 90 and 170 BPM: a hat written 0 to 15 ticks after a kick came out that far after it, within 2.5 ms). A
  pattern takes `swing`, and `shift` for a pad that sits a few ticks late or early.
- Leave the last three ticks of a pattern empty. A hit there plays while the pattern loops and is lost on the last pass of a play or a
  render (measured 2026-12-25: tick 383 of a bar), because the Mac's last clock pulse comes four ticks before the end. midi_note_ons is
  then one lower than expected_events.
- A fader lane takes time to get there: a change is not complete after 60 ms and is complete after 200. Place it about half
  a step ahead of the hit it should shape, a whole step above 120 BPM. A filter wobble faster than eighth notes flattens out.
- For a breakbeat or a loop use chop_sample: one sample slot, up to 12 pads that each play a part of it. Chop it and play the
  parts from a pattern; a loop that just runs keeps its own tempo and drifts from the grid.
- Too many long, stereo or overlapping voices make the device drop notes without a word: compare midi_note_ons with
  expected_events in the result.

What costs money (all of it needs GEMINI_API_KEY; get_status says whether it is set):
- generate_sounds: about ${GP.LYRIA_PRICE_USD:.2f} a request.
- listen: a fraction of a cent to about a cent, by the length of the audio and the model.
- critique_take sends the recording to Google with every call; a few cents, by its length. With use_gemini=False it only
  measures and sends nothing.
  The daily limit covers these three together; get_status shows today's spend and the limit.
- search_sounds(semantic=True), find_similar_sounds and vibe_distance send what has no stored vector to Google: a fraction of
  a cent for words or a short sound, about a cent for a minute of audio. Not counted in the limit.

What the bridge protects, and what it does not:
- Every project write saves the slot as a checkpoint first and is read back; when that differs, the previous archive is put
  back and the write reports an error. restore_checkpoint(n) makes the slot exactly what it was before the last write that
  was asked for, however often it is called; older states go by name (list_checkpoints), and one of an empty slot empties it.
  When n is the active project the device switches to another project for a moment and back.
- Checkpoints hold projects, not sounds. An occupied sound slot is replaced or deleted only with the acknowledgement text the
  tool asks for, and what it held is copied into the library first, so that load_sound can put it back. That is all that
  protects the factory sounds in 1-599 from being replaced; delete_sound wants allow_factory=True for them as well.
- System settings are never touched: there is no way to reach them over USB.
- One thing at a time: long work runs as a job, and while it does the device takes no other call. panic() stops whatever
  plays or runs and silences the device."""

DEVICE = """EP-133 K.O. II: what was measured on one unit (128 MB, OS 2.5.x), in October 2026 unless a date says otherwise. docs/spike-results.md in the
repository has the details. search_manual searches Teenage Engineering's own guide for everything else.

OS 2.6: Teenage Engineering released it on 2026-12-04. Its notes change how pads answer MIDI: a pad without a channel of its
own always sends the note the note map gives it, a pad with a channel answers only on that channel, and a pad's note can go
down to 0. None of this has been checked with this bridge yet, and everything below is from OS 2.5.x.

Transport: USB MIDI (ports "EP-133") carries notes, clock and the SysEx file protocol; USB audio (OS 2.5 and later) is the
stereo main mix, 48 kHz on the Mac's side and 46,875 Hz inside the device. It does not appear as a disk.
Pads: notes 36-83 play the 48 pads of the ACTIVE project: group A 36-47, B 48-59, C 60-71, D 72-83; inside a group the
keypad order is . 0 enter 1 2 3 4 5 6 7 8 9. By default the device receives on all channels and sends on channel 1.
Velocity 127 against 40 was 9.4 dB louder (2026-12-24).
A pad with a MIDI channel of its own (midi_channel in assign_pads) plays any note sent on that channel, chromatically from its
root: with the root left at the pad's own note 36, notes 29 to 60 sounded -7 to +24 semitones, within 2 cents (channel 2, play mode key,
2026-12-24). A note far above the root is shorter, because the sample plays faster. What happens when the pad's channel is also
the device's own has not been tried.
Live controls (`controls` in play_notes, by time_s, and play_pattern, by step; measured 2026-12-24):
- bend, vibrato and sustain act only on a pad with a MIDI channel of its own, on that channel. On a pad's ordinary note they did
  nothing. bend 1 is two semitones up, -1 two down; vibrato 1 swings 115 cents from peak to peak; sustain holds a note until it
  is set to 0. Whether bend and sustain act in the device's own keys mode has not been tried.
- fx_x and fx_y are the active effect's two knobs and move at once; a group hears them as far as its fx fader sends it into the
  effect. The filter is open at X 0.5: below it is a low-pass, above it a high-pass; as a low-pass it was brighter with a higher Y.
  With the other effects nothing was measured; write_project's fx has the names of their knobs. The knobs were tried on channel 1
  only, which is where they go unless you say otherwise.
- The device stores every knob move in the project, in steps of 1/127. So the tools save the project first, send both knobs back
  afterwards (keep_effect=True leaves them), and the result's `effect` has the checkpoint that restores them exactly.
- A control in play_pattern goes out right after the clock of its step (6 clocks a step): place it a little before the hit it
  should shape. At the end bend, vibrato and sustain are back at rest. panic leaves the effect alone.
Latency (2026-10-16): note to audio 3.5 ms, with 0.3 ms of jitter. Pattern hits under the Mac's clock: within about 4 ms of
the grid, jitter 0.4 ms.
Pitch: an event's note is relative to the pad's root note; note = root is the sample's own pitch. assign_pads and
write_project set the root to the pad's own note unless told otherwise. A 26,250 Hz sample plays at the right pitch.
Fine pitch: a pad's `cents` tunes it on top of `pitch` (50 gave +50.4 cents, 2026-12-24).
Fader lanes: level pitch time lowpass highpass fx attack release pan tune velocity modulation. A value holds until the next
one, and the change is a slide: not complete after 60 ms, complete after 200 (2026-10-16). The group's fx fader is its send
into the one master effect: at 0 the group has none of it. The output compressor's drive adds level: 0.45 clipped, 0.22 did
not, on the same mix.
Time: 96 ticks a beat. The device sets a time signature per scene, but the bridge calculates in 4/4 throughout: bar lengths
(384 ticks), the grading and the number of clocks sent. Results point out a scene that is not in 4/4.
A project archive holds 48 pad records, up to 99 patterns a group (at most 255 events and lane points each), up to 99 scenes,
the song, and settings (BPM, faders, effect, compressor, sidechain). A written archive replaces the slot's files; only the
active project always has a file for each of its 48 pads, also for those the archive lacks (measured 2026-12-24). The device may
list the files in another order than they were sent (`same_files` in a result), which is no difference. The bridge
compiles your spec over the current archive, so what you do not name stays as it is. restore_checkpoint puts a slot back exactly:
if it is the active project, the device is switched to another one for the write and back.
Speed: sound upload about 24 KB/s (a 2 s mono sound 8 s, twelve of them 3 minutes with verification), project write about
11 KB/s and 2 s, reads 25-29 KB/s, a full backup of 52 MB of sounds 29 minutes.
Settling: when a pad was hit 3 s after a project switch, the USB audio once stuck on a constant buzz. The bridge's own playing
tools therefore wait until 6 s after the last file traffic, and a take carries a warning when it caught such a buzz.
What play_pattern does: it sends MIDI START, then clock at `bpm` for `bars` bars, then STOP. The result has the take (the USB audio),
how many notes the device sent and the grade; without `scene`, `graded_scene` says which scene was graded. With `scene` the cursor
is moved back also when the play fails or is cancelled; the two writes change nothing else, and there are none when the cursor is
there already.
Which scene plays on the Mac's START: the one under the scene cursor (measured 2026-12-24, four plays out of four; an
observation of 2026-10-16 that it played scene 1 is not what the device does now).
On internal clock (setting 100) the device ignores the Mac's START and clock.
Out of the Mac's reach: every system setting (MIDI clock, channel, USB audio input, recording rate...): human_steps has the
key presses. Program Change does not choose sounds (removed in OS 2.0.2): sounds and patterns are chosen by writing the project.
Error recovery: if a result speaks of a debug frame, the device no longer answers file requests. Stop, and ask the human for
human_steps("power_cycle")."""

PROJECT_FORMAT = """write_project spec (JSON; every part is optional, and what is left out stays as it is in the slot):
{
 "bpm": 120,
 "tuning_cents": 0,
 "pads": [ {"group": "C", "pad": ".", "slot": 600, "trim_start": 0, "trim_end": null, "release": 255, "play_mode": "oneshot",
            "root_note": null, "amplitude": 100, "pitch": 0, "cents": 0, "pan": 0, "attack": 0, "time_mode": "off", "choke": true} ],
 "patterns": [ {"group": "C", "number": 1, "bars": 4,
                "events": [ {"pad": ".", "step": 0, "velocity": 120}, {"pad": "0", "step": 8, "velocity": 100, "semitones": 3} ],
                "lanes": [ {"parameter": "lowpass", "points": [ {"step": 0, "value": 1.0}, {"step": 15.5, "value": 0.4} ]} ]},
               {"group": "A", "number": 1, "bars": 4, "swing": 58, "shift": {"2": 2}, "humanize": 6,
                "grid": {"1": "X.....x...X.....", "2": "....X.......X...", "5": ["x.o.x.o.x.o.x.o.", "x.o.x.o.x.o.xrx."]},
                "events": [ {"pad": "2", "step": 56, "roll": 4, "span": 4, "velocity": 50, "velocity_to": 110} ]},
               {"group": "A", "number": 2, "copy_of": 1, "grid": {"1": {"4": "X..x..x...X..x.."}}} ],
 "scene": {"patterns": {"C": 1}, "time_signature": [4, 4]},   // changes scene 1 for the groups named, nothing else; without
                                   // it the scenes stay as they are (a slot with no scene gets scene 1 from the patterns)
 "fader_bases": [ {"group": "C", "parameter": "fx", "value": 0.3} ],      // where the group's fader stands; also assigns it
 "fx": {"type": "reverb", "x": 0.4, "y": 0.5, "output_compressor_drive": 0.2, "output_compressor_speed": 0.5,
        "sidechain_sources": [ {"group": "A", "pad": "1"} ], "sidechain_destinations": ["B"], "sidechain_length": 0.3, "sidechain_shape": 0.5}
}
How it is written: the spec is compiled over the slot's current archive, so pads, patterns and members it does not name survive. The
slot is checkpointed, written, read back and compared byte for byte, then reloaded so that the device plays it (about 13 s for a
60 KB project). `changes` in the result lists what the write did to the slot; describe_project shows what it holds then. The active
project always has all 48 pad files: `left_in_place` names those the write did not hold.
Reading back: describe_project shows all of this, `patterns` and `pads` in its call give the full records.
Position: step counts 16ths from the pattern's start (24 ticks each, fractions allowed); tick is the alternative (96 a beat, 384 a bar).
Events and lane points lie before the pattern's end.
A pattern holds at most 255 events and lane points together. An event's duration (ticks, at most 16 bars; two bars were
measured on 2026-12-25) is heard only when the pad's play_mode is "key" or "legato"; give the pad a release below 255 then.
Drum grid: `grid` maps a pad to its hits, one string for a bar. The bar is divided into as many equal steps as the string has characters:
16 are sixteenths, 8 eighths, 12 and 24 triplets, 32 thirty-seconds. X is an accent (velocity 120), x a hit (100), o soft (70), g a ghost
(40), 1 to 9 a velocity of 14 times the digit, r two hits inside the step, t three, and . a rest; spaces and | are ignored. One string is
used for every bar, a list gives bar after bar and repeats, and {"4": "..."} writes only bar 4; an empty string clears the pad's bar. Grid and events go together in one pattern.
Feel: `swing` is the percent of each eighth at which its second sixteenth lands: 50 is straight, 58 four ticks late, 66.7 a triplet. It
moves grid hits and events given by `step`, never events given by `tick`. `shift` moves every hit the spec writes for a pad by so many
ticks, later or (negative) earlier; a hit stops at the pattern's first tick or four ticks before its end, and `held_at_edge` in the report counts those.
`humanize` varies the velocity of grid hits by up to that much, the same on every write. A roll is an event with `roll`:
that many hits spread evenly over `span` steps, from `velocity` to `velocity_to`.
Variations: `copy_of` starts from another pattern, by its number in the same group or by an id such as "A01"; the pattern's own number
edits it in place. Its hits and lanes are kept, except that `grid` replaces a pad's hits in the bars it writes and `lanes` replaces a
parameter's lane. `events` are added. `bars` defaults to its length, and a longer one repeats it. The copy does not know the feel of what it copies: give it the same `swing` and `shift` for the bars it writes. `changes.groove` says what each such
pattern became.
Pads: the record is written whole, so a field you leave out gets its default, not the value the pad had. To change single fields
use assign_pads with keep_unset=True: `slot` may then be left out too, and all else in the pad's record stays. A pad without a sound yet
gets the defaults, and with another slot and no trim given the trim becomes the whole new sample. `changes.pad_fields` lists what changed,
before and after. pitch (-12 to 12 semitones) and cents (-99 to 99) add up; describe_project shows the nearest
semitone and the cents from there. trim_start is the
first frame and trim_end the LENGTH in frames, both at the sample's own rate; trim_end null means all that follows trim_start.
"choke": true puts the pad in the one mute group, where each hit cuts off the last. chop_sample fills in 12 pads this way.
Chopping: chop_sample puts the slices on the pads of `group` in the order 1-9, 0, ".", "enter". mode "hybrid": pads 1-8 are eighths of the
loop, moved to the nearest attack, 9, 0 and "." its strongest other attacks, "enter" its end played backwards; "equal": equal parts;
"transients": the strongest attacks. target_bpm with source_bpm, or screw_semitones, changes speed and pitch together. The audio goes into
one sample slot, and each pad plays its part of it by trim, with choke; shared_slot=False uploads every slice into a slot of its own.
Audio longer than the device takes (20 s in stereo, 40 s in mono) is refused.
Melody on any sound: give an event "semitones" (from the sample's own pitch), "concert" (the note it should sound at, such as
"E3", worked out from the pitch the library measured; search_sounds shows each sound's pitch) or "note" (the raw byte; the
pad's root is the sample's own pitch), one of them. For concert notes a pad in the same spec also gets the cents that bring its sample
onto the nearest semitone, unless you give it cents; `changes.concert_tuning` says what was done. `tuning_cents` moves what concert notes
aim at: give it the tuning analyze_music reads from a loop, and bass and lead sit in tune with the loop. The same works for a chord sample: an Em7 at semitones -5 is Bm7.
Effects: one master effect; x and y are its two knobs; how much of it a group gets is the group's "fx" fader. "type" left out
keeps the effect the slot has, "off" switches it off. The sidechain's routing stays as it is in the slot unless you give sources or
destinations, which replace it whole, or "clear_sidechain": true; its length and shape can be given alone.
Arrangements: "scenes": [ {"patterns": {"A": 1, "B": 1}}, {"patterns": {"A": 2}} ] writes scenes 1..N and removes any beyond N
(a group left out keeps its current pattern; a pattern that does not exist becomes an empty one). "song": [1, 2, 1] is the
order the device's own song mode plays and render_song records. With `scenes` and no `song`, the song stays as long as every scene it
names still exists (else it becomes [1]), and so does the cursor. "current_scene" moves the scene cursor.
Which scene plays: the one under the scene cursor. play_pattern(scene=n) and render_song move the cursor for the play and move
it back afterwards, however the play ends. write_pattern puts its pattern into scene 1, so play_pattern(scene=1) plays it
wherever the cursor is.
A spec does not remove a pattern: to silence one, write it without events or point the scenes at another. restore_checkpoint
goes back to a state without it.
Going back: restore_checkpoint without a name takes the slot to what it held before the last write that was asked for (write_project,
assign_pads, write_pattern, chop_sample). If the slot is the active project, the device, switched away for the write and back, then adds a
file for every pad the checkpoint has none for; otherwise the active project is left alone. The result says which checkpoint was
restored and, in `note`, what the slot holds and which project is active; `changed` is false when the slot was exactly that already.
BPM and fader_bases need a slot that has settings; for an empty slot they are taken from a backup or checkpoint of another
project that has them. If there is none the write says so; backup_device(sounds=False) saves all nine projects in seconds."""

BEATS = """Making a beat move on the K.O. II. get_guide("project") has the format of everything named here.

What separates a beat from a loop of hits: sounds that belong together, accents and ghosts, timing that leans, a bass that locks to the
kick, sections that differ, and a check after each step. The style notes below are starting points from common practice, not measurements.

Direction before sounds. Three beats made with this guide had good sounds, tuning and timing, and the owner said of them that it was
unclear what they were trying to achieve: "They need a strong direction from the beginning" (2026-12-26). So before the first search,
write four lines and tell the human what they are:
   style and mood   in words a listener would use, with the tempo and swing that style has. What the human asked for comes first; what
                    they left open you decide, and say so.
   the one idea     the two or four bars a listener would remember: a chord loop, a chop, a bass riff, a drum figure. One, not three.
                    A style is not an idea, and neither is "warm chords over a slow beat": say what happens in it that does not happen in
                    every other track of the style (the bass sinks a half step a bar under one held note; the record brakes to a stop). A
                    jam in the right key, tempo and style without one was "safe rather than distinctive", the owner agreed (2026-12-27).
   the key          if one was asked for, or a player or singer will join: then concert pitch (tuning_cents 0), tonal sounds written
                    with "concert" notes, and a loop only if analyze_music reads it within 10 cents of concert pitch or you bring it there.
   what it is for   to stand alone, or to carry a voice or a player (then see "A beat to play over" below).
Then hold everything to it:
   - Write the idea first, alone, and loop it until it is right: its scene by itself should already be the track. Drums and bass are
     there to carry it.
   - Every sound has a part to play in the direction, and six to eight are enough. A sound, a fill or a section that does not serve it
     is left out, however good it is alone.
   - Every other section is the full scene with parts taken away, or with one part added (copy_of). No section brings new material.
   - The idea is heard in the first bar of the track. An intro is the idea alone or filtered, not a build of other things.
   - It repeats unchanged at least four times before anything varies, and a variation belongs in the last bar of a phrase.
   - Before you hand over, read the four lines again and take out what crept in.

1. Tempo and feel first. Lo-fi hip hop 70-88 BPM, boom bap 82-96, house 120-128, UK garage 130-136, trap 130-150 and dubstep 140 (both felt in half time),
   drum and bass 165-175. A tick is 1/96 of a beat: 7.4 ms at 84 BPM, 5.2 at 120, 3.7 at 170, and hits play where they are written
   (measured 2026-12-25, within 2.5 ms). So the feel is yours to write, and it is the first thing a listener notices.

2. Choose a kit, not single sounds. search_sounds by labels (kick, snare, hat_closed, hat_open, perc, bass, chord) with on_device=True
   needs no upload. One kick. A snare, or two layered on two pads hit together, a body and a crack. A closed and an open hat, both with
   "choke": true so the closed one cuts the open one; the device has one mute group, so use it for the hats or for a chopped loop, not
   both. One or two percussion colours. A bass on a pad with play_mode "key" and a release below 255. One musical element: a chord, a
   chopped loop, a voice. Few sounds that fit beat many that do not. Balance with amplitude: kick and snare near 100, hats 60 to 80.

3. Write the drums as a grid: one string per pad and bar, 16 characters for the sixteenths. X accent, x hit, o soft, g ghost, . rest,
   r two hits in the step, t three. One bar each, to start from and change (K kick, S snare or clap, H closed hat, O open hat):
   boom bap, swing 56-62   K "X......x..X..x.."  S "....X.......X..."  H "x.o.x.o.x.o.x.o."  ghost snare ".......g.g......"
   lo-fi, swing 58-64      K "X.........x....."  S "....x.......x..."  H "o.g.o.g.o.g.o.g."  (soft kick, a rim or a dull snare 2 or 3
                           ticks late, hats quiet, a crackle loop under it all, chords behind a "lowpass" lane)
   house, swing 54-57      K "X...X...X...X..."  S "....X.......X..."  H "xoxoxoxoxoxoxoxo"  O "..x...x...x...x."
   UK garage, swing 60-66  K "X.........x....."  S "....X.......X..."  H "..x...x..xx...x."
   trap, straight          K "X......x..x....."  S "........X......."  H "x.x.x.x.x.xrx.t."
   dubstep, straight       K "X.....x........."  S "........X......."  H "x.x.x.x.x.x.x.x."
   drum and bass, straight K "X.........X....."  S "....X.......X..."  H "x.x.x.x.x.x.x.x."  ghost snare ".......g.g.....g"
   Use two different bars for the kick, not one repeated: a list of strings gives bar after bar.

4. Lean the timing. `swing` moves the off sixteenths late: 50 is straight, 54-58 light, 62 heavy, 66.7 a triplet. It moves only hits on
   every second sixteenth, so a pattern swings through what it has there: a kick pickup, a ghost snare, sixteenth hats. `shift` moves one
   pad: a snare 1 to 3 ticks late sits back, hats 1 or 2 ticks early push, and the kick stays on the grid. A hit on the first
   tick cannot go earlier and stays there. A few ticks are enough: at 90 BPM three ticks are 21 ms.

5. Nothing at one velocity. Velocity is level here: 127 against 40 was 9 dB. Accent the hats on the beat and play the ones between
   softer, put ghost snares (g) around the backbeat, and give grid hits a `humanize` of 4 to 10.

6. Fills and rolls. Change the last bar of every four or eight: {"4": "..."} in a grid writes only that bar. A snare roll into the next
   section is one event with `roll`, `span` and a rising `velocity_to`. Hat rolls are r and t in the grid.

7. Over a loop, read it first. analyze_music(sound) gives its tempo and bars, its tuning in cents, its key, and for each bar the
   strongest notes and the bass note of each beat; with target_bpm it gives all of that as it will sound at your tempo. Then:
   - Start every bar of the bass on the root of the loop's chord (the bass note analyze_music gives for the bar's first beat, or the
     root of its chord guess). A loop with a bass line of its own then has two: if the low end blurs, a "highpass" lane on the loop's
     group leaves only yours.
   - Write melody from the bar's notes, and little of it. A phrase cut from the same recording fits by itself; a new melody on another
     instrument has to be right in every bar.
   - Tune to the loop: tuning_cents in the spec, or pitch the loop by whole semitones (as_it_will_sound lists the tempos that gives),
     or stretch it with time_mode "bpm".
   This is from two beats on one loop (2026-12-25). In the first the added bass began no bar on the root of the loop's chord, and a
   24-note lead had notes a semitone from the loop's: the owner called it a tangled mess with a bizarre melody. In the second the bass
   began every bar on the root and two phrases replaced the lead: "substantially better". In both, the added bass and the loop's own
   were on different notes in about half of the other beats, so that alone did not decide it.

8. Chopping and bass. chop_sample cuts a loop across twelve pads; a loop that is already in a slot can be chopped with no upload, as
   pads of that slot with trim_start and trim_end. Cut on the attacks, not into equal parts: chop_sample(mode="transients",
   upload=False) on the loop's WAV shows where they are, in frames that fit the slot when `samplerate` is the slot's own rate and the
   speed is left alone. A new order of the slices changes the chords' order too: check it against the bars analyze_music gave. Tempo
   by pitch is 12 * log2(target BPM / source BPM) semitones. Chops on pads in "key" mode with event durations cut each other off
   without the mute group. The bass is a pad in "key" mode with a release below 255, its notes events with "concert" and a duration;
   let the kick duck it with the sidechain (fx.sidechain_sources and sidechain_destinations).
   Chords need no chord sample: several events at one step on one pad in "key" mode, each with its own "concert" note, sound together
   (five notes of an electric piano were measured 2026-12-26, in tune within 4 cents). Give them a duration, keep the top note below C5,
   and count the voices: a five-note chord that rings into the next one holds ten. Never build chords from a sound labelled "clangy": it
   has a partial that is no harmonic of its note, every note of the chord brings its own, and they are in no key. "epiano 360" (slot 515)
   rings at 5.76 times the note, so its A flat minor chords also held D, C, E, F and A, 11 dB under the strongest note, and the owner heard
   "clanging and atonal" (2026-12-27) where analyze_music read the right key and a clean tuning. Play a sound near its own pitch too: two octaves down
   its hammer is a slow knock in the middle of the chord. A chord can also be one sample: render or record it, upload it in stereo, one pad
   a chord. It takes one voice, and it can carry tape wobble and a room of its own. In a minor key put the key's own note lowest and
   often: voicings that lean on the third and the seventh read as the relative major (a first try at A flat minor read B major).

9. Sections. A song is scenes, and a scene names one pattern for each group. Make each section's pattern a variation with `copy_of`
   (repeat its `swing` and `shift` in the copy):
   verse 2 is verse 1 with another fourth bar, the hook adds a part (a crash on the one, an open hat, a shaker, a lead), a breakdown drops
   kick and bass, an intro opens a "lowpass" lane on the sample's group. A fader lane needs up to 200 ms to arrive, so place a point half a
   step ahead of the hit it shapes. Change something every four bars. A common order: intro 4 bars, verse 8, hook 8, verse 8, hook 8,
   breakdown 4, hook 8, outro 4.

10. Movement the device has: fader lanes (level, pitch, lowpass, highpass, fx send, pan and more), one master effect with a send per
    group, the sidechain, the output compressor. Punch-in effects and loop mode take no MIDI: they are for the human's hands
    (human_steps). A stutter can be written as a roll.

11. Check after each step, the cheap way. play_pattern(scene=n) plays one scene; render_song(positions=[2, 5]) scenes 2 and 5
    only (scene numbers, not places in the song). `midi_note_ons` must equal `expected_events`: when it is lower the device ran out of voices (16 mono or 12 stereo, fewer with
    long or stretched sounds), so thin out what overlaps. A hit in a pattern's last three ticks is also missing on
    the last pass. play_pattern(scene=n, stems=True) plays each group alone and answers with their levels, their notes and the clashes
    between them: do it once the parts are in, before polishing. In the beat the owner preferred, drums were 2 dB above bass and loop,
    and the lead 8 dB below the drums. Compare the band balance between sections with measure_take. The timing grade reads soft attacks and hits that sound
    together as late or early: believe it for single drum hits only. listen gives a second opinion that is often wrong about single hits; asked blind for style, mood and main idea it catches a beat that reads as another style, and no more: it called the idea of a beat clear that the owner called aimless, and an electric piano "warm", with nothing metallic or out of tune, that the owner heard clang. The human's ears decide: give them the WAV path and ask.

A beat to play over. When the human will play or sing on it, the beat is the band and they are the lead:
   - No lead and no melody of its own: no hook line, no chop that sings in the player's range. A guitar's notes lie between 80 Hz and
     1.2 kHz and its bite at 2 to 4 kHz, a voice's between 100 Hz and 1 kHz: keep the chords soft, long and dark there (a "lowpass" lane
     on their group, amplitude below the drums), and put nothing bright and busy against it.
   - Room is not blandness: the beat still needs its one idea, in the harmony, the bass or the sound, where it is not in the player's way.
   - Slow harmony: one chord for a bar or two, a four- or eight-bar progression that comes home to the key's own chord, the bass
     on the roots. The player has to hear where the one is and which chord is coming.
   - Concert pitch and the key that was asked for, checked: analyze_music on a take of the chords alone must read that key and a tuning
     within 10 cents. Its names are in sharps: A flat minor reads G# minor.
   - Room in time too: fewer hats, a rest on a late beat or an emptier fourth bar that the player can answer.
   - Long, even sections and a long song: eight or sixteen bars a section, a breakdown without drums as a place to breathe, several
     minutes in all. The device's song mode starts the song again at its end when its system setting "song loop" is on
     (search_manual("song loop")).
   - Hand over a chart with the take: tempo, key, the chord of every bar, the scale that fits, and which project holds it.

How a beat goes flat: no direction (a bit of everything, nothing a listener would remember), every hit at one velocity, every bar the same, hats as loud as the kick, bass and kick on top of each other with no
ducking, sections that differ in nothing, too many sounds."""

HUMAN_STEPS = {
    "system_settings": "System settings: press SHIFT+ERASE. Navigate with - and + and ENTER, or type a setting's code on the pads (e.g. 1 0 1); the display shows the new value briefly. If it does not, confirm with ENTER. SHIFT+ENTER goes back a page; MAIN returns to the normal screen.",
    "midi_clock_in": "MIDI clock receive (needed for play_pattern and render_song; set it once and leave it): SHIFT+ERASE, type 1 0 1 on the pads; the display flashes IN; press MAIN. (Observed 2026-10-16: no ENTER needed.) Then tell the bridge with set_config(midi_clock=\"in\"). On internal clock the device ignores the Mac's START entirely.",
    "midi_clock_out": "MIDI clock send: SHIFT+ERASE, type 1 0 2, MAIN. The device then clocks the Mac; play_pattern cannot start the sequencer in this mode.",
    "midi_clock_off": "MIDI clock off (the factory default): SHIFT+ERASE, type 1 0 0, MAIN. The device then runs on its own clock.",
    "midi_channel": "MIDI channel: SHIFT+ERASE, type 1 1 0 for receive-all/send-1 (default), 1 1 1 .. 1 2 6 for channels 1-16 in and out, 1 2 7 to send only pads with a channel assigned in sound edit; MAIN.",
    "usb_audio_input": "USB audio input mode (what the sampler records from USB): SHIFT+ERASE, 5 1 0 sampler only (default) or 5 1 1 sampler + live monitoring; MAIN. USB audio OUT to the Mac needs no setting.",
    "record_sample_rate": "Recording sample rate: SHIFT+ERASE, 5 0 0 = 26,250 Hz, 5 0 1 = 32,000 Hz, 5 0 2 = 46,875 Hz (default); MAIN. Uploaded sounds keep their own rate.",
    "select_project": "Select a project: hold MAIN and press pad 1-9 (the bridge can also do this: select_project).",
    "select_group": "Select a group: press GROUP A, B, C or D. Hold a group button and press - or +, or type a number, to pick its pattern.",
    "sound_edit": "Sound edit for the selected pad: SHIFT+SOUND, then - and + for its pages. Hold SHIFT+SOUND two seconds to save edits, but not on the trim page: there it cuts the sample itself to the trim, for good.",
    "sample_mode": "Sampling on the device: press SAMPLE (LEDs blink), - or + to choose the source (mic/line, resample, USB), hold a pad to record, MAIN to exit. To sample into a chosen slot, hold SOUND, type its number, press ENTER, then SAMPLE. sync_library then brings the new sound into the library.",
    "play_stop": "Transport: PLAY starts, PLAY again stops. RECORD, then PLAY, records what is played on the pads into the pattern after a count-in. From the Mac, panic stops the device.",
    "song_mode": "Song mode (plays the song order the bridge wrote): hold MAIN and press ENTER to open the song list editor; - and + move between song positions; SHIFT+PLAY plays the song from the start, PLAY from the current position and stops it again; MAIN returns to the normal screen. The device's own transport runs it, so MIDI clock must be internal (SHIFT+ERASE, 1 0 0, MAIN) unless the Mac is sending clock.",
    "commit": "Commit (SHIFT+MAIN) duplicates the current scene into a new one so it can be varied; the bridge writes scenes directly, so commit is only needed when composing by hand.",
    "keys_mode": "Keys mode: select a pad, press KEYS; the 12 pads play that sound chromatically. Hold KEYS and press - or + for the octave; hold KEYS and press a pad to transpose the scale. Record notes with RECORD + pad (step) or RECORD then PLAY (live). The bridge writes the same thing as events with semitones or concert pitches.",
    "power_cycle": "If the display shows an error or the bridge reports a debug frame: stop everything, switch the device off, wait a few seconds, switch it on without holding any button, then run get_status and describe_project before any write.",
    "never": "Never hold SHIFT+ERASE while switching the device on: that formats the drive and erases every sound and project. The bridge never changes system settings and never formats.",
}

LIBRARY = """Finding sounds: three views of the same library, each right for a different question.

1. Measured features (search_sounds with words, labels and filters; describe_library_sound for one sound; free). The library
   measured every sound from its audio: length, attack and decay, brightness (spectral centroid), low and high energy
   shares, flatness (tonal or noisy), pitch with its confidence. Labels come from the sound's name when it says something
   ("closed hat mid", label_source "name"), from the request for generated sounds ("brief"), and from the measurements
   otherwise ("guessed"). This is the ground truth for what a number answers: filter by labels, length, pitch_class, bank and
   on_device, and read attack_ms, decay_ms and centroid_hz in the rows. A label is a category (such as kick, snare, hat_closed, hat_open,
   bass, reese, chord, pad, vocal, fx), a descriptor (such as short, long, punchy, bright, dark, tonal, noisy, stereo) or a bank
   (bank:kick to bank:melodic); list_labels shows every one with counts. Pitches are measured, not read from the device's
   root note, and can be a semitone off on low subs: say which slot you chose and why.
2. Meaning (search_sounds with semantic=True). A sound can be found this way once it has a vector (gemini-embedding-2, text
   and audio in one space); not every sound has one, and get_status says how many lack it. A query in words ("a dusty boom bap
   snare with vinyl crackle", "warm Rhodes stab", "a shaker that sits behind a trip hop groove") is sent to Google, a fraction
   of a cent and free when repeated, and the sounds are ranked by cosine similarity with the same filters applied, so
   semantic=True, labels=["snare"], max_seconds=0.4 is the usual shape: the filters keep the numbers honest and the meaning
   picks the character. `similarity` is relative: compare rows with each other, not with a threshold. Meaning does not
   know the length, pitch or level of a sound; the features do.
3. Example (find_similar_sounds). Give a slot number, a library id, a take id, a WAV path or words, with start_s and seconds
   for a moment inside a long file: the nearest library sounds come back, the example itself left out. A library sound
   that has a vector costs nothing as the example; anything else is sent to Google now (about $0.00016 per audio second).

Growing the library. generate_sounds makes sounds from a description (get_guide("sampling")). extract_sounds cuts a recording
(a sampled loop, a field recording, the piece of a generate_sounds result) into single sounds: hits (transient one-shots: drum hits,
stabs), notes (held pitched notes with silence between), phrases (passages with silence between), events (sounds that ring into each
other, such as struck chords), windows (of continuous material). Of hits, notes and phrases that are alike only one is kept.
centroid_min_hz and centroid_max_hz keep only sounds of a brightness: kicks lie under 200 Hz, snares at 800-4000, shouts at 500-3000.
import_sounds takes finished WAVs as they are. Each becomes a library record with measured features, ready for search_sounds and load_sound. Use sounds this way and let a pattern place
every hit: a loop that is only played back brings its own tempo and timing into the track, and then the rhythms do not line up.

Vectors are made by a script that the human runs, because it spends money (cents): `uv run python scripts/embed_sounds.py`.
Every result that uses them carries `index`: when it says missing or stale, tell the human what `action` says. Until then
search_sounds(semantic=True) answers by words when there are no vectors at all (`mode` says "words"), and otherwise from the
vectors that exist. Without GEMINI_API_KEY it answers by words too, and `index` and `note` say what is missing;
find_similar_sounds and vibe_distance then give an error for anything that has no stored vector.

Judging a render: critique_take gives the measured 4-band balance and, when the key is set, a listening critique by a model;
measure_take the timing against the grid; vibe_distance the character: distance (1 - cosine, in gemini-embedding-2's space) of a take,
per song position when it is a song, which shows where the track drifts from the brief, to references you choose, in words
("1990s Bristol trip hop, dusty and slow") or as audio (a reference WAV, a library sound, an earlier take). What was sent to Google for
it is cached for repeats. Read distances relatively: which reference is nearest, which position drifts, how the second version moved
against the first with the same references. Spectral numbers answer mix questions (dull top, thin sub); distances answer
whether it sounds like the brief. None of them replaces listening. critique_take and listen
have a model hear the audio, and it can be wrong (get_guide("listening")), so give the human the take's WAV path (get_take) and ask."""

LISTENING = f"""Asking a model that hears: listen(sound) sends a library sound, a take or a WAV or MP3 (at most 30 s of it) to one of
Google's models and returns what it says it hears. With question= it answers that in words; without, `heard` has a description,
the instruments, a kind (for a single sound) and whether it is pitched. `evidence` says what was sent: 16 kHz mono, so nothing above
8 kHz and nothing about stereo can be judged from it. No answer is stored, and none changes the library.

Ask when
- you want to know what plays in a generated piece, a take or a stretch of one (start_s, seconds);
- you want words for the character of a pitched sound;
- the measurements leave several candidates and you need a tie-break.
Do not ask
- what a drum hit is that already has a name: the name is right more often. `disagrees_with_name` in a result says when the two differ;
- whether a part can be heard in a mix, without measuring it as well (critique_take with use_gemini=False has the four bands).

How far to believe it, measured on 2026-12-25. Three models got the same audio: gemini-3.8-flash, gemini-4-hydrogen (the default)
and gemini-4-carbon.
- 30 one-shots from the factory banks, five each of kick, snare, hat, perc, bass and melodic. The kind fitted the bank for 11, 16
  and 14 of the 30, in that order. Kicks: 1, 1 and 0 of 5. Hats: 1, 4 and 2 of 5. Bass: 2, 3 and 5 of 5. Named kicks came back as
  "snare" and "bass", a closed hat as "snare" and "clap". (Three of the five sounds in the kick bank had no telling name, so that
  count is the least sure.) Every answer was a fluent, confident sentence, and the three often disagreed.
- Eight pieces of 30 s. They told a solo bass, a solo electric piano and a full groove apart, except that the cheapest heard a drum
  groove in the solo bass. All three heard a "deep bassline" in a piece from which the bass had been removed, where a measurement
  shows the sustained low end gone. All three heard a bass and keys in a piece that had been asked for as a solo drum break, and
  there a measurement agreed with them and not with the request. All three heard a guitar in what had been asked for as Rhodes
  stabs; nobody has settled that one.
So it is one more opinion, right more often about what plays in a piece than about what a single drum hit is, and it does not say
when it cannot tell. Set it beside the name, the labels and the measurements, and let the human's ears decide.

What it costs, by the tokens Google counted: about $0.0003, $0.0022 and $0.0028 for a one-shot and $0.0014, $0.0038 and $0.0064 for
30 s, at rates read on {listening.PRICING_CHECKED}. The median wait for a one-shot was 2.8, 2.1 and 6.3 s. It counts toward the human's daily limit, also
when the answer is not `usable` (cut off, or not in the form asked for); silence is not sent. The default was the best of the three
on drums, cheaper and quicker than gemini-4-carbon, which was the best on bass (model= chooses another). The difference between
those two is within what 30 sounds can show.

critique_take is the older and narrower tool: another model hears a whole take and answers with scores and suggested changes against
a target vibe. How well that one hears was not measured. For an open question, use listen.

For notes, key, chords and tempo, ask analyze_music, not a model: on one loop two models named two different chord progressions and
neither matched what was measured (2026-12-25)."""

GUIDES = {"quickstart": QUICKSTART, "beats": BEATS, "device": DEVICE, "project": PROJECT_FORMAT, "library": LIBRARY, "sampling": sampling.GUIDE, "listening": LISTENING,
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
    the pages that have all the words it is about, those that say them most often first. The contents page comes last. Always
    under 6,000 characters."""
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

    # A section of the first page, the contents, only names what stands elsewhere: it comes after every other passage.
    hits, contents, lead = [], [], ""
    for n, slug, sections in pages:
        for anchor, body in sections:
            shown = 0
            for m in phrase.finditer(body):
                if m.start() >= shown:                                # a second place inside the passage before it is already shown
                    found, shown = passage(body, m.start())
                    (contents if slug == "index" else hits).append((_label(n, slug, anchor), found))
    if not hits:
        words = list(dict.fromkeys([w for w in words if w not in _QUESTION_WORDS] or words))
        patterns = [re.compile(_in_text(w), re.I) for w in words]
        ranked = []
        for n, slug, sections in [p for p in pages if not contents or p[1] != "index"]:
            places = [[[m.start() for m in p.finditer(body)] for p in patterns] for _, body in sections]
            if all(any(section[i] for section in places) for i in range(len(patterns))):
                # the passage comes from the section that has most of the words, then says them most often
                best = max(range(len(sections)), key=lambda i: (sum(map(bool, places[i])), sum(map(len, places[i])), -i))
                anchor, body = sections[best]
                first = min(at for found in places[best] for at in found)
                ranked.append((slug == "index", -sum(len(found) for section in places for found in section), n, _label(n, slug, anchor), passage(body, first)[0]))
        hits = [(label, found) for *_, label, found in sorted(ranked)]
        named = _shortened(" and ".join(map(repr, words)), 300)
        where = "only the contents page has" if contents else "no section has"
        lead = f"{where} {_shortened(query)!r} as a phrase; these pages have {named}, the ones that say it most often first:\n\n" if hits else ""
    hits += contents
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
