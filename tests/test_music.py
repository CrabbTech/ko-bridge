"""Reading the music in audio: synthetic loops whose tempo, tuning, chords and bass are known, noise and drums that have none, and made-up
readings for what is only arithmetic. Then the tool that serves it, tuning_cents in a project spec, and what the guides say."""
import numpy as np
import pytest
import soundfile as sf
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import config as C
from ko_bridge import library as L
from ko_bridge import music as M
from ko_bridge import project as PJ
from ko_bridge import server as srv

from .test_project_spec import _pattern, _records
from .virtual_ep133 import EMPTY_PROJECT, make_project, noise, pcm16, tone

BARS = [(45, (57, 60, 64, 67)), (41, (57, 60, 64, 65)), (36, (55, 59, 60, 64)), (43, (55, 59, 62, 65))]       # Am7, Fmaj7, Cmaj7, G7 over their roots


def progression(cents: float = 0.0, sr: int = 48000, bpm: float = 100.0) -> np.ndarray:
    """Four bars of chords over a bass note on each beat, with a click on each beat, all of it `cents` from standard pitch."""
    beat, x = 60 / bpm, np.zeros(round(16 * 60 / bpm * sr))

    def add(start: int, midi: int, level: float, partials: tuple[float, ...], decay: float, t: np.ndarray) -> None:
        hz = 440 * 2 ** ((midi - 69 + cents / 100) / 12)
        x[start: start + len(t)] += level * np.exp(-t / decay) * sum(p * np.sin(2 * np.pi * hz * h * t) for h, p in enumerate(partials, start=1))
    for bar, (root, chord) in enumerate(BARS):
        for k in range(4):
            a, b = round((bar * 4 + k) * beat * sr), round((bar * 4 + k + 1) * beat * sr)
            t = np.arange(b - a) / sr
            add(a, root, 0.25, (1, 0.5, 0.3), 0.8, t)
            for midi in chord:
                add(a, midi, 0.07, (1, 0.5), 1.0, t)
            click = noise(0.004, sr, level=0.4, seed=k)
            x[a: a + len(click)] += click
    return x


def clicks(times_s, seconds: float, sr: int = 48000) -> np.ndarray:
    x = np.zeros(round(seconds * sr))
    for i, t in enumerate(times_s):
        hit = noise(0.05, sr, decay=0.01, seed=i)
        a = round(t * sr)
        x[a: a + len(hit)] += hit[: len(x) - a]
    return x


# ----------------------------------------------------------------------------- a loop that is known

@pytest.mark.parametrize("sr", [46875, 48000])
@pytest.mark.parametrize("cents", [0, 35, -20])
def test_a_progression_is_read_as_it_was_written(cents, sr):
    x = progression(cents, sr)
    measured, clear = M.tuning(x, sr)
    assert measured == pytest.approx(cents, abs=2) and clear > 0.8
    r = M.read(np.column_stack([x, x]), sr)
    assert (r["seconds"], r["tuning_cents"], r["tuning_clear"]) == (9.6, round(measured), round(clear, 2))
    assert r["tempo"] == {"bpm": 100.0, "bars": 4, "from": "its length is 4 bars at 100.0 BPM, and the onsets agree", "first_beat_s": 0.0}
    assert [b["bass"] for b in r["bars"]] == [[root] * 4 for root in ("A2", "F2", "C2", "G2")] and [b["bar"] for b in r["bars"]] == [1, 2, 3, 4]
    for bar, triad, names in zip(r["bars"], ("ACE", "FAC", "CEG", "GBD"), (("Am", "Am7"), ("F", "Fmaj7"), ("C", "Cmaj7"), ("G", "G7"))):
        assert set(triad) <= set(bar["notes"]) and len(bar["notes"]) == 4 and bar["chord_guess"] in names
    pk = M.peaks(x, sr)
    ranked = [name for name, _score in M._keys(M.pitch_classes(pk, measured))]
    assert {"C major", "A minor"} <= set(ranked[:3]) and r["key"] == ranked[0] in ("C major", "A minor") and r["key_runner_up"] == ranked[1]
    assert M.key(M.pitch_classes(pk, measured))[2] == pytest.approx(r["key_margin"], abs=0.006)
    assert r["believe_it"] == M.BELIEVE, "nothing to doubt here"


@pytest.mark.parametrize("sr", [26250, 46875, 48000])
def test_a_low_note_keeps_its_octave(sr):
    for name, midi in (("E1", 28), ("A1", 33), ("C2", 36), ("A2", 45), ("B3", 59)):
        hz = 440 * 2 ** ((midi - 69) / 12)
        t = np.arange(round(0.5 * sr)) / sr
        assert M.low_note(0.3 * np.sin(2 * np.pi * hz * t) + 0.2 * np.sin(4 * np.pi * hz * t), sr) == name
    assert M.low_note(0.3 * np.sin(2 * np.pi * 110 * 2 ** (0.4 / 12) * t), sr, cents=40) == "A2" and M.low_note(0.3 * np.sin(2 * np.pi * 110 * 2 ** (0.6 / 12) * t), sr) == "A#2"
    assert M.low_note(0.002 * np.sin(2 * np.pi * 110 * t), sr) is None, "quieter than -48 dBFS"
    assert M.low_note(0.3 * np.sin(2 * np.pi * 880 * t), sr) is None, "nothing low in it"
    assert M.low_note(t[:100], sr) is None and M.low_note(np.zeros(sr), sr) is None


def test_a_bar_of_rest_has_no_notes_and_no_bass():
    x = progression()
    x[len(x) // 4: len(x) // 2] = 0
    assert M.read(x, 48000)["bars"][1] == {"bar": 2}


def test_audio_shorter_than_a_bar_is_read_as_one():
    r = M.read(sum(tone(440 * 2 ** ((m - 69) / 12), 1.5, 48000, level=0.2) for m in (52, 55, 59, 62)), 48000)        # Em7
    assert len(r["bars"]) == 1 and set(r["bars"][0]["notes"]) == set("EGBD") and r["bars"][0]["chord_guess"] == "Em7"


# ----------------------------------------------------------------------------- what cannot be read

@pytest.mark.parametrize("x", [noise(8.0, 48000, decay=100.0, level=0.4), clicks(np.arange(0, 8, 0.25), 8.0)], ids=["noise", "drums"])
def test_noise_and_drums_have_no_clear_pitch_and_say_so(x):
    r = M.read(x, 48000)
    assert r["tuning_clear"] < 0.4 and r["believe_it"].startswith(M.BELIEVE) and "The pitch is not clear here (tuning_clear under 0.4)" in r["believe_it"]


@pytest.mark.parametrize("x, said", [(np.zeros(96000), "silent"), (np.full(96000, 0.0005), "silent"), (tone(440, 0.5, 48000), "0.50 s of audio is too short")])
def test_silence_and_too_little_audio_are_errors_that_say_what_to_do(x, said):
    with pytest.raises(ValueError, match=f"{said}.*seconds"):
        M.read(x, 48000)


def test_a_close_key_is_called_one(monkeypatch):
    monkeypatch.setattr(M, "key", lambda _shares: ("C major", "A minor", 0.02))
    assert M.read(progression(), 48000)["believe_it"] == f"{M.BELIEVE} The key is a close call between the two named."


# ----------------------------------------------------------------------------- tempo

def test_a_tempo_or_bars_that_are_given_are_used():
    x = clicks(np.arange(0.35, 8, 0.5), 8.2)
    t = M.tempo(x, 48000, bpm=120.0)
    assert t["bpm"] == 120.0 and "bars" not in t and t["first_beat_s"] == pytest.approx(0.35, abs=0.025) and t["from"] == "the bpm you gave"
    t = M.tempo(x, 48000, bars=4)
    assert t["bpm"] == pytest.approx(4 * 240 / 8.2) and t["bars"] == 4 and t["first_beat_s"] == 0.0
    assert M.tempo(clicks(np.arange(0, 8, 0.5), 8.0), 48000, bpm=120.0)["bars"] == 4
    with pytest.raises(ValueError, match="99 bars in 8.20 s would be 2898 BPM"):
        M.tempo(x, 48000, bars=99)


def test_a_beat_just_before_or_after_the_start_is_the_start():
    for late in (0.0, 0.03, 0.47):
        assert M.tempo(clicks(np.arange(late, 7.8, 0.5), 8.2), 48000, bpm=120.0)["first_beat_s"] == 0.0


@pytest.mark.parametrize("bpm, bars, other", [(80.0, 4, (8, 160.0)), (130.0, 4, (2, 65.0)), (90.0, 2, (4, 180.0))])
def test_of_two_fits_the_middle_tempo_wins(bpm, bars, other):
    seconds = bars * 240 / bpm
    t = M.tempo(clicks(np.arange(0, seconds - 0.01, 30 / bpm), seconds), 48000)
    assert (t["bars"], round(t["bpm"], 1)) == (bars, bpm) and "the onsets agree" in t["from"] and t["other_fits"] == [{"bars": other[0], "bpm": pytest.approx(other[1], abs=0.01)}]


def test_a_length_that_fits_no_tempo_leaves_the_onsets():
    t = M.tempo(clicks(np.arange(0, 8.7, 60 / 110), 8.8), 48000)       # 4 bars would be 109.1, 2 % is 111.3
    assert t["bpm"] == pytest.approx(109.1, abs=0.1) and t["bars"] == 4
    t = M.tempo(clicks(np.arange(0, 9.9, 60 / 110), 10.0), 48000)
    assert t["bpm"] == pytest.approx(110.0, abs=0.5) and "bars" not in t and t["from"] == "onsets only: the length is not a whole number of bars at that tempo"
    assert t["other_fits"] == [{"bars": 4, "bpm": 96.0}]


# ----------------------------------------------------------------------------- the same at another pitch

READING = {"seconds": 12.63, "tempo": {"bpm": 76.0, "bars": 4, "from": "its length", "first_beat_s": 0.5, "other_fits": [{"bars": 8, "bpm": 152.0}]}, "tuning_cents": 33,
           "tuning_clear": 0.81, "key": "C minor", "key_runner_up": "D# major", "key_margin": 0.15,
           "bars": [{"bar": 1, "notes": ["F", "G#", "C", "B"], "chord_guess": "C#maj7", "bass": ["A#1", None, "C#1", "B1"]}, {"bar": 2, "notes": ["E"], "chord_guess": "E7"}, {"bar": 3}]}


@pytest.mark.parametrize("semitones, cents, key, notes, chord, bass, bpm", [
    (2, 33, "D minor", ["G", "A#", "D", "C#"], "D#maj7", ["C2", None, "D#1", "C#2"], 85.3),
    (1.62, -5, "D minor", ["G", "A#", "D", "C#"], "D#maj7", ["C2", None, "D#1", "C#2"], 83.5),       # 33 + 162 = 195: two semitones up at -5
    (-1.0, 33, "B minor", ["E", "G", "B", "A#"], "Cmaj7", ["A1", None, "C1", "A#1"], 71.7),
    (2.54, -13, "D# minor", ["G#", "B", "D#", "D"], "Emaj7", ["C#2", None, "E1", "D2"], 88.0)])
def test_a_reading_is_moved_by_arithmetic(semitones, cents, key, notes, chord, bass, bpm):
    r = M.transposed(READING, semitones)
    assert (r["tuning_cents"], r["key"], r["tempo"]["bpm"]) == (cents, key, bpm)
    assert r["bars"][0] == {"bar": 1, "notes": notes, "chord_guess": chord, "bass": bass} and r["bars"][2] == {"bar": 3}
    assert r["bars"][1]["chord_guess"].endswith("7") and r["tempo"]["bars"] == 4 and r["tempo"]["other_fits"][0]["bpm"] == pytest.approx(2 * bpm, abs=0.11)
    assert READING["bars"][0]["notes"] == ["F", "G#", "C", "B"], "the reading given is not changed"


def test_the_arithmetic_is_what_the_audio_does():
    """A loop pitched by a change of speed, as the device does it, reads as the reading of the loop moved by as much."""
    x = progression(20)
    faster = 2 ** (1.5 / 12)
    pitched = np.interp(np.arange(0, len(x) - 1, faster), np.arange(len(x)), x)
    heard, reckoned = M.read(pitched, 48000), M.transposed(M.read(x, 48000), 1.5)
    assert heard["tuning_cents"] == pytest.approx(reckoned["tuning_cents"], abs=2) and heard["tempo"]["bpm"] == pytest.approx(reckoned["tempo"]["bpm"], abs=0.2)
    assert heard["key"] == reckoned["key"] and [b["bass"] for b in heard["bars"]] == [b["bass"] for b in reckoned["bars"]]


# ----------------------------------------------------------------------------- groups beside each other

def _stem(bass=(), notes=(), cents=0, clear=0.8) -> dict:
    return {"tuning_cents": cents, "tuning_clear": clear, **({"bass": list(bass)} if bass else {}), "bars": [{"bar": i, "notes": list(n)} for i, n in enumerate(notes, 1)]}


def test_two_basses_on_different_notes():
    ours, loops = _stem(["F2", "F2", "A2", "A2", "C2", "C2"]), _stem(["D2", "A1", "A1", "A#1", "C3", None])
    said, = M.clashes({"B": ours, "C": loops}, 6)
    assert said == ("Groups B and C both play bass notes, and on different notes in 3 of the 4 beats where both sound (beat 4: A against A#; beat 1: F against D; beat 2: F against A): two bass lines at once. "
                    "If the low end blurs, high-pass the loop's group or follow its notes.")
    assert M.clashes({"B": _stem(["E2", "A1", "D#2", "D#2"]), "C": _stem(["E1", "G#1", "D#1", None])}, 4) == [], "one beat is a passing note"
    assert M.clashes({"B": _stem(["E2"] * 9), "C": _stem(["E1"] * 7 + ["F1"] * 2)}, 9) == [], "under a quarter of the beats"
    assert M.clashes({"B": ours, "C": _stem(notes=["F"])}, 6) == [], "a group without a bass"


def test_two_tunings():
    said, = M.clashes({"B": _stem(cents=2), "C": _stem(cents=35)}, 16)
    assert said == ("Group B is tuned 2 cents and group C 35 cents from standard pitch: 33 apart. Give the spec tuning_cents: 35 so that concert notes follow the loop, or pitch the "
                    "loop by whole semitones.")
    assert "tuning_cents: -30 so" in M.clashes({"B": _stem(cents=-30), "C": _stem(cents=5)}, 16)[0]
    assert M.clashes({"B": _stem(cents=-45), "C": _stem(cents=45)}, 16) == [], "10 apart on the circle"
    assert M.clashes({"B": _stem(cents=0), "C": _stem(cents=20)}, 16) == []


def test_notes_a_semitone_from_another_groups():
    loop, lead = ["A", "F", "D", "C"], ["G", "D", "G#", "B"]
    said, = M.clashes({"C": _stem(notes=[loop] * 4), "D": _stem(notes=[lead, lead, loop, lead])}, 16)
    assert said == ("Group D plays notes a semitone from group C's in 3 of 4 bars (bar 1: G# and B against A and C): they will sound wrong unless it is a passing note. "
                    "Use the notes analyze_music gives for the bar.")
    assert M.clashes({"C": _stem(notes=[loop] * 4), "D": _stem(notes=[lead, loop, loop, loop])}, 16) == [], "in one bar of four"
    assert M.clashes({"C": _stem(notes=[["G#", "A"]]), "D": _stem(notes=[["A"]])}, 4) == [], "C plays that semitone itself: it is harmony"
    # measured on the device, 2026-12-25: a loop on Emaj7 (B, G#, E, D#) was called wrong against a bass on E
    assert M.clashes({"B": _stem(notes=[["E", "B", "F#", "G#"]] * 2), "C": _stem(notes=[["G#", "B", "D#", "E"]] * 2)}, 8) == []
    said, = M.clashes({"C": _stem(notes=[["G#", "C"]]), "D": _stem(notes=[["A"]])}, 4)
    assert said.startswith("Group D plays notes a semitone from group C's in 1 of 1 bars (bar 1: A against G#)") or said.startswith("Group C plays notes a semitone from group D's")


def test_groups_that_agree_or_are_not_clear_and_the_order_and_number_of_sentences():
    good = _stem(["F2", "F2", "A2", "C2"], [["F", "A", "C"]], 3)
    bad = _stem(["E2", "E2", "G#2", "B2"], [["E", "G#", "B"]], 40)
    assert M.clashes({"B": good, "C": good}, 4) == [] == M.clashes({}, 4) == M.clashes({"B": good}, 4)
    assert len(M.clashes({"B": good, "C": bad}, 4)) == 3 and M.clashes({"B": good, "C": {**bad, "tuning_clear": 0.49}}, 4) == []
    said = M.clashes({"A": good, "B": bad, "C": _stem(["C2"] * 4, [["F#", "A#", "C#"]], -25), "D": _stem(["G2"] * 4, [["G", "D"]], 20)}, 4)
    assert len(said) == 6 and all("both play bass notes" in s for s in said)
    said = M.clashes({"B": good, "C": bad, "D": _stem(notes=[["A#", "F#"]], cents=70 - 100)}, 4)
    assert [("both play bass notes" in s, "is tuned" in s, "a semitone from" in s) for s in said] == [(True, False, False)] + [(False, True, False)] * 3 + [(False, False, True)] * 2
    assert "36 apart" not in said[1] and [int(s.split(": ")[1].split(" ")[0]) for s in said[1:4]] == [37, 33, 30], "the worst first"


# ----------------------------------------------------------------------------- the tool

def test_the_tool_reads_a_wav(tmp_path):
    path = str(tmp_path / "loop.wav")
    sf.write(path, progression(35), 48000)
    r = srv.analyze_music(path)
    assert list(r) == ["sound", "seconds", "tempo", "tuning_cents", "tuning_clear", "key", "key_runner_up", "key_margin", "bars", "believe_it"]
    assert r["sound"] == "loop.wav" and r["tempo"]["bpm"] == 100.0 and r["tuning_cents"] == 35 and r["key"] == "C major"
    r = srv.analyze_music(path, target_bpm=115)
    will = r["as_it_will_sound"]
    assert list(r)[-1] == "believe_it" and list(will) == ["semitones", "bpm", "key", "tuning_cents", "bars", "whole_semitones", "tune_to", "or_stretch"]
    assert (will["semitones"], will["bpm"], will["key"], will["tuning_cents"]) == (2.42, 115.0, "D# major", -23) and will["bars"][0]["bass"] == ["C3"] * 4
    assert will["whole_semitones"] == [{"semitones": 2, "bpm": 112.2, "key": "D major", "tuning_cents": 35}, {"semitones": 3, "bpm": 118.9, "key": "D# major", "tuning_cents": 35}]
    assert will["tune_to"] == "tuning_cents -23 in the project spec puts concert notes in tune with it"
    assert will["or_stretch"].startswith('time_mode "bpm" with sample_bpm 100.0 plays it at the project\'s tempo in its own key (C major, 35 cents sharp); measured 2026-12-25')
    assert "whole_semitones" not in srv.analyze_music(path, semitones=-2)["as_it_will_sound"]
    r = srv.analyze_music(path, start_s=2.4, seconds=2.4, bars=1)
    assert r["seconds"] == 2.4 and [b["bass"] for b in r["bars"]] == [["F2"] * 4]


def test_the_tool_reads_a_slot_of_the_library():
    lib = L.Library()
    lib.note_upload(646, pcm16(np.column_stack([progression(0, 46875)] * 2)), 46875, 2, "tw soul bed", None)
    r = srv.analyze_music("646")
    assert r["sound"] == "646 tw soul bed" and r["seconds"] == 9.6 and r["tempo"]["bars"] == 4 and [b["bass"][0] for b in r["bars"]] == ["A2", "F2", "C2", "G2"]


def test_the_tool_reads_a_take_from_its_start_mark_to_the_end_of_its_last_bar():
    x = np.concatenate([noise(0.7, 48000, decay=10.0, level=0.3), progression(), np.zeros(48000)])
    sf.write(C.file_path("takes", "pattern-1.wav"), x, 48000)
    info = {"take_id": "pattern-1", "wav": C.file_path("takes", "pattern-1.wav"), "kind": "pattern", "bpm": 100.0, "bars": 4, "start_sample": 33600}
    C.write_json(C.file_path("takes", "pattern-1.json"), info)
    r = srv.analyze_music("pattern-1")
    assert (r["sound"], r["seconds"], r["tempo"]["bars"], r["tempo"]["first_beat_s"]) == ("pattern-1", 9.6, 4, 0.0) and [b["bass"][0] for b in r["bars"]] == ["A2", "F2", "C2", "G2"]
    C.write_json(C.file_path("takes", "pattern-1.json"), {**info, "kind": "record"})
    assert srv.analyze_music("pattern-1")["seconds"] == 10.6


def test_long_audio_is_cut_and_the_bars_are_counted(tmp_path):
    path = str(tmp_path / "long.wav")
    sf.write(path, np.tile(progression(sr=26250), 13), 26250)
    r = srv.analyze_music(path, bpm=100, semitones=1.5)
    assert r["seconds"] == 120.0 and r["cut"] == "only the first 120 s of 125 were read: start_s and seconds choose another stretch"
    assert len(r["bars"]) == 16 == len(r["as_it_will_sound"]["bars"]) and r["more_bars"] == 34


@pytest.mark.parametrize("args, said", [
    ({"semitones": 1, "target_bpm": 90}, "give one of them"), ({"start_s": 9.0}, "0.60 s of audio is too short.*seconds"), ({"start_s": -1}, "start_s must be 0 or more"),
    ({"start_s": 50}, "0.00 s of audio is too short.*start_s"), ({"seconds": 0}, "seconds more than 0")])
def test_the_tool_says_what_to_give_instead(tmp_path, args, said):
    path = str(tmp_path / "loop.wav")
    sf.write(path, progression(), 48000)
    with pytest.raises(ToolError, match=said):
        srv.analyze_music(path, **args)


def test_a_sound_that_is_none():
    with pytest.raises(ToolError, match="no library sound, take or audio file 'a warm loop'"):
        srv.analyze_music("a warm loop")


# ----------------------------------------------------------------------------- concert notes that follow a loop

PAD = {"group": "C", "pad": ".", "slot": 600, "trim_end": 10}


def _concert(native: float, pads: list[dict], base: bytes = EMPTY_PROJECT, **spec) -> tuple[bytes, dict]:
    tar, _doc, account = PJ.compile_spec(PJ.ProjectSpec.model_validate({"pads": pads, **_pattern({"pad": ".", "step": 0, "concert": "E3"}), **spec}), base, {},
                                         pitch_by_slot={600: native})
    return tar, account


@pytest.mark.parametrize("native", [57.0, 57.3, 56.7, 56.5, 57.49])
@pytest.mark.parametrize("aim", [33, -33, 49])
def test_concert_notes_aim_at_the_tuning_that_is_given(native, aim):
    tar, account = _concert(native, [PAD], tuning_cents=aim)
    d = PJ.describe(tar)["pads"]["C:."]
    sounding = native + d["pitch"] + d["cents"] / 100 + _records(tar, "C01")[0][2] - d["root_note"]
    assert sounding == pytest.approx(52 + aim / 100, abs=0.0051)
    if (native, aim) == (57.49, 49):
        assert account.get("concert_tuning") is None, "it is there already"
    else:
        said = account["concert_tuning"]["C:."]
        assert f"tuning_cents aims {abs(aim)} cents {'above' if aim > 0 else 'below'} that" in said and "for the concert notes" in said


def test_no_tuning_given_is_what_it_was():
    for native in (57.0, 57.3):
        assert _concert(native, [PAD], tuning_cents=0) == _concert(native, [PAD])
    assert _concert(57.3, [PAD])[1]["concert_tuning"]["C:."] == "cents -30 for the concert notes: slot 600 was measured 30 cents above A3; give the pad cents to choose them yourself"


def test_the_furthest_tuning_stays_within_what_a_pad_holds():
    tar, _account = _concert(56.5, [PAD], tuning_cents=50)
    d = PJ.describe(tar)["pads"]["C:."]
    assert 100 * d["pitch"] + d["cents"] == 99
    with pytest.raises(ValueError, match="tuning_cents"):
        PJ.ProjectSpec(tuning_cents=51)


def test_a_pad_with_cents_or_outside_the_spec_is_left_alone_also_with_a_tuning():
    tar, account = _concert(57.3, [{**PAD, "cents": 7}], tuning_cents=33)
    assert PJ.describe(tar)["pads"]["C:."]["cents"] == 7 and "concert_tuning" not in account
    base = make_project(scenes=1, pads={("C", 10): {"slot": 600, "trimEnd": 10}})
    tar, account = _concert(57.3, [], base, tuning_cents=-40)
    assert "not tuned" in account["concert_tuning"]["C:."] and "cents=-70" in account["concert_tuning"]["C:."] and PJ.describe(tar)["pads"] == PJ.describe(base)["pads"]
    held = PJ.compile_spec(PJ.ProjectSpec(pads=[{**PAD, "cents": -70}]), base, {})[0]
    assert "concert_tuning" not in _concert(57.3, [], held, tuning_cents=-40)[1], "tuned already, though the record has it as a semitone down and 30 cents up"


# ----------------------------------------------------------------------------- the guides

@pytest.mark.parametrize("topic, words", [
    ("beats", "7. Over a loop, read it first. analyze_music(sound) gives its tempo and bars"), ("beats", "Start every bar of the bass on the root of the loop's chord"),
    ("beats", "8. Chopping and bass. chop_sample cuts a loop across twelve pads"), ("beats", "check it against the bars analyze_music gave"),
    ("beats", "is also missing on the last pass. play_pattern(scene=n, stems=True) plays each group alone"), ("beats", "the lead 8 dB below the drums"),
    ("quickstart", "analyze_music reads tempo, tuning, key and notes by measurement, and play_pattern(stems=True) plays each group alone. The human's ears outrank"),
    ("project", '"bpm": 120, "tuning_cents": 0,'), ("project", "`tuning_cents` moves what concert notes aim at: give it the tuning analyze_music reads from a loop"),
    ("listening", "For notes, key, chords and tempo, ask analyze_music, not a model: on one loop two models named two different chord progressions")])
def test_the_guides_name_it(topic, words):
    assert words in " ".join(srv.get_guide(topic).split())


def test_the_beats_guide_keeps_its_steps():
    guide = srv.get_guide("beats")
    assert [guide.count(f"\n{n}. ") for n in range(1, 12)] == [1] * 11 and "ask the human, or ask\n   listen" not in guide


def test_a_lead_that_dips_low_is_no_second_bass():
    """Measured on the device, 2026-12-25: a lead with notes at D3 and C3 was called a second bass against a bass at C2."""
    bass, lead = _stem(["F1", "F1", "A1", "A1"], [["F", "A", "C"]], 0), _stem(["D3", "C4", "C3", "C3"], [["F", "A", "C"]], 0)
    assert M.clashes({"B": bass, "D": lead}, 4) == []


def test_a_group_that_is_off_is_named_once():
    """A lead a semitone from both the bass and the loop gets one sentence, not one for each."""
    loop = _stem([None] * 4, [["A", "F", "D", "C"]] * 2, 0)
    bass = _stem([None] * 4, [["A", "F", "D", "C"]] * 2, 0)
    lead = _stem([None] * 4, [["G", "D", "G#", "B"]] * 2, 0)
    said = M.clashes({"B": bass, "C": loop, "D": lead}, 4)
    assert len(said) == 1 and said[0].startswith("Group D plays notes a semitone from group")


# ----------------------------------------------------------------------------- a direction, and a beat to play over

@pytest.mark.parametrize("name, number", [("Ab3", 56), ("G#3", 56), ("Cb4", 59), ("B3", 59), ("Fb3", 52), ("E#3", 53), ("B#3", 60), ("C4", 60), ("Gb2", 42), ("c-1", 0)])
def test_note_names_of_flat_keys(name, number):
    """A flat minor has a C flat and an F flat: both were a KeyError until 2026-12-26."""
    assert PJ.note_number(name) == number


def test_the_beats_guide_starts_with_a_direction():
    """The owner on three beats, 2026-12-26: unclear what they are trying to achieve, they need a strong direction from the beginning."""
    guide = " ".join(srv.get_guide("beats").split())
    assert guide.index("Direction before sounds.") < guide.index("1. Tempo and feel first.") < guide.index("A beat to play over.") < guide.index("How a beat goes flat: no direction")
    for words in ("the one idea the two or four bars a listener would remember", "The idea is heard in the first bar of the track.", "No section brings new material.",
                  "No lead and no melody of its own", "Its names are in sharps: A flat minor reads G# minor.", "Hand over a chart with the take",
                  "several events at one step on one pad in \"key\" mode, each with its own \"concert\" note", 'lo-fi, swing 58-64 K "X.........x....."'):
        assert words in guide, words
