"""A project spec lowered to an archive and decoded again, checked against the raw bytes of the members, on synthetic
archives. The numbers here are the device's (docs/spike-results.md, "Protocol facts"), written out rather than imported."""
import struct

import pytest
from epsysex.tar import member_payloads

from ko_bridge import project as PJ

from .virtual_ep133 import EMPTY_PROJECT, make_project

MEMBER = {".": 10, "0": 11, "enter": 12, "1": 7, "2": 8, "3": 9, "4": 4, "5": 5, "6": 6, "7": 1, "8": 2, "9": 3}
OFFSET = {label: i for i, label in enumerate([".", "0", "enter", "1", "2", "3", "4", "5", "6", "7", "8", "9"])}
BASE = {"A": 36, "B": 48, "C": 60, "D": 72}


def _write(spec: dict, base: bytes = EMPTY_PROJECT, frames: dict | None = None, **kw) -> bytes:
    return PJ.compile_spec(PJ.ProjectSpec.model_validate(spec), base, frames or {}, **kw)[0]


def _records(tar: bytes, pattern: str) -> list[tuple]:
    """(tick, pad byte, note, velocity, duration, flag) of every 8-byte record, unpacked here and not by the bridge."""
    payload = member_payloads(tar)[f"patterns/{pattern.lower()}"]
    assert payload[0] == payload[3] == 0 and len(payload) == 4 + 8 * payload[2]
    return [struct.unpack_from("<HBBBHB", payload, at) for at in range(4, len(payload), 8)]


def _pattern(*events, group="C", number=1, bars=1, **kw) -> dict:
    return {"patterns": [{"group": group, "number": number, "bars": bars, "events": list(events), **kw}]}


def test_group_base_notes():
    assert PJ.GROUP_BASE_NOTE == BASE


@pytest.mark.parametrize("group", "ABCD")
def test_every_pad_label_lands_in_its_member_and_comes_back(group):
    pads = [{"group": group, "pad": label, "slot": 100 + i, "trim_end": 1000 + i} for label, i in OFFSET.items()]
    tar = _write({"pads": pads})
    files = member_payloads(tar)
    assert sorted(n for n in files if n.startswith("pads/")) == [f"pads/{group.lower()}/p{n:02d}" for n in range(1, 13)]
    back = PJ.describe(tar)["pads"]
    for label, i in OFFSET.items():
        name = f"pads/{group.lower()}/p{MEMBER[label]:02d}"
        record, note = files[name], BASE[group] + i
        assert struct.unpack_from("<H", record, 1)[0] == 100 + i and struct.unpack_from("<II", record, 4) == (0, 1000 + i)
        assert record[24] == note
        assert PJ.pad_member_number(label) == MEMBER[label] and PJ.label_for_member(MEMBER[label]) == label and PJ.pad_note(group, label) == note
        assert PJ.pad_for_note(note) == {"note": note, "group": group, "pad": label, "member": name}
        d = back[f"{group}:{label}"]
        assert (d["slot"], d["member"], d["note"], d["root_note"], d["trim_end"]) == (100 + i, name, note, note, 1000 + i)


@pytest.mark.parametrize("group", "ABCD")
def test_every_pad_label_plays_the_right_pad_at_its_native_pitch(group):
    tar = _write(_pattern(*[{"pad": label, "step": i} for label, i in OFFSET.items()], group=group))
    expected = [(24 * i, (MEMBER[label] - 1) * 8, BASE[group] + i) for label, i in OFFSET.items()]
    assert [r[:3] for r in _records(tar, f"{group}01")] == expected
    assert [e["pad"] for e in PJ.describe(tar)["patterns"][f"{group}01"]["events"]] == list(OFFSET)


def test_every_field_of_a_pad_survives():
    pad = {"group": "B", "pad": "5", "slot": 777, "trim_start": 70000, "trim_end": 90000, "sample_bpm": 87.5, "amplitude": 140, "pitch": -7, "pan": -16,
           "attack": 12, "release": 200, "time_mode": "reverse", "choke": True, "play_mode": "legato", "root_note": 41, "midi_channel": 9}
    d = PJ.describe(_write({"pads": [pad]}))["pads"]["B:5"]
    assert {k: d[k] for k in pad if k not in ("group", "pad")} == {k: v for k, v in pad.items() if k not in ("group", "pad")}
    assert d["record_bytes"] == 27


def test_semitones_move_the_note_byte_from_the_pads_root():
    tar = _write(_pattern({"pad": ".", "step": 0}, {"pad": ".", "step": 1, "semitones": 5}, {"pad": ".", "step": 2, "semitones": -12},
                          {"pad": ".", "step": 3, "note": 61}))
    assert [r[2] for r in _records(tar, "C01")] == [60, 65, 48, 61]
    rooted = make_project(scenes=1, pads={("C", 10): {"slot": 600, "trimEnd": 10, "rootNote": 50}})
    tar = _write(_pattern({"pad": ".", "step": 0}, {"pad": ".", "step": 1, "semitones": 3}), rooted)
    assert [r[2] for r in _records(tar, "C01")] == [50, 53], "the root the slot has"
    with pytest.raises(ValueError, match="outside 0..127"):
        _write(_pattern({"pad": "9", "step": 0, "semitones": 60}, group="D"))


def test_concert_pitch_needs_and_uses_the_samples_pitch():
    spec = {"pads": [{"group": "C", "pad": ".", "slot": 600, "trim_end": 10}], **_pattern({"pad": ".", "step": 0, "concert": "E3"})}
    assert [r[2] for r in _records(_write(spec, pitch_by_slot={600: 57.0}), "C01")] == [60 + 52 - 57]
    with pytest.raises(ValueError, match="no pitch for slot 600"):
        _write(spec)


def test_velocity_and_duration_survive():
    tar = _write(_pattern({"pad": "1", "step": 0, "velocity": 1, "duration": 1}, {"pad": "1", "step": 1, "velocity": 127, "duration": 300}))
    assert [r[3:5] for r in _records(tar, "C01")] == [(1, 1), (127, 300)]
    assert [(e["velocity"], e["duration"]) for e in PJ.describe(tar)["patterns"]["C01"]["events"]] == [(1, 1), (127, 300)]


def test_a_step_is_24_ticks_and_ticks_past_a_byte_decode():
    tar = _write(_pattern({"pad": ".", "step": 1}, {"pad": ".", "step": 2.5}, {"pad": ".", "tick": 256}, {"pad": ".", "step": 16}, {"pad": ".", "tick": 1535}, bars=4))
    assert [r[0] for r in _records(tar, "C01")] == [24, 60, 256, 384, 1535]
    assert [e["tick"] for e in PJ.describe(tar)["patterns"]["C01"]["events"]] == [24, 60, 256, 384, 1535]
    assert (PJ.STEP_TICKS, PJ.BAR_TICKS, PJ.PPQN) == (24, 384, 96) and PJ.describe(tar)["patterns"]["C01"]["bars"] == 4


@pytest.mark.parametrize("event, bars", [({"tick": 384}, 1), ({"step": 16}, 1), ({"step": 40}, 2)])
def test_an_event_beyond_the_end_of_the_pattern_is_refused(event, bars):
    with pytest.raises(ValueError, match=f"beyond the {bars}-bar pattern C01"):
        _write(_pattern({"pad": ".", **event}, bars=bars))
    assert _records(_write(_pattern({"pad": ".", "tick": 384 * bars - 1}, bars=bars)), "C01")[0][0] == 384 * bars - 1


def test_fader_lanes_are_told_from_notes():
    lanes = [{"parameter": p, "points": [{"step": i, "value": 1.0}, {"step": 12, "value": 0.25}]} for i, p in enumerate(PJ.FADER_PARAMETERS)]
    tar = _write(_pattern({"pad": "7", "step": 0}, lanes=lanes))
    assert (0, 1, 0, 0, 32767, 0) in _records(tar, "C01") and (0, 0, 69, 100, 24, 0) in _records(tar, "C01")
    c01 = PJ.describe(tar)["patterns"]["C01"]
    assert [e["pad"] for e in c01["events"]] == ["7"] and list(c01["lanes"]) == list(PJ.FADER_PARAMETERS)
    assert all([(pt["tick"], pt["value"]) for pt in c01["lanes"][p]] == [(24 * i, 1.0), (288, 0.25)] for i, p in enumerate(PJ.FADER_PARAMETERS))


def test_scenes_song_and_cursor_round_trip():
    spec = {"patterns": [{"group": "A", "number": 2, "bars": 1}], "scenes": [{"patterns": {"A": 1}}, {"patterns": {"A": 2, "B": 3}, "time_signature": [3, 4]}],
            "song": [2, 1, 2], "current_scene": 2}
    d = PJ.describe(_write(spec, make_project(scenes=[[1, 3, 1, 1]])))
    assert [s["patterns"] for s in d["scenes"]] == [{"A": 1, "B": 3, "C": 1, "D": 1}, {"A": 2, "B": 3, "C": 1, "D": 1}]
    assert d["scenes"][1]["time_signature"] == [3, 4] and d["song"] == [2, 1, 2] and d["scene_cursor"] == 2
    base = make_project(scenes=3, song=[3, 1, 2])
    moved, scenes = member_payloads(_write({"current_scene": 3}, base)), member_payloads(base)["scenes"]
    assert [i for i, (a, b) in enumerate(zip(scenes, moved["scenes"])) if a != b] == [7 + 99 * 6 + 3], "moving the cursor changes one byte"
    with pytest.raises(ValueError, match="outside 1..1"):
        _write({**_pattern({"pad": ".", "step": 0}), "song": [2]})


def test_sidechain_routing_is_written_whole_or_not_at_all():
    def words(tar):
        return struct.unpack_from("<4H", member_payloads(tar)["fx_settings"], 152)
    routed = _write({"fx": {"type": "delay", "x": 0.25, "sidechain_sources": [{"group": "A", "pad": "1"}, {"group": "A", "pad": "2"}],
                            "sidechain_destinations": ["B", "C"]}}, make_project(scenes=1))
    assert words(routed) == (0b11000000, 0x8000, 0x8000, 0) and PJ.describe(routed)["fx"] == {"type": "delay", "x": 0.25, "y": 0.0}
    assert words(_write({"fx": {"type": "reverb"}}, routed)) == words(routed), "an fx change without routing keeps the slot's"
    assert words(_write({"fx": {"type": "delay", "sidechain_destinations": ["D"]}}, routed)) == (0, 0, 0, 0x8000), "groups left out are cleared"
    assert words(_write({"fx": {"clear_sidechain": True}}, routed)) == (0, 0, 0, 0)


def test_what_a_spec_sets_in_the_settings_is_read_back():
    base = make_project(scenes=1)
    assert PJ.describe(base)["fader_bases"] == {} and PJ.describe(base)["sidechain"] == {"sources": [], "destinations": [], "length": 0.0, "shape": 0.0}
    every = [{"group": g, "parameter": p, "value": round((12 * i + j) / 50, 3)} for i, g in enumerate("ABCD") for j, p in enumerate(PJ.FADER_PARAMETERS)]
    d = PJ.describe(_write({"fader_bases": every}, base))
    assert [{"group": g, "parameter": p, "value": v} for g, row in d["fader_bases"].items() for p, v in row.items()] == every
    assert d["fader_assignment"] == dict.fromkeys("ABCD", "modulation"), "the last one written"
    settings = member_payloads(_write({"fader_bases": [{"group": "B", "parameter": "lowpass", "value": 0.25}]}, base))["settings"]
    assert struct.unpack_from("<f", settings, 24 + 48 + 12)[0] == 0.25 and settings[217] == 3
    for source in [(g, label) for g in "ABCD" for label in OFFSET]:
        fx = {"type": "reverb", "x": 0.4, "y": 0.5, "output_compressor_drive": 0.22, "output_compressor_speed": 0.75, "sidechain_length": 0.38, "sidechain_shape": 0.55,
              "sidechain_sources": [{"group": source[0], "pad": source[1]}], "sidechain_destinations": ["B", "D"]}
        d = PJ.describe(_write({"fx": fx}, base))
        assert d["sidechain"] == {"sources": [":".join(source)], "destinations": ["B", "D"], "length": 0.38, "shape": 0.55}
        assert d["fx"] == {"type": "reverb", "x": 0.4, "y": 0.5} and d["output_compressor"] == {"drive": 0.22, "speed": 0.75}


# ----------------------------------------------------------------------------- fine pitch

def _pad_record(tar: bytes, member: str = "pads/c/p10") -> bytes:
    return member_payloads(tar)[member]


def _tuned(base: bytes = EMPTY_PROJECT, **fields) -> bytes:
    return _write({"pads": [{"group": "C", "pad": ".", "slot": 600, "trim_end": 10, **fields}]}, base)


@pytest.mark.parametrize("pitch, cents, stored", [(0, 0, (0, 0)), (0, 50, (0, 50)), (1, 25, (1, 25)), (0, -50, (-1, 50)), (0, -1, (-1, 99)), (0, -99, (-1, 1)),
                                                  (12, 99, (12, 99)), (12, -1, (11, 99)), (-12, 99, (-12, 99)), (-11, -99, (-12, 1)), (-5, 0, (-5, 0))])
def test_cents_are_stored_upwards_from_the_semitone_below(pitch, cents, stored):
    """Byte 26 was measured to raise the pitch by its unsigned value in cents: 50 gave +50.4, 206 gave +205.6 (2026-12-24)."""
    record = _pad_record(_tuned(pitch=pitch, cents=cents))
    assert struct.unpack_from("<bxxxxxxxxB", record, 17) == stored and len(record) == 27


def test_what_was_tuned_is_described_as_the_same_tuning():
    for pitch, all_cents in ((0, range(-99, 100)), (12, range(-99, 100)), (-12, range(100)), (-11, range(-99, 100))):
        for cents in all_cents:
            tar = _tuned(pitch=pitch, cents=cents)
            d = PJ.describe(tar)["pads"]["C:."]
            assert 100 * d["pitch"] + d["cents"] == 100 * pitch + cents and -12 <= d["pitch"] <= 12
            assert -49 <= d["cents"] <= 50 or d["pitch"] == 12, "the nearest semitone and what is left"
            assert (d["pitch"], d["cents"]) == (pitch, cents) or not -49 <= cents <= 50 or pitch == 12
            assert _tuned(pitch=d["pitch"], cents=d["cents"]) == tar, "what is described can be written"
    odd = bytearray(_pad_record(_tuned()))
    odd[26] = 206                                   # as measured, two semitones and 6 cents
    assert (PJ.decode_pad(bytes(odd))["pitch"], PJ.decode_pad(bytes(odd))["cents"]) == (2, 6) and PJ.decode_pad(bytes(odd[:26]))["cents"] == 0


def test_tuning_below_the_lowest_pitch_is_refused():
    with pytest.raises(ValueError, match="cents -1 at pitch -12.*one semitone lower.*-12 is the lowest"):
        _tuned(pitch=-12, cents=-1)
    for cents in (-100, 100):
        with pytest.raises(ValueError, match="cents"):
            _tuned(cents=cents)


def _concert(note: str, native: float, pads: list[dict], base: bytes = EMPTY_PROJECT) -> tuple[bytes, dict]:
    spec = {"pads": pads, **_pattern({"pad": ".", "step": 0, "concert": note})}
    tar, _doc, account = PJ.compile_spec(PJ.ProjectSpec.model_validate(spec), base, {}, pitch_by_slot={600: native})
    return tar, account


@pytest.mark.parametrize("native, cents", [(57.0, 0), (57.3, -30), (56.7, 30), (57.004, 0), (56.5, 50), (57.5, 50), (57.49, -49)])
@pytest.mark.parametrize("note, midi", [("E3", 52), ("F3", 53)])
def test_a_concert_note_sounds_at_its_pitch_to_the_cent(native, cents, note, midi):
    pad = {"group": "C", "pad": ".", "slot": 600, "trim_end": 10}
    tar, account = _concert(note, native, [pad])
    d = PJ.describe(tar)["pads"]["C:."]
    sounding = native + d["pitch"] + d["cents"] / 100 + _records(tar, "C01")[0][2] - d["root_note"]
    assert sounding == pytest.approx(midi, abs=0.0051) and d["cents"] == cents
    assert ("concert_tuning" in account) is (cents != 0) and (not cents or f"cents {cents:+d}" in account["concert_tuning"]["C:."])


def test_the_concert_correction_leaves_alone_what_the_caller_gave_or_did_not_list():
    pad = {"group": "C", "pad": ".", "slot": 600, "trim_end": 10}
    for cents in (0, 7):
        tar, account = _concert("E3", 57.3, [{**pad, "cents": cents}])
        assert PJ.describe(tar)["pads"]["C:."]["cents"] == cents and "concert_tuning" not in account
    base = _tuned()
    tar, account = _concert("E3", 57.3, [], base)
    assert _pad_record(tar) == _pad_record(base) and "not tuned" in account["concert_tuning"]["C:."] and "cents=-30" in account["concert_tuning"]["C:."]
    assert "concert_tuning" not in _concert("E3", 57.3, [], _tuned(cents=-30))[1], "tuned already"
    tar, account = _concert("E3", 57.3, [{**pad, "pitch": -12}])
    assert _pad_record(tar)[17:18] == b"\xf4" and _pad_record(tar)[26] == 0 and "not tuned" in account["concert_tuning"]["C:."]
    assert "concert_tuning" not in PJ.compile_spec(PJ.ProjectSpec.model_validate({"pads": [pad], **_pattern({"pad": ".", "step": 0})}), EMPTY_PROJECT, {},
                                                   pitch_by_slot={600: 57.3})[2], "no concert note, no correction"


# ----------------------------------------------------------------------------- fields that were lost without a word

def test_an_effect_without_a_type_keeps_the_type_the_slot_has():
    base = _write({"fx": {"type": "chorus", "x": 0.25, "y": 0.75}}, make_project(scenes=1))
    d = PJ.describe(_write({"fx": {"x": 0.5}}, base))
    assert d["fx"] == {"type": "chorus", "x": 0.5, "y": 0.75}
    d = PJ.describe(_write({"fx": {"output_compressor_drive": 0.2}}, base))
    assert d["fx"] == {"type": "chorus", "x": 0.25, "y": 0.75} and d["output_compressor"]["drive"] == 0.2
    assert PJ.describe(_write({"fx": {"type": "off"}}, base))["fx"] == {"type": "off"}, "off when asked"
    for off in (make_project(scenes=1), EMPTY_PROJECT):
        with pytest.raises(ValueError, match="x and y.*effect is off.*type"):
            _write({"fx": {"x": 0.5}}, off)
    with pytest.raises(ValueError, match="need a non-off"):
        _write({"fx": {"type": "off", "x": 0.5}}, base)
    assert _write({"fx": {}}, base) == base


def test_the_sidechains_length_and_shape_are_written_alone():
    base = _write({"fx": {"type": "delay", "sidechain_sources": [{"group": "A", "pad": "1"}], "sidechain_destinations": ["B"], "sidechain_length": 0.5,
                          "sidechain_shape": 0.5}}, make_project(scenes=1))
    before = PJ.describe(base)["sidechain"]
    assert PJ.describe(_write({"fx": {"sidechain_length": 0.25}}, base))["sidechain"] == {**before, "length": 0.25}
    assert PJ.describe(_write({"fx": {"sidechain_shape": 0.0}}, base))["sidechain"] == {**before, "shape": 0.0}


@pytest.mark.parametrize("point, bars", [({"tick": 384}, 1), ({"step": 16}, 1), ({"step": 40}, 2)])
def test_a_lane_point_beyond_the_end_of_the_pattern_is_refused(point, bars):
    with pytest.raises(ValueError, match=f"lane point at tick .* is beyond the {bars}-bar pattern C01"):
        _write(_pattern(lanes=[{"parameter": "level", "points": [{**point, "value": 0.5}]}], bars=bars))
    last = _write(_pattern(lanes=[{"parameter": "level", "points": [{"tick": 384 * bars - 1, "value": 0.5}]}], bars=bars))
    assert _records(last, "C01")[0][0] == 384 * bars - 1


@pytest.mark.parametrize("event, said", [({"step": 0, "note": 60, "semitones": 3}, "note and semitones"), ({"step": 0, "semitones": 0, "concert": "E3"}, "semitones and concert"),
                                         ({"step": 0, "note": 60, "semitones": 3, "concert": "E3"}, "note, semitones and concert"), ({"step": 1, "tick": 48}, "step 1 and tick 48")])
def test_an_event_that_says_a_thing_twice_is_refused(event, said):
    with pytest.raises(ValueError, match=said):
        PJ.NoteEvent.model_validate({"pad": ".", **event})


def test_an_event_as_describe_project_shows_it_can_be_written_again():
    """It has the position as step and as tick, which are the same place."""
    tar = _write(_pattern(*[{"pad": "1", "tick": t} for t in (0, 1, 100, 383)]))
    events = PJ.describe(tar)["patterns"]["C01"]["events"]
    assert all({"step", "tick"} <= e.keys() for e in events) and _write(_pattern(*events)) == tar
    assert PJ.NoteEvent(pad=".", step=0, note=None, semitones=3, concert=None).semitones == 3
