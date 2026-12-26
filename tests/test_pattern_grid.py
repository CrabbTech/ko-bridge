"""Patterns written as a drum grid, with swing, shifts, rolls, humanised velocities or as a copy of another pattern: what they become,
on hand-counted ticks. A beat is 96 ticks, a 16th step 24, a bar 384."""
import json
import re
import struct

import anyio
import pytest
from epsysex.compile import compile_project
from epsysex.tar import member_payloads
from mcp import Client
from pydantic import ValidationError

from ko_bridge import groove as GR
from ko_bridge import knowledge
from ko_bridge import project as PJ
from ko_bridge import server as srv

from .virtual_ep133 import EMPTY_PROJECT, make_project

ROOTS = {("A", 7): 39, ("A", 8): 40, ("B", 7): 51, ("B", 8): 52, ("C", 7): 63}        # pads 1 and 2 by archive number, with their own notes as roots
HELD = {"bars": 2, "events": [{"tick": 0, "pad": 7, "note": 39, "velocity": 100, "duration": 24}, {"tick": 100, "pad": 7, "note": 45, "velocity": 33, "duration": 700},
                              {"tick": 384, "pad": 7, "note": 39, "velocity": 90, "duration": 24}, {"tick": 480, "pad": 8, "note": 40, "velocity": 80, "duration": 5}],
        "automation": [{"tick": 0, "parameterID": 3, "value": 32767}, {"tick": 400, "parameterID": 3, "value": 12345}, {"tick": 10, "parameterID": 0, "value": 7}]}


@pytest.fixture
def base() -> bytes:
    """A slot whose pattern A01 has two bars: pad 1 at 0, 100 (raw note 45, held for 700 ticks) and 384, pad 2 at 480, and two lanes."""
    return make_project(scenes=1, patterns={"A01": HELD}, pads={at: {"slot": 600, "trimEnd": 10, "rootNote": root} for at, root in ROOTS.items()})


def _expand(*patterns: dict, base: bytes = EMPTY_PROJECT, **spec):
    plain, report = GR.expand(PJ.ProjectSpec.model_validate({"patterns": [{"group": "A", **p} for p in patterns], **spec}), base)
    return plain.patterns, report


def _hits(pattern: dict, base: bytes = EMPTY_PROJECT) -> list[tuple]:
    """(tick, pad, velocity) of what one pattern becomes, by tick."""
    return sorted((ev.tick, ev.pad, ev.velocity) for ev in _expand(pattern, base=base)[0][0].events)


def _ticks(pattern: dict, base: bytes = EMPTY_PROJECT) -> list[int]:
    return [tick for tick, _pad, _velocity in _hits(pattern, base)]


def _grid(*bars: str, **fields) -> dict:
    return {"bars": len(bars), "grid": {"1": list(bars)}, **fields}


def _records(tar: bytes, pattern: str) -> list[tuple]:
    """(tick, pad byte, note, velocity, duration, flag) of every record of a pattern member."""
    payload = member_payloads(tar)[f"patterns/{pattern.lower()}"]
    return [struct.unpack_from("<HBBBHB", payload, at) for at in range(4, len(payload), 8)]


def _compiled(spec: dict, base: bytes, **kw) -> tuple[bytes, dict]:
    tar, _doc, account = PJ.compile_spec(PJ.ProjectSpec.model_validate(spec), base, {}, **kw)
    return tar, account


# ----------------------------------------------------------------------------- the grid

@pytest.mark.parametrize("steps, size", [(8, 48), (12, 32), (16, 24), (24, 16), (32, 12)])
def test_a_bar_has_as_many_steps_as_the_string_has_characters(steps, size):
    assert _ticks(_grid("x" * steps)) == [i * size for i in range(steps)]


def test_every_character_has_its_velocity():
    assert _hits(_grid("Xxog.-..12345678")) == [(0, "1", 120), (24, "1", 100), (48, "1", 70), (72, "1", 40)] + [(192 + 24 * i, "1", 14 * (i + 1)) for i in range(8)]
    assert _hits(_grid("9.......")) == [(0, "1", 126)]
    hit, = _expand(_grid("x"))[0][0].events
    assert (hit.note, hit.semitones, hit.concert, hit.duration) == (None, None, None, 24), "the pad's own pitch"


def test_spaces_and_bars_are_for_the_eye_and_an_empty_string_is_a_rest():
    assert _hits(_grid("X... x...|o... g...")) == _hits(_grid("X...x...o...g..."))
    assert _ticks(_grid("", "x", " | ")) == [384]


@pytest.mark.parametrize("bar, says", [("x" * 15, "pad 1, bar 2: 15 characters .* 16 characters are sixteenths, 12 or 24 triplets"), ("x..q", "pad 1, bar 2: 'q' .*X accent.*a rest"),
                                       ("x..0", "bar 2: '0'")])
def test_a_bar_that_cannot_be_read_is_an_error_that_says_where(bar, says):
    with pytest.raises(ValueError, match=f"pattern A01, grid of {says}" if says.startswith("pad") else says):
        _expand(_grid("x", bar))


def test_a_string_fills_every_bar_a_list_repeats_and_numbers_write_single_bars():
    assert _ticks({"bars": 3, "grid": {"1": "x"}}) == [0, 384, 768]
    assert _ticks({"bars": 5, "grid": {"1": ["x...", ".x.."]}}) == [0, 480, 768, 1248, 1536]
    assert _ticks({"bars": 4, "grid": {"1": {"4": "x...", 2: ".x.."}}}) == [480, 1152]


@pytest.mark.parametrize("bars, says", [({"5": "x"}, "bar 5 is outside the pattern, which has bars 1 to 4"), ({"0": "x"}, "bar 0 is outside"), ([], "list of bars is empty"),
                                        (["x"] * 5, "the list has 5 bars and the pattern 4")])
def test_bars_the_pattern_does_not_have_are_an_error(bars, says):
    with pytest.raises(ValueError, match=f"pattern A01, grid of pad 1: .*{says}|pattern A01, grid of pad 1: {says}"):
        _expand({"bars": 4, "grid": {"1": bars}})


def test_two_and_three_hits_inside_a_step():
    assert _hits(_grid("r..............t")) == [(0, "1", 90), (12, "1", 90), (360, "1", 90), (368, "1", 90), (376, "1", 90)]
    assert _ticks(_grid(".r.t............", swing=58)) == [28, 38, 76, 83, 89], "from the late step to the next one"
    assert _ticks(_grid("r...............", swing=58)) == [0, 14], "a step before a late one is longer"
    fine = _ticks(_grid("...r" + "." * 44, swing=75))
    assert fine == [36, 40], "a step of 8 ticks that the swing moves past the next one keeps its length"


# ----------------------------------------------------------------------------- feel

@pytest.mark.parametrize("swing, late", [(50, 0), (54, 2), (58, 4), (66.7, 8), (75, 12)])
def test_swing_moves_the_second_sixteenth_of_every_eighth(swing, late):
    assert _hits(_grid("x" * 16, swing=swing)) == [(24 * i + late * (i % 2), "1", 100) for i in range(16)]
    assert _ticks(_grid("x" * 8, swing=swing)) == [48 * i for i in range(8)] and _ticks(_grid("x" * 12, swing=swing)) == [32 * i for i in range(12)]
    assert _expand(_grid("x", swing=swing))[1][0]["swing_ticks"] == late


def test_swing_moves_events_given_by_step_and_not_those_given_by_tick():
    events = [{"pad": "1", "step": 1}, {"pad": "2", "tick": 24}, {"pad": "3", "step": 1, "tick": 24}, {"pad": "4", "step": 1.5}, {"pad": "5", "step": 2}]
    assert _hits({"swing": 58, "events": events}) == [(24, "2", 100), (24, "3", 100), (28, "1", 100), (36, "4", 100), (48, "5", 100)]


def test_a_shift_moves_every_hit_of_its_pad():
    pattern = {"grid": {"1": ".x..............", "2": "..............x."}, "shift": {"1": -2, "2": 3}, "events": [{"pad": "1", "step": 4}, {"pad": "3", "step": 4}]}
    assert _hits(pattern) == [(22, "1", 100), (94, "1", 100), (96, "3", 100), (339, "2", 100)]
    assert "held_at_edge" not in _expand(pattern)[1][0]
    with pytest.raises(ValueError, match="shift of pad 2 is 96 ticks, and it goes from -95 to 95"):
        PJ.PatternSpec(group="A", shift={"2": 96})


@pytest.mark.parametrize("tick, shift, lands, held", [(0, -3, 0, 1), (2, -3, 0, 1), (3, -3, 0, 0), (766, 5, 766, 1), (762, 5, 764, 1), (759, 5, 764, 0), (383, 5, 388, 0)])
def test_a_shift_stops_at_the_first_tick_and_four_ticks_before_the_end(tick, shift, lands, held):
    """Nothing is carried round, and nothing is moved into the last three ticks, which are lost on the last pass of a play."""
    patterns, report = _expand({"bars": 2, "shift": {"1": shift}, "events": [{"pad": "1", "tick": tick}, {"pad": "2", "tick": tick}]})
    assert [(ev.tick, ev.pad) for ev in patterns[0].events] == [(lands, "1"), (tick, "2")]
    assert report[0].get("held_at_edge") == (held or None) and ("held_at_edge" in report[0]) == bool(held) and report[0]["shift"] == {"1": shift}


def test_every_hit_that_was_stopped_is_counted():
    pattern = {"bars": 2, "grid": {"1": "x..............."}, "shift": {"1": -1, "2": 95, "3": -4}, "events": [{"pad": "2", "step": 30}, {"pad": "2", "step": 31}, {"pad": "3", "step": 0}]}
    patterns, report = _expand(pattern)
    assert _hits(pattern) == [(0, "1", 100), (0, "3", 100), (383, "1", 100), (764, "2", 100)], "the two of pad 2 meet four ticks before the end"
    assert report[0]["held_at_edge"] == 4 and report[0]["hits"] == 4 == len(patterns[0].events)


def test_a_hit_may_be_held_for_sixteen_bars():
    assert [PJ.NoteEvent(pad="1", step=0, duration=n).duration for n in (768, 16 * 384)] == [768, 16 * 384]
    with pytest.raises(ValidationError, match="duration"):
        PJ.NoteEvent(pad="1", step=0, duration=16 * 384 + 1)
    tar, _account = _compiled({"patterns": [{"group": "A", "bars": 4, "events": [{"pad": "1", "step": 0, "duration": 768}, {"pad": "1", "step": 32, "duration": 6144}]}]}, EMPTY_PROJECT)
    assert [ev["duration"] for ev in PJ.describe(tar)["patterns"]["A01"]["events"]] == [768, 6144]


def test_an_event_beyond_the_end_is_refused_and_not_carried_round():
    spec = {"patterns": [{"group": "A", "shift": {"1": 5}, "events": [{"pad": "1", "tick": 384}]}]}
    with pytest.raises(ValueError, match="event at tick 384 is beyond the 1-bar pattern A01"):
        _compiled(spec, EMPTY_PROJECT)
    with pytest.raises(ValueError, match="beyond the 1-bar pattern A01"):
        _compiled({"patterns": [{"group": "A", "events": [{"pad": "1", "step": 14, "roll": 4, "span": 4}]}]}, EMPTY_PROJECT)


def test_copied_hits_are_not_shifted(base):
    assert _hits({"number": 2, "copy_of": 1, "shift": {"1": 3}, "events": [{"pad": "1", "tick": 200}]}, base) == [
        (0, "1", 100), (100, "1", 33), (203, "1", 100), (384, "1", 90), (480, "2", 80)]


def test_humanize_varies_grid_velocities_the_same_way_every_time():
    pattern = {"bars": 4, "grid": {"1": "9" * 16, "2": "1" * 16, "3": "x" * 16}, "events": [{"pad": "4", "step": 0, "velocity": 99}]}
    flat, varied = _hits(pattern), _hits({**pattern, "humanize": 20})
    assert varied == _hits({**pattern, "humanize": 20}) and flat == _hits({**pattern, "humanize": 0}) and [h[:2] for h in varied] == [h[:2] for h in flat]
    moved = [b[2] - a[2] for a, b in zip(flat, varied)]
    assert max(map(abs, moved)) <= 20 and len(set(moved)) > 10 and all(1 <= v <= 127 for _t, _p, v in varied)
    assert max(v for _t, p, v in varied if p == "1") == 127 and (0, "4", 99) in varied, "held at 127, and events are not touched"
    assert _hits({**pattern, "number": 2, "humanize": 20}) != varied, "another pattern varies otherwise"


# ----------------------------------------------------------------------------- rolls

def test_a_roll_is_spread_over_its_span_and_ramps():
    event = {"pad": "2", "step": 60, "roll": 4, "span": 4, "velocity": 50, "velocity_to": 118, "duration": 30, "semitones": 3}
    pattern, = _expand({"bars": 4, "events": [event]})[0]
    assert [(ev.tick, ev.velocity, ev.duration, ev.semitones) for ev in pattern.events] == [(1440, 50, 24, 3), (1464, 73, 24, 3), (1488, 95, 24, 3), (1512, 118, 30, 3)]
    assert _hits({"events": [{"pad": "2", "step": 1, "roll": 3}], "swing": 58}) == [(28, "2", 100), (36, "2", 100), (44, "2", 100)], "one step, from its late place"
    dense, = _expand({"events": [{"pad": "2", "step": 0, "roll": 5, "span": 0.5, "duration": 1}]})[0]
    assert [ev.tick for ev in dense.events] == [0, 2, 5, 7, 10] and {ev.duration for ev in dense.events} == {1}


@pytest.mark.parametrize("field", [{"velocity_to": 100}, {"span": 2}, {"span": 1.0}])
def test_what_belongs_to_a_roll_needs_one(field):
    with pytest.raises(ValidationError, match="belongs to a roll"):
        PJ.NoteEvent(pad="1", step=0, **field)


# ----------------------------------------------------------------------------- copies

def test_a_copy_of_the_slots_pattern_keeps_every_byte(base):
    tar, account = _compiled({"patterns": [{"group": "A", "number": 2, "copy_of": 1}]}, base)
    assert member_payloads(tar)["patterns/a02"] == member_payloads(base)["patterns/a01"], "raw notes, velocities, durations beyond a bar, lane values"
    assert account["groove"] == [{"pattern": "A02", "hits": 4, "copied_from": "A01", "copied": 4}]
    assert _compiled({"patterns": [{"group": "A", "number": 2, "copy_of": "a01"}]}, base)[0] == tar


def test_a_copy_is_of_what_the_spec_writes_when_it_writes_the_source(base):
    one, two, three = _expand({"number": 1, "bars": 2, "grid": {"1": "x..."}, "swing": 58}, {"number": 2, "copy_of": 3, "events": [{"pad": "2", "step": 1}]},
                              {"number": 3, "copy_of": 1, "events": [{"pad": "3", "step": 1}]}, base=base)[0]
    assert [ev.tick for ev in one.events] == [0, 384] and two.bars == three.bars == 2
    assert sorted((ev.tick, ev.pad) for ev in two.events) == [(0, "1"), (24, "2"), (24, "3"), (384, "1")]
    plain, copy = _expand({"number": 1, "events": [{"pad": "1", "step": 3, "semitones": 2}]}, {"number": 2, "copy_of": 1}, base=base)[0]
    assert plain.events[0].step == 3 and (copy.events[0].tick, copy.events[0].semitones, copy.bars) == (72, 2, 1), "a plain source stays as it is"


def test_a_pattern_that_copies_its_own_number_is_edited_in_place(base):
    patterns, report = _expand({"number": 1, "copy_of": 1, "grid": {"1": {"2": "..x."}}}, {"number": 2, "copy_of": 1}, base=base)
    assert [(ev.tick, ev.pad) for ev in sorted(patterns[0].events, key=lambda ev: ev.tick)] == [(0, "1"), (100, "1"), (480, "2"), (576, "1")]
    assert report[0] == {"pattern": "A01", "hits": 4, "from_grid": 1, "copied_from": "A01", "copied": 3, "replaced": 1}
    assert {ev.tick for ev in patterns[1].events} == {0, 100, 480, 576}, "another pattern copies the edited one"


def test_a_circle_and_a_source_that_is_nowhere_are_errors(base):
    with pytest.raises(ValueError, match="copy_of goes round in a circle: A02 -> A03 -> A02"):
        _expand({"number": 2, "copy_of": 3}, {"number": 3, "copy_of": "A02"}, base=base)
    with pytest.raises(ValueError, match="pattern A02 is a copy_of B07, but the project does not hold B07 and the spec does not write it"):
        _expand({"number": 2, "copy_of": "B07"}, base=base)
    with pytest.raises(ValueError, match="does not hold A02 .*its own number"):
        _expand({"number": 2, "copy_of": 2}, base=base)
    for wrong in ("1", "E01", "A1", 0, 100):
        with pytest.raises(ValidationError, match="copy_of"):
            PJ.PatternSpec(group="A", copy_of=wrong)


def test_a_longer_copy_repeats_and_a_shorter_one_is_cut(base):
    long, short = _expand({"number": 2, "copy_of": 1, "bars": 5}, {"number": 3, "copy_of": 1, "bars": 1}, base=base)[0]
    once = [0, 100, 384, 480]
    assert sorted(ev.tick for ev in long.events) == once + [768 + t for t in once] + [1536, 1636] and long.bars == 5
    assert {lane.parameter: [p.tick for p in lane.points] for lane in long.lanes} == {"level": [10, 778, 1546], "lowpass": [0, 400, 768, 1168, 1536]}
    assert sorted(ev.tick for ev in short.events) == [0, 100] and {lane.parameter: [p.tick for p in lane.points] for lane in short.lanes} == {"level": [10], "lowpass": [0]}


def test_a_grid_replaces_its_pad_in_its_bars_and_events_add(base):
    assert _hits({"number": 2, "copy_of": 1, "grid": {"1": {"1": "...."}}, "events": [{"pad": "2", "step": 0}]}, base) == [(0, "2", 100), (384, "1", 90), (480, "2", 80)]
    assert _ticks({"number": 2, "copy_of": 1, "grid": {"1": "..x."}}, base) == [192, 480, 576]


def test_a_lane_is_kept_unless_the_spec_names_its_parameter(base):
    lane = {"parameter": "lowpass", "points": [{"step": 2, "value": 0.5}]}
    tar, _account = _compiled({"patterns": [{"group": "A", "number": 2, "copy_of": 1, "lanes": [lane]}]}, base)
    assert [r for r in _records(tar, "A02") if r[1] == 1] == [(10, 1, 0, 0, 7, 0), (48, 1, 3, 0, 16384, 0)]


def test_a_copy_in_another_group_plays_its_own_pads_at_the_same_pitch(base):
    tar, _account = _compiled({"patterns": [{"group": "B", "number": 2, "copy_of": "A01"}, {"group": "A", "number": 2, "events": [{"pad": "1", "step": 0, "semitones": 5}]},
                                            {"group": "C", "number": 2, "copy_of": "A02"}]}, base)
    assert [r[2] for r in _records(tar, "B02") if r[1] != 1] == [51, 57, 51, 52], "twelve above group A, as the pads' roots are"
    assert [r[2] for r in _records(tar, "C02")] == [63 + 5]


# ----------------------------------------------------------------------------- together

def test_two_hits_in_one_place_become_the_louder_one(base):
    patterns, report = _expand({"number": 2, "copy_of": 1, "grid": {"2": "x..............."},
                                "events": [{"pad": "1", "step": 0, "velocity": 110}, {"pad": "1", "tick": 384, "velocity": 10}, {"pad": "2", "step": 0, "semitones": 1}]}, base=base)
    at = {(ev.tick, ev.pad, ev.semitones): ev.velocity for ev in patterns[0].events}
    assert at[0, "1", None] == 110 and at[384, "1", None] == 90 and at[0, "2", None] == at[0, "2", 1] == 100, "the pad's root is its own pitch; another pitch is another hit"
    assert report[0] == {"pattern": "A02", "hits": 6, "from_grid": 2, "from_events": 2, "copied_from": "A01", "copied": 2, "replaced": 1}


def test_the_report_has_the_keys_that_apply(base):
    everything = {"number": 2, "copy_of": 1, "grid": {"1": "x..x"}, "swing": 58, "shift": {"1": 2, "9": 5, "2": 0}, "humanize": 6, "events": [{"pad": "5", "step": 0, "roll": 3}]}
    _tar, account = _compiled({"patterns": [{"group": "A", **everything}, {"group": "A", "number": 3, "events": [{"pad": "5", "step": 0, "roll": 2}]}, {"group": "A", "number": 4}]}, base)
    assert account["groove"] == [{"pattern": "A02", "hits": 8, "from_grid": 4, "from_events": 3, "copied_from": "A01", "copied": 1, "replaced": 3, "swing_ticks": 4,
                                  "shift": {"1": 2}, "humanize": 6}, {"pattern": "A03", "hits": 2, "from_events": 2}]


def test_the_result_is_plain(base):
    (pattern, untouched), _report = _expand({"number": 2, "copy_of": 1, "grid": {"1": "xrt."}, "swing": 60, "humanize": 3, "shift": {"1": 1}, "events": [{"pad": "5", "step": 0, "roll": 3}]},
                                            {"number": 3, "events": [{"pad": "5", "step": 0}]}, base=base)
    assert pattern.model_fields_set == {"group", "number", "bars", "events", "lanes"} and all(ev.step is None and ev.roll is None and ev.tick is not None for ev in pattern.events)
    assert untouched.model_fields_set == {"group", "number", "events"}


def test_a_plain_spec_is_not_touched(base):
    spec = PJ.ProjectSpec.model_validate({"bpm": 99, "patterns": [{"group": "A", "number": 1, "bars": 2, "events": [{"pad": "1", "step": 1}, {"pad": "1", "step": 1}, {"pad": "2", "tick": 25, "semitones": 2}],
                                                                   "lanes": [{"parameter": "pan", "points": [{"step": 1, "value": 0.3}]}]}]})
    expanded, report = GR.expand(spec, base)
    assert expanded is spec and report == [] and expanded.patterns[0].events[0].step == 1
    tar, doc, account = PJ.compile_spec(spec, base, {})
    assert tar == compile_project(PJ.to_document(spec, base, {}), base_archive=base) == PJ.compile_spec(expanded, base, {})[0] and "groove" not in account
    assert _records(tar, "A01") == [(24, 1, 8, 0, 9830, 0), (24, 48, 39, 100, 24, 0), (24, 48, 39, 100, 24, 0), (25, 56, 42, 100, 24, 0)], "the same hit twice too"


def test_too_many_hits_name_the_pattern():
    with pytest.raises(ValueError, match="pattern A03 has 256 hits and 0 lane points, and a pattern holds at most 255"):
        _compiled({"patterns": [{"group": "A", "number": 3, "bars": 8, "grid": {"1": "x" * 32}}]}, EMPTY_PROJECT)


def test_concert_notes_of_a_roll_and_of_a_copy_tune_their_pads():
    pads = [{"group": g, "pad": "1", "slot": 600, "trim_end": 10} for g in "AB"]
    spec = {"pads": pads, "patterns": [{"group": "A", "events": [{"pad": "1", "step": 0, "concert": "E3", "roll": 2}]}, {"group": "B", "copy_of": "A01"}]}
    assert PJ.concert_slots(PJ.ProjectSpec.model_validate(spec))
    tar, account = _compiled(spec, make_project(scenes=1), pitch_by_slot={600: 51.8})
    assert set(account["concert_tuning"]) == {"A:1", "B:1"} and [r[2] for r in _records(tar, "A01")] == [39, 39] and [r[2] for r in _records(tar, "B01")] == [51, 51]


# ----------------------------------------------------------------------------- scenes without a song

@pytest.mark.parametrize("count, song, cursor", [(1, [1], 1), (2, [1], 2), (3, [3, 1, 2], 2), (4, [3, 1, 2], 2)])
def test_scenes_keep_the_song_and_the_cursor_that_still_make_sense(count, song, cursor):
    held = make_project(scenes=3, song=[3, 1, 2], current_scene=2)
    d = PJ.describe(_compiled({"scenes": [{"patterns": {"A": 1}}] * count}, held)[0])
    assert (d["song"], d["scene_cursor"], len(d["scenes"])) == (song, cursor, count)


def test_scenes_in_a_slot_without_any_start_at_one():
    for held in (EMPTY_PROJECT, make_project(scenes=0)):
        d = PJ.describe(_compiled({"scenes": [{"patterns": {"A": 1}}, {}]}, held)[0])
        assert (d["song"], d["scene_cursor"]) == ([1], 1)
    d = PJ.describe(_compiled({"scenes": [{}, {}], "song": [2], "current_scene": 1}, make_project(scenes=3, song=[1, 2], current_scene=2))[0])
    assert (d["song"], d["scene_cursor"]) == ([2], 1), "what the spec says goes first"


# ----------------------------------------------------------------------------- the guides, and through the tool

def test_the_guides_have_it():
    assert srv.get_guide("beats") == knowledge.BEATS and knowledge.BEATS.startswith("Making a beat move on the K.O. II.") and 'get_guide("beats")' in srv.INSTRUCTIONS
    assert "multiple of 4 ticks" not in srv.get_guide("quickstart") and 'get_guide("beats")' in srv.get_guide("quickstart")
    assert all(f"`{word}`" in srv.get_guide("project") for word in ("grid", "swing", "shift", "humanize", "roll", "copy_of"))
    quick, project, beats = (" ".join(srv.get_guide(topic).split()) for topic in ("quickstart", "project", "beats"))
    assert "`held_at_edge` in the report" in project and "around the pattern's end" not in project and "at most 16 bars" in project
    assert "Leave the last three ticks of a pattern empty." in quick and "A hit in a pattern's last three ticks is also missing" in beats
    assert "A hit on the first tick cannot go earlier" in beats and "with trim_start and trim_end. Cut on the attacks" in beats


def test_every_bar_in_the_beats_guide_is_a_bar_of_sixteenths():
    bars = re.findall(r'"([Xxogrt.1-9]{5,})"', knowledge.BEATS)
    assert len(bars) == 21 and {len(bar) for bar in bars} == {16}
    for bar in bars:
        assert _hits(_grid(bar))


def test_the_example_in_the_project_guide_compiles():
    text = knowledge.PROJECT_FORMAT
    example = json.loads(re.sub(r"//.*", "", text[text.index("{"):text.index("\n}\n") + 2]))
    tar, _doc, account = PJ.compile_spec(PJ.ProjectSpec.model_validate(example), make_project(scenes=1), {600: 1000})
    first, second = account["groove"]
    assert (first["pattern"], first["from_events"], first["swing_ticks"], first["shift"]) == ("A01", 4, 4, {"2": 2}), "the roll leads into the accent on the four"
    assert (second["pattern"], second["copied_from"], second["from_grid"], second["replaced"]) == ("A02", "A01", 5, 3) and PJ.describe(tar)["patterns"]["A02"]["bars"] == 4


def test_a_grid_written_through_the_tool_reads_back(virtual_device):
    pattern = {"group": "A", "number": 5, "bars": 2, "swing": 58, "shift": {"2": 2}, "grid": {"1": ["Xx..............", "o"], "2": "....X..........."}}
    result = srv.write_pattern(1, pattern, wait=True)
    assert result["changes"]["groove"] == [{"pattern": "A05", "hits": 5, "from_grid": 5, "swing_ticks": 4, "shift": {"2": 2}}]
    held = srv.describe_project(1, patterns=["A05"])["patterns"]["A05"]
    assert held["bars"] == 2 and [(ev["tick"], ev["pad"], ev["velocity"]) for ev in held["events"]] == [
        (0, "1", 120), (28, "1", 100), (98, "2", 120), (384, "1", 70), (482, "2", 120)]
    srv.write_pattern(1, {"group": "A", "number": 6, "copy_of": 5, "grid": {"1": {"2": "x..."}}}, wait=True)
    assert [ev["velocity"] for ev in srv.describe_project(1, patterns=["A06"])["patterns"]["A06"]["events"]] == [120, 100, 120, 100, 120]


def test_a_copy_through_a_client_takes_the_length_of_its_source(virtual_device):
    """`bars` left out has to be told from `bars` 1 after the call has gone through JSON and the tool's own validation."""
    srv.write_pattern(1, {"group": "A", "number": 5, "bars": 3, "grid": {"1": "x"}}, wait=True)

    async def go():
        async with Client(srv._server) as c:
            return await c.call_tool("write_pattern", {"project": 1, "pattern": {"group": "A", "number": 6, "copy_of": "A05", "grid": {"2": {"3": "x"}}}, "wait": True})
    result = anyio.run(go)
    assert not result.is_error and '"groove"' in result.content[0].text
    held = srv.describe_project(1, patterns=["A06"])["patterns"]["A06"]
    assert held["bars"] == 3 and [(ev["tick"], ev["pad"]) for ev in held["events"]] == [(0, "1"), (384, "1"), (768, "1"), (768, "2")]
