"""The timing helpers on hand-counted ticks: a beat is 96 ticks, a 16th step 24, and one pulse of the MIDI clock 4."""
import pytest

from ko_bridge import groove as GR
from ko_bridge.project import LanePoint, NoteEvent


def _hits(*steps: float) -> list[NoteEvent]:
    return [NoteEvent(pad="1", step=s, velocity=100) for s in steps]


@pytest.mark.parametrize("swing, late", [(0.50, 0), (0.58, 4), (0.66, 8)])
def test_swing_plays_every_second_16th_late_and_leaves_the_others_on_the_grid(swing, late):
    out = GR.apply_mpc_swing(_hits(0, 1, 2, 3, 4, 15), swing=swing, bars=1)
    assert [e.tick for e in out] == [0, 24 + late, 48, 72 + late, 96, 360 + late], "later, never earlier, and only steps 1, 3, 15"
    assert [e.velocity for e in out] == [100, 92, 100, 92, 100, 92], "the late ones are 8 % softer"
    assert GR.swing_offset_ticks(swing) == late


def test_a_swung_hit_stays_inside_the_pattern():
    assert [e.tick for e in GR.apply_mpc_swing(_hits(15), swing=0.75, bars=1)] == [372], "12 ticks late, in a bar of 384"


def _points(*points: tuple[int, float]) -> list[LanePoint]:
    return [LanePoint(tick=t, value=v) for t, v in points]


@pytest.mark.parametrize("asked, lead", [({}, 12), ({"lead_steps": 1.0}, 24), ({"bpm": 125}, 24), ({"bpm": 62.5}, 12), ({"bpm": 125, "lead_ms": 200}, 40)])
def test_a_jump_of_the_fader_is_placed_ahead_of_its_beat(asked, lead):
    """At 125 BPM a beat of 96 ticks lasts 480 ms, so the 120 ms the fader needs are 24 ticks."""
    out = GR.compensate_fader_slew(_points((0, 1.0), (384, 0.2), (768, 0.25)), bars=4, **asked)
    assert [(p.tick, p.value) for p in out] == [(0, 1.0), (384 - lead, 0.2), (768, 0.25)], "only the jump moves: the start and the small step stay"


def test_points_faster_than_the_fader_are_dropped():
    out = GR.compensate_fader_slew(_points((0, 0.5), (6, 0.6), (12, 0.5), (24, 0.6)), bars=1)
    assert [(p.tick, p.value) for p in out] == [(0, 0.5), (24, 0.6)]
