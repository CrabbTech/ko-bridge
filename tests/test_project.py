"""Project writes on the scratch slot: describe, write a pattern with a fader lane, read back, restore the checkpoint."""
import pytest

from ko_bridge import server as srv
from ko_bridge.ep133 import EP133
from ko_bridge.project import describe

pytestmark = pytest.mark.device


@pytest.fixture(scope="module")
def before(scratch):
    """The scratch slot's archive once it is the active project, with a file for every pad, so that a restore can be compared byte for
    byte. Afterwards the project that was active is active again and the slot is exactly what it was before the module."""
    ep = EP133(lock_owner="ko-bridge tests")
    active_before = ep.active_project()["project"]
    _path, original, _s = ep.checkpoint(scratch, "before-tests")
    ep.select_project(scratch)
    yield ep.read_project(scratch)[0]
    if active_before and active_before != scratch:
        ep.select_project(active_before)
    ep.write_project(scratch, original, "after-tests", exact=True)


def test_describe_scratch(scratch, before):
    desc = srv.describe_project(scratch)
    assert desc["project"] == scratch and desc["bytes"] == len(before)
    assert "pads" in desc and "patterns" in desc


def test_write_pattern_and_restore(scratch, before):
    pattern = {"group": "C", "number": 2, "bars": 2,
               "events": [{"pad": ".", "step": 0, "velocity": 120}, {"pad": "0", "step": 4}, {"pad": ".", "step": 8}, {"pad": "0", "step": 12, "velocity": 80},
                          {"pad": ".", "step": 16}, {"pad": "0", "step": 20}, {"pad": ".", "step": 24}, {"pad": "0", "step": 28}],
               "lanes": [{"parameter": "highpass", "points": [{"step": 0, "value": 0.0}, {"step": 16, "value": 0.6}]}]}
    try:
        r = srv.write_pattern(scratch, pattern, bpm=110, wait=True)
        assert r["identical"] is True and r["project"] == scratch
        old, after = describe(before), srv.describe_project(scratch, patterns=["C02"])
        assert after["bpm"] == 110.0 and after["scenes"][0]["patterns"]["C"] == 2 and "C02" in [p["pattern"] for p in r["changes"].get("patterns", [])]
        if old.get("scenes"):
            assert after["scenes"][1:] == old["scenes"][1:] and (after["song"], after["scene_cursor"]) == (old["song"], old["scene_cursor"])
        c02 = after["patterns"]["C02"]
        assert len(c02["events"]) == 8 and c02["lanes"]["highpass"][1]["value"] == pytest.approx(0.6, abs=1e-3)
        assert c02["events"][0]["pad"] == "."
        cps = srv.list_checkpoints(scratch)
        assert cps and cps[-1]["label"].startswith("before-C02")
        restored = srv.restore_checkpoint(scratch)
        assert restored["changed"] is True and restored["restored"]["label"].startswith("before-C02")
        assert restored["identical"] is True and restored["active_project"] == scratch == EP133().active_project()["project"]
        assert EP133().read_project(scratch)[0] == before, "byte for byte the saved archive, also after the switch back"
        assert srv.restore_checkpoint(scratch)["changed"] is False, "asking again stays there"
    finally:
        ep = EP133(lock_owner="ko-bridge tests")
        if ep.read_project(scratch)[0] != before:
            ep.write_project(scratch, before, "after-failed-test", exact=True)


def test_write_refuses_empty_sound_slot(scratch, before):
    lib = srv.list_sounds(refresh=False)
    free = lib["free_slots_600_plus"][-1]
    with pytest.raises(Exception, match="empty on the device"):
        srv.assign_pads(scratch, [{"group": "D", "pad": "9", "slot": free}], wait=True)
