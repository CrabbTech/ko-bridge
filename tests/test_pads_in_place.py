"""Changing named fields of a pad and leaving the rest of its record as it is, and from a take to a pad in one call: on the virtual
device, checked on the bytes of the pad records."""
import struct

import numpy as np
import pytest
import soundfile as sf
from epsysex.tar import member_payloads, patch_member_in_place
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import config as C
from ko_bridge import library as L
from ko_bridge import project as PJ
from ko_bridge import server as srv

from .virtual_ep133 import make_project, noise, tone

MEMBER = "pads/a/p07"                       # pad A 1
A1 = {"group": "A", "pad": "1"}
PLAIN = {"slot": 1, "trimStart": 100, "trimEnd": 2000, "sampleBpm": 93.7, "amplitude": 80, "pitch": 3, "pitchFraction": 20, "pan": -5, "attack": 7, "release": 90,
         "timeMode": 1, "chokeGroup": 1, "playMode": 1, "rootNote": 50, "midiChannel": 4}


@pytest.fixture
def record(virtual_device) -> bytes:
    """Project 1 with a pad A 1 that has nothing at its default, and byte 25, which the bridge does not know, set."""
    tar = make_project(scenes=1, pads={("A", 7): PLAIN})
    out = bytearray(member_payloads(tar)[MEMBER])
    out[25] = 0x5A
    virtual_device.projects[1] = patch_member_in_place(tar, MEMBER, bytes(out))
    return bytes(out)


def held(device, member: str = MEMBER, project: int = 1) -> bytes:
    return member_payloads(device.projects[project])[member]


def differing(a: bytes, b: bytes) -> list[int]:
    assert len(a) == len(b) == 27
    return [i for i in range(27) if a[i] != b[i]]


# ----------------------------------------------------------------------------- assign_pads(keep_unset=True)

@pytest.mark.parametrize("field, value, at, before", [
    ("amplitude", 120, [16], 80), ("pan", 4, [18], -5), ("attack", 9, [19], 7), ("release", 255, [20], 90), ("time_mode", "off", [21], "bpm"), ("choke", False, [22], True),
    ("play_mode", "legato", [23], "key"), ("root_note", 61, [24], 50), ("midi_channel", 0, [3], 4), ("pitch", 5, [17], 3), ("cents", 45, [26], 20), ("trim_start", 300, [4, 5], 100),
    ("trim_end", 2001, [8], 2000), ("sample_bpm", 120.0, [12, 13, 14, 15], 93.7),
])
def test_one_field_is_changed_and_no_other_byte(virtual_device, record, field, value, at, before):
    others = member_payloads(virtual_device.projects[1])
    r = srv.assign_pads(1, [{**A1, field: value}], keep_unset=True, wait=True)
    now = held(virtual_device)
    assert set(differing(record, now)) <= set(at) and differing(record, now) and now[25] == 0x5A
    assert r["changes"]["pad_fields"] == {"A:1": {field: {"before": before, "after": value}}} and r["changes"]["pads"] == ["A:1"]
    assert {n for n, p in member_payloads(virtual_device.projects[1]).items() if p != others[n]} == {MEMBER}
    assert ("list_sounds" in virtual_device.names()) is field.startswith("trim"), "the sound is looked up only when it matters"


def test_the_same_values_again_change_nothing(virtual_device, record):
    r = srv.assign_pads(1, [{**A1, "slot": 1, "amplitude": 80}], keep_unset=True, wait=True)
    assert held(virtual_device) == record and r["changes"]["pad_fields"] == {"A:1": {}} and "pads" not in r["changes"]


def test_a_tuning_given_in_part_is_changed_in_that_part(virtual_device, record):
    r = srv.assign_pads(1, [{**A1, "cents": -30}], keep_unset=True, wait=True)
    assert differing(record, held(virtual_device)) == [17, 26] and struct.unpack_from("<bxxxxxxxxB", held(virtual_device), 17) == (2, 70)
    assert r["changes"]["pad_fields"]["A:1"] == {"cents": {"before": 20, "after": -30}}, "three semitones less 30 cents, stored as two and 70"
    srv.assign_pads(1, [{**A1, "pitch": 0}], keep_unset=True, wait=True)
    assert struct.unpack_from("<bxxxxxxxxB", held(virtual_device), 17) == (-1, 70)


def test_another_slot_does_not_keep_the_trim_of_the_old_one(virtual_device, record):
    r = srv.assign_pads(1, [{**A1, "slot": 600}], keep_unset=True, wait=True)
    frames = virtual_device.sounds[600].frames
    assert r["changes"]["pad_fields"]["A:1"] == {"slot": {"before": 1, "after": 600}, "trim_start": {"before": 100, "after": 0}, "trim_end": {"before": 2000, "after": frames}}
    assert held(virtual_device)[12:] == record[12:]
    srv.assign_pads(1, [{**A1, "slot": 1, "trim_start": 50}], keep_unset=True, wait=True)
    assert struct.unpack_from("<HxII", held(virtual_device), 1) == (1, 50, virtual_device.sounds[1].frames - 50)


def test_a_trim_that_does_not_fit_with_the_one_that_is_kept_is_refused(virtual_device, record):
    with pytest.raises(ToolError, match="trim_start 9000 .* exceeds slot 1's 9375 frames"):
        srv.assign_pads(1, [{**A1, "trim_start": 9000}], keep_unset=True, wait=True)
    srv.assign_pads(1, [{**A1, "trim_start": 9000, "trim_end": None}], keep_unset=True, wait=True)
    assert struct.unpack_from("<II", held(virtual_device), 4) == (9000, 375)


def test_a_pad_without_a_sound_gets_the_defaults(virtual_device, record):
    r = srv.assign_pads(1, [{"group": "B", "pad": "5", "slot": 600, "release": 40}, {**A1, "pan": 0}], keep_unset=True, wait=True)
    mixed, field = held(virtual_device, "pads/b/p05"), r["changes"]["pad_fields"]["B:5"]
    assert field == {"slot": {"before": 0, "after": 600}, "trim_end": {"before": 0, "after": virtual_device.sounds[600].frames}, "release": {"before": 255, "after": 40}}
    assert differing(record, held(virtual_device)) == [18]
    srv.assign_pads(9, [{"group": "B", "pad": "5", "slot": 600, "release": 40}], wait=True)
    assert held(virtual_device, "pads/b/p05", 9) == mixed, "as without keep_unset, in a slot that has no pad file at all"
    for project in (1, 5):
        with pytest.raises(ToolError, match="pad C 9 has no sound yet: give its slot"):
            srv.assign_pads(project, [{"group": "C", "pad": "9", "release": 3}], keep_unset=True, wait=True)


def test_what_keep_unset_refuses(virtual_device, record):
    with pytest.raises(ToolError, match="pad A 1 is listed twice"):
        srv.assign_pads(1, [{**A1, "pan": 1}, {**A1, "attack": 1}], keep_unset=True, wait=True)
    with pytest.raises(ToolError, match=r"sound slots \[777\] are empty"):
        srv.assign_pads(1, [{**A1, "slot": 777}], keep_unset=True, wait=True)
    assert virtual_device.calls("write_project_archive") == []
    srv.assign_pads(1, [{**A1, "slot": 0}], keep_unset=True, wait=True)
    assert "A:1" not in PJ.describe(virtual_device.projects[1])["pads"]


def test_without_keep_unset_the_record_is_written_whole_and_needs_a_slot(virtual_device, record):
    with pytest.raises(ToolError, match=r"(?s)slot\s+Field required"):
        srv.assign_pads(1, [{**A1, "amplitude": 50}], wait=True)
    assert virtual_device.operations == []
    r = srv.assign_pads(1, [{**A1, "slot": 1, "amplitude": 50}], wait=True)
    d = PJ.describe(virtual_device.projects[1])["pads"]["A:1"]
    assert (d["amplitude"], d["release"], d["pan"], d["cents"], d["root_note"], d["trim_start"], d["trim_end"]) == (50, 255, 0, 0, 39, 0, 9375) and held(virtual_device)[25] == 0
    assert r["changes"]["pad_fields"]["A:1"]["release"] == {"before": 90, "after": 255}


# ----------------------------------------------------------------------------- load_sound: from a take to a pad

@pytest.fixture
def take(isolated) -> str:
    """A take of 50 s in stereo, a different tone in each second."""
    x = np.concatenate([tone(200 + 10 * i, 1.0, 48000) for i in range(50)])
    wav = C.file_path("takes", "pattern-1.wav")
    sf.write(wav, np.stack([x, 0.5 * x], axis=1), 48000, subtype="PCM_16")
    C.write_json(C.file_path("takes", "pattern-1.json"), {"take_id": "pattern-1", "wav": wav, "kind": "pattern"})
    return "pattern-1"


def test_a_stretch_of_a_take_goes_to_a_slot_and_a_pad(virtual_device, take, record):
    r = srv.load_sound(take, start_s=3.0, seconds=0.5, name="bell", assign={"project": 1, **A1}, wait=True)
    sound = virtual_device.sounds[r["slot"]]
    assert r["slot"] == 602 and r["identical"] and sound.frames == round(0.5 * 46875) and sound.metadata["name"] == "bell"
    x = np.frombuffer(sound.pcm, dtype="<i2")
    assert np.argmax(np.abs(np.fft.rfft(x))) / 0.5 == pytest.approx(230, abs=2), "the fourth second"
    kept = L.Library().get(L.Library().get(602)["source"]["record"])
    assert kept["slot"] is None and kept["source"]["origin"] == "take pattern-1" and kept["source"]["stretch"] == {"start_s": 3.0, "seconds": 0.5} and kept["channels"] == 2
    now = held(virtual_device)
    assert struct.unpack_from("<HxII", now, 1) == (602, 0, sound.frames) and now[3] == record[3] and now[12:] == record[12:], "all but slot and trim stays"
    assert r["assigned"]["project"] == 1 and r["assigned"]["changes"]["pad_fields"]["A:1"]["trim_start"] == {"before": 100, "after": 0}
    assert "the pad had slot 1: its trim belonged to that sound and is now the whole new one, everything else on the pad stayed" == r["assigned"]["pad_note"]
    assert "pad_hint" not in r and virtual_device.active == 1


def test_a_pad_whose_slot_gets_another_sound_loses_the_old_trim_too(virtual_device, take, record):
    r = srv.load_sound(take, slot=1, seconds=1.0, acknowledge_overwrite="OVERWRITE SOUND 1", assign={"project": 1, **A1}, wait=True)
    now = held(virtual_device)
    assert struct.unpack_from("<HxII", now, 1) == (1, 0, 46875) and now[12:] == record[12:] and r["replaced"] and "had slot 1" in r["assigned"]["pad_note"]


def test_a_new_pad_gets_the_defaults(virtual_device, take):
    r = srv.load_sound(take, start_s=49.0, assign={"project": 9, "group": "D", "pad": "enter"}, wait=True)
    d = PJ.describe(virtual_device.projects[9])["pads"]["D:enter"]
    assert (d["slot"], d["trim_end"], d["root_note"], d["release"], d["amplitude"]) == (602, 46875, 74, 255, 100) and "had no sound" in r["assigned"]["pad_note"]


def test_the_length_is_checked_before_anything_is_sent_or_kept(virtual_device, take):
    assign = {"project": 1, **A1}
    for args, said in (({}, "50.0 s is over the device limit of 40 s for mono samples; choose a stretch"), ({"mono": False, "seconds": 20.5}, "20.5 s is over .* 20 s for stereo"),
                       ({"start_s": 50.0}, "beyond the end of pattern-1"), ({"start_s": 9.5}, "40.5 s is over")):
        with pytest.raises(ToolError, match=said):
            srv.load_sound(take, assign=assign, wait=True, **args)
    assert virtual_device.operations == [] and L.Library().records == {}
    assert srv.load_sound(take, start_s=10.0, wait=True)["seconds"] == 40.0
    r = srv.load_sound(take, seconds=20.0, mono=False, wait=True)
    assert (r["seconds"], r["channels"]) == (20.0, 2)


def test_a_file_and_a_library_sound_can_be_loaded_whole_or_in_part(virtual_device, tmp_path):
    path = str(tmp_path / "field recording.wav")
    sf.write(path, noise(2.0, decay=5.0), 46875, subtype="PCM_16")
    whole = srv.load_sound(path, wait=True)
    assert whole["frames"] == 93750 and virtual_device.sounds[602].metadata["name"] == "field recording" and "pad_hint" in whole
    rid = L.Library().get(602)["source"]["record"]
    assert L.Library().get(rid)["source"]["original"] == path
    part = srv.load_sound(rid, start_s=0.5, seconds=0.25, wait=True)
    assert virtual_device.sounds[part["slot"]].pcm == virtual_device.sounds[602].pcm[2 * 23438: 2 * (23438 + 11719)]
    assert srv.load_sound(L.Library().get(rid)["source"]["path"], wait=True)["slot"] == 604 and len([r for r in L.Library().records.values() if r["slot"] is None]) == 2
    for start, seconds in ((0.0, None), (0.1, 0.05)):
        assert srv.load_sound("602", start_s=start, seconds=seconds, wait=True)["identical"], "what only a slot has, too"
    with pytest.raises(ToolError, match="is a device slot already"):
        srv.load_sound("602", wait=True)
    for unknown in ("no such sound", str(tmp_path / "missing.wav")):
        with pytest.raises(ToolError, match="no library record .* nor a take or an audio file"):
            srv.load_sound(unknown, wait=True)


def test_an_assignment_that_fails_says_where_the_sound_is(virtual_device, take, record):
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="read back differently.*The sound itself is uploaded, in slot 602"):
        srv.load_sound(take, seconds=1.0, assign={"project": 1, **A1}, wait=True)
    assert held(virtual_device) == record and 602 in virtual_device.sounds
