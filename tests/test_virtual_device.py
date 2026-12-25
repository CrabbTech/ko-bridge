"""The software EP-133 itself: it answers like epsysex's client, keeps the device's observed rules, and takes faults."""
import inspect
import re
import struct
import threading
import zlib
from pathlib import Path

import pytest
from epsysex.devicelock import DeviceLockError
from epsysex.fileclient import FileClient
from epsysex.sysex import DebugFrameError, EPSysExError, StatusRejectionError
from epsysex.tar import iter_members, member_payloads, patch_member_in_place

import ko_bridge
from ko_bridge.project import describe

from .virtual_ep133 import (ALL_PADS, EMPTY_PROJECT, VirtualEP133, VirtualFileClient, base_pad_payload, build_archive, in_device_order, make_project, noise,
                            over_active, pcm16, sparse, tone)


@pytest.fixture
def device() -> VirtualEP133:
    return VirtualEP133.seeded()


@pytest.fixture
def client(device):
    return device.client_class()(port_hint="EP-133", lock_timeout=0.05)


def _public(cls) -> dict:
    return {name: f for name, f in inspect.getmembers(cls, inspect.isfunction) if not name.startswith("_") or name == "__init__"}


def test_every_method_has_the_signature_of_the_real_client():
    real, virtual = _public(FileClient), _public(VirtualFileClient)
    assert set(virtual) <= set(real), "nothing the real client does not have"

    def parameters(f):
        return [(p.name, p.kind, p.default) for p in inspect.signature(f).parameters.values()]
    assert {n: parameters(f) for n, f in virtual.items()} == {n: parameters(real[n]) for n in virtual}


def test_it_has_every_method_the_bridge_calls():
    called = set()
    for path in Path(ko_bridge.__file__).parent.glob("*.py"):
        called |= set(re.findall(r"\bclient\.(\w+)\(", path.read_text())) & set(_public(FileClient))
    assert len(called) >= 10 and called <= set(_public(VirtualFileClient))


# ----------------------------------------------------------------------------- rules

def test_a_project_reads_back_as_written_and_the_client_names_it(client, device):
    tar = make_project(scenes=2, song=[2, 1], bpm=97.0)
    assert client.write_project_archive(9, tar) is None
    data, meta = client.read_project_archive(9)
    assert data == tar and meta == {"fid": 11000, "flags": 6, "byteSize": len(tar), "name": "09", "project": 9}
    assert device.names() == ["write_project_archive", "read_project_archive"] and device.operations[0].args == {"project": 9, "data": tar}
    assert len(EMPTY_PROJECT) == 4096 and device.projects[6] == EMPTY_PROJECT and describe(EMPTY_PROJECT)["members"] == 6


def test_the_eight_writes_that_were_measured(client, device):
    """The first table in the header, row by row, with archives of the same number of files."""
    full = make_project(scenes=[[1, 1, 1, 1]], bpm=97.0)
    full = sparse(full, *(ALL_PADS | {"patterns/a01", "scenes", "settings", "fx_settings"}))
    full = patch_member_in_place(full, "scenes", bytes(712))                      # no scene, so none names a pattern it lacks
    few = sparse(make_project(scenes=[[1, 1, 1, 1]], bpm=120.0), "pads/a/p01", "patterns/a01", "patterns/b01", "settings", "fx_settings")
    few = in_device_order(build_archive([{"name": n, "payload": p} for n, p in {**member_payloads(few), "scenes": bytes(712)}.items()]))
    more = make_project(scenes=[[1, 1, 1, 1], [2, 2, 1, 1]])
    sizes = [len(member_payloads(tar)) for tar in (full, few, more)]
    assert sizes == [52, 6, 57]
    device.projects[8], device.active = more, 9
    for active, archive, files, identical in [(False, full, 52, True), (False, few, 6, True), (False, EMPTY_PROJECT, 0, True), (False, few, 6, True),
                                              (True, EMPTY_PROJECT, 48, False), (True, full, 52, True), (True, few, 53, False), (False, EMPTY_PROJECT, 0, True)]:
        if active != (device.active == 8):
            client.reload_project(8 if active else 9, cycle=False)
            assert not active or len(member_payloads(client.read_project_archive(8)[0])) == 53, "a slot of 6 files after it was selected"
        client.write_project_archive(8, archive)
        back = client.read_project_archive(8)[0]
        assert (len(member_payloads(back)), back == archive) == (files, identical)


def test_an_archive_reads_back_in_the_order_of_its_names(client, device):
    """The order seen on 2026-12-24, with the members that were sent then."""
    directories = [{"name": n, "type": "5"} for n in ("pads", "pads/a", "pads/b", "pads/c", "pads/d", "patterns")]
    files = [{"name": "pads/a/p10", "payload": bytes(base_pad_payload())}, {"name": "settings", "payload": bytes(224)}, {"name": "fx_settings", "payload": bytes(160)}]
    sent = build_archive(directories[:2] + files[:1] + directories[2:] + files[1:])
    client.write_project_archive(8, sent)
    back = client.read_project_archive(8)[0]
    assert [m[0] for m in iter_members(back)] == ["fx_settings", "pads", "pads/a", "pads/a/p10", "pads/b", "pads/c", "pads/d", "patterns", "settings"]
    assert back != sent and len(back) == len(sent) == 7168 and member_payloads(back) == member_payloads(sent)
    device.active = 8
    client.write_project_archive(8, sent)
    names = [m[0] for m in iter_members(client.read_project_archive(8)[0])]
    assert names == sorted(names) and ALL_PADS < set(names), "the active project too"


def test_the_trial_with_the_names_read_back(client, device):
    """The second table in the header: patterns are replaced in the active project too, and its pads are always 48."""
    def named(*patterns):
        tar = make_project(scenes=[[1, 1, 1, 1]], patterns={"A02": {}, "A03": {}}, bpm=None, fx=False)
        return sparse(tar, "pads/a/p01", "scenes", *(f"patterns/{p}" for p in patterns))
    four, six = named("a01", "b01", "c01", "d01"), named("a01", "a02", "a03", "b01", "c01", "d01")
    device.active = 9

    def read():
        return client.read_project_archive(8)[0]

    def patterns():
        files = set(member_payloads(read()))
        assert files >= ALL_PADS | {"scenes"}
        return {name[9:] for name in files - ALL_PADS - {"scenes"}}
    client.write_project_archive(8, six)                                                              # A
    assert read() == six
    client.reload_project(8, cycle=False)
    assert patterns() == {"a01", "a02", "a03", "b01", "c01", "d01"}
    client.write_project_archive(8, four)                                                             # B
    held = read()
    assert patterns() == {"a01", "b01", "c01", "d01"} and held != four
    client.write_project_archive(8, six)                                                              # C
    assert patterns() == {"a01", "a02", "a03", "b01", "c01", "d01"}
    client.write_project_archive(8, held)                                                             # D
    assert read() == held
    client.reload_project(9, cycle=False)
    client.write_project_archive(8, EMPTY_PROJECT)                                                    # E
    assert read() == EMPTY_PROJECT


def test_the_active_project_keeps_the_pads_an_archive_lacks(client, device):
    big, few = make_project(scenes=3, pads={("B", 3): {"slot": 1, "trimEnd": 100}}), sparse(make_project(scenes=1), "pads/a/p01", "patterns/b07", "patterns/a01")
    device.projects[9], device.active = big, 9
    client.write_project_archive(9, few)
    files = member_payloads(client.read_project_archive(9)[0])
    assert set(files) == ALL_PADS | {"patterns/a01"} and files["pads/b/p03"] == member_payloads(big)["pads/b/p03"]
    assert list(files) == sorted(files), "pads before patterns, each by name"
    assert over_active(big[: len(big) // 2], big) == big == over_active(EMPTY_PROJECT, big), "what was cut short is replaced"


def test_selecting_a_project_writes_out_its_pads(client, device):
    device.projects[9] = few = sparse(make_project(scenes=1, pads={("B", 3): {"slot": 1, "trimEnd": 100}}), "pads/b/p03", "patterns/a01")
    client.reload_project(9, cycle=False)
    files = member_payloads(client.read_project_archive(9)[0])
    assert set(files) == ALL_PADS | {"patterns/a01"} and files["pads/b/p03"] == member_payloads(few)["pads/b/p03"] != bytes(base_pad_payload()) == files["pads/a/p01"]
    held = device.projects[9]
    client.reload_project(9)
    assert device.projects[9] == held and set(member_payloads(device.projects[1])) >= ALL_PADS, "once is enough"
    device.projects[8] = held[: len(held) // 2]
    client.reload_project(8, cycle=False)
    assert device.projects[8] == held[: len(held) // 2], "a part of an archive is left as it is"


def test_reload_activates_directly_or_by_way_of_another_project(client, device):
    assert client.get_metadata(2000, key="active") == {"active": 4000}
    assert client.reload_project(9, cycle=False) == {"activeProjectFid": 11000, "activeGroupFid": None, "activePadFid": None, "cycledProjectFid": None}
    assert device.active == 9 and device.activations == [9] and client.get_metadata(2000, key="active") == {"active": 11000}
    assert client.reload_project(9) == {"activeProjectFid": 11000, "activeGroupFid": 11200, "activePadFid": 11206, "cycledProjectFid": 3000}
    assert device.activations == [9, 1, 9]


def test_a_sound_gets_the_devices_own_fields_beside_the_clients(client, device):
    pcm = pcm16(tone(440, 0.1, rate=26250))
    assert client.upload_sound(700, pcm, name="sixteen letters!", samplerate=26250) == {
        "slot": 700, "fid": 700, "bytes": len(pcm), "nodeName": "700.pcm",
        "metadata": {"samplerate": 26250, "channels": 1, "format": "s16", "name": "sixteen letters!"}}
    assert client.read_sound(700) == (pcm, {"fid": 700, "flags": 5, "byteSize": len(pcm), "name": "700.pcm", "slot": 700})
    assert client.stat(700) == {"fid": 700, "parent": 1000, "flags": 5, "byteSize": len(pcm), "name": "700.pcm"}
    md = client.get_sample_metadata(700)
    assert (md["name"], md["samplerate"], md["crc"], md["sample.end"], md["envelope.release"]) == ("sixteen letters!", 26250, zlib.crc32(pcm), 2625, 255)
    assert len(md) == 19 and client.get_sample_metadata(700, key="name") == {"name": "sixteen letters!"}
    assert {"id": 700, "flags": 5, "size": len(pcm), "name": "700.pcm"} in client.list_sounds()
    client.audition_sound(700)
    client.delete_sound(700)
    assert 700 not in {n["id"] for n in client.list_sounds()}


def test_a_long_name_is_rejected_after_the_pcm_has_landed(client, device):
    pcm = pcm16(noise(0.1))
    with pytest.raises(StatusRejectionError, match="invalid length") as ex:
        client.upload_sound(644, pcm, name="reverse_crash_1_bar")
    assert ex.value.status == 1 and device.sounds[644].pcm == pcm
    assert "name" not in client.get_sample_metadata(644) and client.stat(644)["name"] == "644.pcm"


@pytest.mark.parametrize("call", ["read_sound", "stat", "get_sample_metadata", "audition_sound", "delete_sound"])
def test_an_empty_sound_slot_is_a_clean_rejection(client, device, call):
    with pytest.raises(StatusRejectionError):
        getattr(client, call)(999)
    assert client.list_sounds() and device.debug_loop is None, "the device goes on as before"
    if call != "stat":                                   # STAT takes any node, the sound methods check the slot first
        with pytest.raises(EPSysExError, match="out of range"):
            getattr(client, call)(1000)


@pytest.mark.parametrize("start, length, kept", [(9000, 375, True), (9000, 376, False), (0, 9375, True), (9375, 1, False)])
def test_a_pad_reaching_past_its_sample_is_reset_to_the_whole_sample(client, device, start, length, kept):
    assert device.sounds[1].frames == 9375
    tar = make_project(scenes=1, pads={("A", 7): {"slot": 1, "trimStart": start, "trimEnd": length}, ("B", 3): {"slot": 999, "trimStart": 5, "trimEnd": 10}})
    client.write_project_archive(9, tar)
    back = client.read_project_archive(9)[0]
    assert (back == tar) is kept
    pads = describe(back)["pads"]
    assert (pads["A:1"]["trim_start"], pads["A:1"]["trim_end"]) == ((start, length) if kept else (0, 9375))
    assert (pads["B:9"]["trim_start"], pads["B:9"]["trim_end"]) == (5, 10)


def _scene_with(tar: bytes, refs: bytes) -> bytes:
    scenes = member_payloads(tar)["scenes"]
    return patch_member_in_place(tar, "scenes", scenes[:7] + refs + scenes[11:])


@pytest.mark.parametrize("break_it, text", [
    (lambda tar: _scene_with(tar, bytes([1, 0, 1, 1])), "err pattern 187"),
    (lambda tar: _scene_with(tar, bytes([1, 1, 1, 7])), "err pattern 187"),
    (lambda tar: patch_member_in_place(tar, "patterns/a01", b"\x01" + member_payloads(tar)["patterns/a01"][1:]), "err pattern 71"),
], ids=["zero reference", "missing pattern", "pattern header"])
def test_a_broken_scene_or_pattern_is_a_debug_loop_until_power_cycled(client, device, break_it, text):
    client.write_project_archive(9, break_it(make_project(scenes=1)))
    for call in (client.list_sounds, lambda: client.read_project_archive(1), lambda: client.write_project_archive(9, EMPTY_PROJECT),
                 lambda: client.delete_sound(600)):
        with pytest.raises(DebugFrameError, match=text):
            call()
    broken = device.projects[9]
    assert 600 in device.sounds and broken != EMPTY_PROJECT, "nothing gets through"
    device.power_cycle()
    client.write_project_archive(9, EMPTY_PROJECT)
    assert client.read_project_archive(9)[0] == EMPTY_PROJECT, "the slot is not active, so the broken file is gone"
    device.projects[9], device.active = broken, 9
    client.write_project_archive(9, sparse(make_project(scenes=1), "settings"))
    assert device.debug_loop is None and "patterns/a01" not in member_payloads(device.projects[9]), "nor does the active project keep it"
    client.write_project_archive(9, make_project(scenes=1))
    assert client.read_project_archive(9)[0] == make_project(scenes=1), "good files over the broken ones do"


# ----------------------------------------------------------------------------- faults

def test_a_call_can_be_made_to_fail_now_or_later(client, device):
    device.fail_next("read_sound", EPSysExError("gone"), after=1)
    assert client.read_sound(1)
    with pytest.raises(EPSysExError, match="gone"):
        client.read_sound(1)
    assert client.read_sound(1) and device.names() == ["read_sound"] * 3


def test_a_readback_can_be_made_to_differ_once(client, device):
    tar = make_project(scenes=1)
    device.alter_readback(project=9)
    assert client.read_project_archive(9)[0] == EMPTY_PROJECT, "a read before the write is untouched"
    client.write_project_archive(9, tar)
    assert client.read_project_archive(9)[0] != tar and client.read_project_archive(9)[0] == tar == device.projects[9]
    device.alter_readback(sound=700, change=lambda data: data[:-2])
    client.upload_sound(700, b"\1\2\3\4", name="x")
    assert client.read_sound(700)[0] == b"\1\2" and client.read_sound(700)[0] == b"\1\2\3\4"


def test_a_write_can_be_interrupted_part_way(client, device):
    tar, pcm = make_project(scenes=1), pcm16(tone(440))
    device.interrupt_next("write_project_archive", keep=0.25)
    with pytest.raises(EPSysExError, match="timed out"):
        client.write_project_archive(9, tar)
    assert device.projects[9] == tar[: len(tar) // 4]
    device.interrupt_next("upload_sound", error=OSError("cable"))
    with pytest.raises(OSError, match="cable"):
        client.upload_sound(700, pcm, name="half")
    assert device.sounds[700].pcm == pcm[: len(pcm) // 4 * 2] and "name" not in device.sounds[700].metadata
    client.write_project_archive(9, tar)
    assert client.read_project_archive(9)[0] == tar, "one interruption, then it works again"


def test_the_device_can_be_held_busy(client, device):
    device.lock_for("another tool")
    with pytest.raises(DeviceLockError, match="another tool"):
        client.list_sounds()
    assert device.operations == []
    device.lock_for(None)
    hold = device.hold("list_sounds")
    first = threading.Thread(target=client.list_sounds)
    first.start()
    assert hold.reached.wait(5)
    with pytest.raises(DeviceLockError, match="busy"):
        client.stat(1)
    hold.release()
    first.join(5)
    assert not first.is_alive() and client.stat(1)["byteSize"] == 18750


def test_seed_archives_decode_as_described(device):
    song = describe(device.projects[1])
    assert song["bpm"] == 126.0 and song["song"] == [1, 2, 3] and song["scene_cursor"] == 1 and song["has_fx_settings"]
    assert [s["patterns"] for s in song["scenes"]] == [{g: n for g in "ABCD"} for n in (1, 2, 3)]
    assert len(song["patterns"]) == 12 and song["patterns"]["C02"]["events"][0]["tick"] == 48
    assert {k: v["slot"] for k, v in song["pads"].items()} == {"A:.": 1, "B:.": 400, "C:.": 600, "D:.": 500}
    assert all(p["trim_end"] == device.sounds[p["slot"]].frames for p in song["pads"].values())
    third = describe(device.projects[3])
    assert third["pads"] and not third["patterns"] and not third["has_settings"] and "scenes" not in third
    assert struct.unpack("<f", member_payloads(device.projects[1])["settings"][4:8])[0] == 126.0
