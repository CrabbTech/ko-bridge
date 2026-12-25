"""The companion sample library: a small synthetic index built from a backup folder, search and labels over it, and an
imported sound's way onto the (virtual) device and off it again. The owner's own library is only read by a device test."""
import os

import numpy as np
import pytest
import soundfile as sf

from ko_bridge import config as C
from ko_bridge import library as L
from ko_bridge import server as srv
from ko_bridge.ep133 import DELETE_ACK

from .virtual_ep133 import noise, pcm16, tone

# slot, display name, audio, channels: one or two of each bank, some with a name that says nothing
SOUNDS = [(1, "test kick", tone(55, decay=0.05), 1), (2, "test kick deep", tone(45, 0.3, decay=0.08), 1),
          (111, "test snare", noise(0.2, decay=0.05), 1), (112, "test snare long", noise(0.6, decay=0.15, seed=4), 1),
          (200, "test closed hat", np.diff(noise(0.05, decay=0.01), prepend=0.0), 1),
          (429, "test reese", tone(49.0, 0.8), 1), (542, "test chord em7", tone(164.8, 1.2), 1),
          (600, "test tone", tone(880, 0.5), 1), (700, "700 sample_01", np.stack([tone(440, 0.5), tone(441, 0.5)], axis=1), 2)]


@pytest.fixture
def lib(isolated):
    """The library as rebuild_library makes it from a backup of these sounds, in the test's own home."""
    folder = C.folder("backups", "20260101-000000", "sounds")
    for slot, name, x, channels in SOUNDS:
        with open(os.path.join(folder, f"{slot:03d}.pcm"), "wb") as f:
            f.write(pcm16(x))
        C.write_json(os.path.join(folder, f"{slot:03d}.json"), {"node": {"id": slot}, "metadata": {"name": name, "samplerate": 46875, "channels": channels, "sound.rootnote": 60}})
    C.write_json(C.file_path("backups", "20260101-000000", "manifest.json"), {"sounds": {"count": len(SOUNDS), "downloaded": len(SOUNDS)}})
    out = srv.rebuild_library()
    assert out["indexed"] == out["records"] == len(SOUNDS)
    return L.Library()


def test_index_covers_the_backup_and_labels_make_sense(lib):
    st = lib.status()
    assert st["records"] == st["on_device"] == len(SOUNDS) and st["imports_not_loaded"] == 0
    kicks = lib.search(labels=["kick"], bank="kick")
    assert [k["slot"] for k in kicks] == [1, 2] and all(k["category"] == "kick" and k["label_source"] == "name" for k in kicks)
    assert [h["slot"] for h in lib.search(labels=["hat_closed"])] == [200]
    reese = lib.search(query="reese")
    assert reese[0]["slot"] == 429 and reese[0]["pitch"].startswith("G1") and reese[0]["root_note_device"] == 60
    assert [r["slot"] for r in lib.search(pitched=True, pitch_class="E")] == [542]
    placeholder = lib.search(on_device=True, labels=["placeholder-name"])
    assert [r["slot"] for r in placeholder] == [700] and placeholder[0]["stereo"] and placeholder[0]["auto_name"]
    labels = lib.labels()["labels"]
    assert labels["kick"]["count"] == 2 and labels["bank:snare"]["count"] == 2 and "bank:user" not in labels


def test_search_and_tags_over_the_server(lib):
    res = srv.search_sounds(query="snare", max_seconds=0.3, limit=5)
    assert res["mode"] == "words" and [r["slot"] for r in res["sounds"]] == [111], "the 0.6 s snare is too long"
    srv.tag_sound("111", add=["jungle-snare"])
    assert srv.search_sounds(labels=["jungle-snare"])["sounds"][0]["slot"] == 111
    srv.tag_sound("111", remove=["jungle-snare"])
    assert not srv.search_sounds(labels=["jungle-snare"])["sounds"]
    f = srv.describe_library_sound("600")["features"]
    assert f["pitch_class"] == "A" and f["f0_hz"] == pytest.approx(880, abs=3)


def _hit(folder) -> str:
    """A noisy, decaying hit of 0.3 s at 48 kHz."""
    path = str(folder / "ko-lib-hit.wav")
    sf.write(path, noise(0.3, 48000, seed=3).astype(np.float32), 48000, subtype="PCM_16")
    return path


def test_import_then_load_and_delete(virtual_device, isolated, tmp_path):
    rows = srv.import_sounds([_hit(tmp_path)], tags=["test"], origin="synthesised in tests", license_note="none needed")["sounds"]
    assert rows[0]["slot"] is None and rows[0]["tags"] == ["test"]
    rid = rows[0]["id"]
    assert srv.search_sounds(labels=["test"], on_device=False)["sounds"][0]["id"] == rid
    assert virtual_device.operations == [], "an import does not touch the device"
    r = srv.load_sound(rid, wait=True)
    assert r["identical"] and r["slot"] == 602, "the first free slot from 600"
    assert r["frames"] == len(virtual_device.sounds[602].pcm) // 2 == 14063 and virtual_device.sounds[602].metadata["name"] == "ko-lib-hit"
    assert srv.describe_library_sound("602")["category"] in ("hat_closed", "snare", "perc", "hat_open")
    d = srv.delete_sound(602, acknowledge=DELETE_ACK.format(slot=602))
    assert d["deleted"] and 602 not in virtual_device.sounds and L.Library().get(602) is None
    wav = L.Library().get(rid)["source"]["path"]
    assert os.path.realpath(wav).startswith(os.path.realpath(isolated) + os.sep)
    assert srv.forget_sound(rid, delete_file=True)["file_deleted"] and not os.path.exists(wav)
    assert L.Library().records == {}


@pytest.mark.device
def test_the_connected_devices_library():
    """The owner's index over the factory sounds and the spike's test tone."""
    lib = L.Library()
    if not lib.records:
        lib.rebuild_from_backup()
    if lib.get(600) is None:
        srv.sync_library(wait=True)
        lib = L.Library()
    st = lib.status()
    assert st["records"] >= 600 and st["on_device"] >= 600
    kicks = lib.search(labels=["kick"], bank="kick", limit=200)
    assert len(kicks) >= 25 and all(k["category"] == "kick" for k in kicks)
    assert any(h["name"] == "closed hat mid" for h in lib.search(labels=["hat_closed"], limit=100))
    reese = lib.search(query="reese")
    assert reese and reese[0]["slot"] == 429 and reese[0]["pitch"].startswith("G")
    assert any(r["slot"] == 542 for r in lib.search(pitched=True, pitch_class="E", limit=80)), "liquid chord em7 should read as E"
    labels = lib.labels()["labels"]
    assert labels["kick"]["count"] >= 25 and "bank:kick" in labels
    if lib.get(600) is not None:
        assert srv.describe_library_sound("600")["features"]["pitch_class"] == "A", "the spike's 880 Hz test tone"


@pytest.mark.device
def test_load_and_delete_on_the_connected_device(tmp_path):
    rid = srv.import_sounds([_hit(tmp_path)], tags=["test"], origin="synthesised in tests", license_note="none needed")["sounds"][0]["id"]
    try:
        r = srv.load_sound(rid, wait=True)
        try:
            assert r["identical"] and r["slot"] >= 602
            assert srv.describe_library_sound(str(r["slot"]))["category"] in ("hat_closed", "snare", "perc", "hat_open")
        finally:
            d = srv.delete_sound(r["slot"], acknowledge=DELETE_ACK.format(slot=r["slot"]))
        assert d["deleted"] and d["kept_copy"]["library_id"] == rid, "the library has it already, as the import it was loaded from"
        assert L.Library().get(r["slot"]) is None
    finally:
        srv.forget_sound(rid, delete_file=True)
