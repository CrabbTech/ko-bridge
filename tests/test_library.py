"""The companion sample library: a small synthetic index built from a backup folder, search and labels over it, and an
imported sound's way onto the (virtual) device and off it again. The owner's own library is only read by a device test."""
import os

import numpy as np
import pytest
import soundfile as sf
from mcp.server.mcpserver.exceptions import ToolError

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


# ----------------------------------------------------------------------------- what is kept, what is deleted, what is measured

@pytest.mark.parametrize("where", ["elsewhere", "beside the library, its name beginning alike", "through ..", "through a link"])
def test_forget_never_deletes_a_file_outside_the_library(isolated, tmp_path, where):
    library = C.folder("library")
    wav_folder = C.folder("library", "wav")
    mine = {"elsewhere": tmp_path / "my-recordings", "beside the library, its name beginning alike": isolated / "library-of-mine"}.get(where, tmp_path / "my-recordings") / "take.wav"
    mine.parent.mkdir()
    sf.write(str(mine), tone(220, 0.2, 48000), 48000, subtype="PCM_16")
    before = mine.read_bytes()
    path = str(mine)
    if where == "through ..":
        path = os.path.join(wav_folder, os.path.relpath(mine, wav_folder))
        assert path.startswith(library + os.sep), "it looks like a path inside"
    elif where == "through a link":
        os.symlink(mine.parent, os.path.join(wav_folder, "linked"))
        path = os.path.join(wav_folder, "linked", "take.wav")
    lib = L.Library()
    lib.add_pcm("wav-mine", pcm16(tone(220, 0.2, 48000)), 48000, 1, "my take", None, {"kind": "import", "path": path})
    lib.save()
    out = srv.forget_sound("wav-mine", delete_file=True)
    assert mine.exists() and mine.read_bytes() == before, "the human's own file is untouched"
    assert out["file_deleted"] is False and L.Library().get("wav-mine") is None, "only the record goes, and the result says so"


def test_forgetting_an_import_leaves_the_file_it_was_copied_from(tmp_path):
    original = _hit(tmp_path)
    rid = srv.import_sounds([original])["sounds"][0]["id"]
    copy = L.Library().get(rid)["source"]["path"]
    assert srv.forget_sound(rid, delete_file=True)["file_deleted"]
    assert os.path.exists(original) and not os.path.exists(copy)


def _band_noise(low_hz: int, high_hz: int, seconds: float = 0.3, decay: float = 0.05) -> np.ndarray:
    """Decaying noise with the same energy at every frequency from low_hz to high_hz and none outside, so its middle is their mean."""
    t = np.arange(int(seconds * 48000)) / 48000
    phases = np.random.default_rng(2).uniform(0, 2 * np.pi, (high_hz - low_hz) // 20)
    x = sum(np.sin(2 * np.pi * (low_hz + 20 * i) * t + p) for i, p in enumerate(phases)) * np.exp(-t / decay)
    return 0.8 * x / np.max(np.abs(x))


def test_a_sound_whose_name_says_nothing_is_a_kick_or_a_snare_by_its_measurements(tmp_path):
    sf.write(str(tmp_path / "aa.wav"), tone(55, 0.3, 48000, decay=0.05), 48000, subtype="PCM_16")
    sf.write(str(tmp_path / "ab.wav"), _band_noise(500, 3500), 48000, subtype="PCM_16")
    thump, crack = srv.import_sounds([str(tmp_path / "aa.wav"), str(tmp_path / "ab.wav")])["sounds"]
    assert (thump["category"], thump["label_source"]) == ("kick", "guessed"), "a short 55 Hz thump"
    assert (crack["category"], crack["label_source"]) == ("snare", "guessed"), "a short burst of noise around 2 kHz"
    assert [s["id"] for s in srv.search_sounds(labels=["kick"])["sounds"]] == [thump["id"]]


def test_a_sound_whose_name_says_nothing_is_a_kick_or_a_snare_by_its_bank(isolated):
    lib = L.Library()
    for slot in (1, 99, 100, 199):
        lib.add_pcm(f"slot-{slot:03d}", pcm16(tone(300, 0.2)), 46875, 1, "aa", slot, {"kind": "device"})
    assert {slot: lib.get(slot)["category"] for slot in (1, 99, 100, 199)} == {1: "kick", 99: "kick", 100: "snare", 199: "snare"}


@pytest.mark.parametrize("hz, midi, pitch_class, shown", [(440.0, 69, "A", "A4"), (55.0, 33, "A", "A1"), (246.94, 59, "B", "B3"), (261.63, 60, "C", "C4")])
def test_the_measured_note_is_the_tones_own(tmp_path, hz, midi, pitch_class, shown):
    path = str(tmp_path / "aa.wav")
    sf.write(path, tone(hz, 0.6, 48000), 48000, subtype="PCM_16")
    row = srv.import_sounds([path])["sounds"][0]
    f = srv.describe_library_sound(row["id"])["features"]
    assert f["midi_note"] == pytest.approx(midi, abs=0.2) and f["pitch_class"] == pitch_class, "the number and the name are the same note"
    assert row["pitch"].startswith(f"{shown} (")


def test_a_new_tag_joins_the_ones_a_sound_has(lib):
    srv.tag_sound("111", add=["jungle", "Dusty "])
    srv.tag_sound("111", add=["for the intro"])
    assert L.Library().get(111)["user_tags"] == ["dusty", "for the intro", "jungle"]
    srv.tag_sound("111", add=["last"], remove=["dusty"])
    assert L.Library().get(111)["user_tags"] == ["for the intro", "jungle", "last"], "only what is named goes"


def test_different_files_are_different_sounds_and_the_same_file_twice_is_one(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for name, hz in (("aa", 220), ("ab", 330)):                      # the same length, so the files begin with the same 44 bytes
        sf.write(str(folder / f"{name}.wav"), tone(hz, 0.2, 48000), 48000, subtype="PCM_16")
    assert (folder / "aa.wav").read_bytes()[:44] == (folder / "ab.wav").read_bytes()[:44]
    rows = srv.import_sounds([str(folder)])["sounds"]
    assert len({r["id"] for r in rows}) == 2 and len(L.Library().records) == 2
    for row, hz in zip(rows, (220, 330)):
        assert srv.describe_library_sound(row["id"])["features"]["f0_hz"] == pytest.approx(hz, abs=2), "each record is about its own file"
    assert srv.import_sounds([str(folder / "ab.wav")])["sounds"][0]["id"] == rows[1]["id"] and len(L.Library().records) == 2


@pytest.mark.parametrize("tool", [lambda path: srv.import_sounds([path]), srv.extract_sounds], ids=["import_sounds", "extract_sounds"])
def test_a_file_that_does_not_exist_is_an_error_and_no_sound(tmp_path, tool):
    missing = str(tmp_path / "missing.wav")
    with pytest.raises(ToolError, match="missing.wav"):
        tool(missing)
    assert L.Library().records == {} and not os.path.exists(missing)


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


# ----------------------------------------------------------------------------- the octave of a measured pitch

def _tone(partials, sr=46875, seconds=1.0):
    t = np.arange(int(sr * seconds)) / sr
    return (sum(a * np.sin(2 * np.pi * hz * t) for hz, a in partials) * np.exp(-2 * t) * 0.5).astype(np.float32)


@pytest.mark.parametrize("partials, midi", [
    ([(522.0, 1.0), (1044.0, 0.26)], 72),                    # the factory "epiano 360": filed at C3 until 2026-12-26, two octaves low
    ([(880.0, 1.0)], 81), ([(197.0, 1.0), (394.0, 0.3), (591.0, 0.2)], 55),
    ([(65.4, 1.0)], 36), ([(110.0, 1.0), (220.0, 0.5), (330.0, 0.3)], 45),
    ([(131.0, 0.5), (262.0, 1.0), (393.0, 0.3)], 48)])       # a second partial louder than the first is still its octave, not the note
def test_a_pitch_is_filed_in_its_own_octave(partials, midi):
    """A period that is not a whole number of samples is sampled off its top, and a multiple of it then scored higher."""
    f = L.features(_tone(partials), 46875)
    assert abs(f["midi_note"] - midi) < 0.3 and f["pitch_confidence"] > 0.9, f


def test_a_hammer_that_is_no_harmonic_neither_bends_the_pitch_nor_goes_unsaid():
    """The factory "epiano 360": its hammer at 5.76 times the note read 25 cents flat, and its chords were called "clanging and atonal"."""
    piano = [(522.8, 1.0), (1045.6, 0.4), (3010.0, 0.24)]
    f = L.features(_tone(piano), 46875)
    assert abs(1200 * np.log2(f["f0_hz"] / 522.8)) < 6, f
    assert abs(f["clang_ratio"] - 5.76) < 0.02 and -14 < f["clang_db"] < -11
    assert "clangy" in L.descriptors(f) and "times its note" in L.character({"features": f})
    clean = L.features(_tone([(k * 261.6, 0.8 ** k) for k in range(1, 9)]), 46875)
    assert "clangy" not in L.descriptors(clean), clean
    assert "clang" not in L.character({"features": {}})
    assert L.clangs({"clang_db": 0.0}) and not L.clangs({"clang_db": -24.0}) and not L.clangs({})
