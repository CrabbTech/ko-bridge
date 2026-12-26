"""No tool answers with more than an agent can read: every tool is called through the MCP client on a large device and a
large library, and none returns 20,000 characters or more unless it was asked for detail. A client holds about 150,000."""
import json
import os

import anyio
import numpy as np
import pytest
import soundfile as sf
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import config as C
from ko_bridge import embeddings as EMB
from ko_bridge import gemini_producer as GP
from ko_bridge import library as L
from ko_bridge import listening
from ko_bridge import server as srv
from ko_bridge.audio import Recording

from .conftest import finished
from .test_play_scenes import FakeMidi
from .test_sampling_offline import FakeClient, gapped
from .virtual_ep133 import make_project, noise, pcm16, tone

LIMIT = 20_000
SR = 48000
DIM = 8
EVENTS = [{"tick": 24 * i, "pad": 1 + i % 12, "note": 60, "velocity": 100, "duration": 24} for i in range(60)]
PATTERNS = [f"{g}{n:02d}" for g in "ABCD" for n in range(1, 9)][:30]
SOUNDS = 700


def _record_library(folder) -> None:
    """700 sounds: the slots 1-600 and 700-749 of the device, and 50 that are not on it. Half of them were generated, with a long
    description."""
    path = str(folder / "sound.wav")
    pcm = pcm16(tone(220, 0.1))
    sf.write(path, tone(220, 0.1), 46875, subtype="PCM_16")
    lib = L.Library()
    for slot in [*range(1, 601), *range(700, 750), *range(1001, 1051)]:
        rid = f"slot-{slot:03d}" if slot < 1000 else f"wav-{slot:010d}"
        description = "a felt piano chord, close and dusty, played softly in a small wooden room, with the hiss of an old tape" if slot % 2 else None
        if len(lib.records) < 2:
            template = lib.add_pcm(rid, pcm, 46875, 1, "", 1, {"kind": "import", "path": path}, {"sound.rootnote": 60}, ["generated", "extracted"])
        rec = {**template, "id": rid, "name": f"a felt chord {slot}", "slot": slot if slot < 1000 else None, "bank": L.bank_of(slot if slot < 1000 else None)}
        L.label(rec, "note" if description else None, "brief" if description else None)
        lib.records[rid] = rec | ({"description": description} if description else {})
    lib.save()
    assert len(lib.records) == SOUNDS
    store = EMB.Store.load()
    store.ids, store.vectors = list(lib.records), np.random.default_rng(1).uniform(-1, 1, (SOUNDS, DIM)).astype(np.float32)
    store.meta["items"] = {rid: {"kind": "sound", "path": path} for rid in store.ids}
    store.save()


def _take(name: str, age: int) -> None:
    times = [{"time_s": 0.125 * i, "note": 60, "velocity": 100, "channel": 1} for i in range(240)]
    grade = {"expected": 240, "matched": 240, "offset_stats_ms": {"n": 240, "mean_ms": 3.5}, "events": [{"expected_s": e["time_s"], "offset_ms": 3.5, "band": "high"} for e in times],
             "all_onsets_s": [e["time_s"] for e in times], "silent_spans_s": [[0.1, 0.2]] * 100}
    path = C.write_json(C.file_path("takes", f"{name}.json"), {"take_id": name, "wav": C.file_path("takes", "take.wav"), "samplerate": SR, "marks": [["start", 0]], "kind": "pattern",
                                                              "bpm": 120.0, "bars": 8, "start_sample": 0, "expected": times, "grade": grade, "midi_note_ons": times,
                                                              "seconds": 30.0, "peak_dbfs": -3.0})
    os.utime(path, (1_800_000_000 - age,) * 2)


@pytest.fixture
def large(virtual_device, tmp_path, monkeypatch):
    """The virtual device with 650 sounds and a project of 30 patterns with 60 events each and 9 scenes; a library of 700 sounds, all
    with vectors; 250 takes, 300 checkpoints, 60 finished jobs."""
    monkeypatch.setattr(EMB, "DIMENSION", DIM)
    virtual_device.sounds.clear()
    for slot in [*range(1, 601), *range(700, 750)]:
        virtual_device.put_sound(slot, pcm16(tone(220, 0.1)), f"a felt chord {slot}")
    frames = virtual_device.sounds[1].frames
    pads = {(g, n): {"slot": 100 * i + n, "trimStart": 100, "trimEnd": frames - 100, "amplitude": 90, "release": 120, "playMode": 1, "chokeGroup": 1, "rootNote": 60}
            for i, g in enumerate("ABCD", 1) for n in range(1, 13)}
    patterns = {pid: {"bars": 4, "events": EVENTS, "automation": [{"tick": 96 * i, "parameterID": p, "value": 9000 + i} for i in range(8) for p in (3, 5)]} for pid in PATTERNS}
    scenes = [[1 + i % 8, 1 + i % 8, 1 + i % 8, 1 + i % 6] for i in range(9)]
    virtual_device.projects[1] = make_project(scenes=scenes, song=list(range(1, 10)) * 2, pads=pads, patterns=patterns, bpm=240.0)
    virtual_device.active = 1
    _record_library(tmp_path)
    for i in range(250):
        _take(f"pattern-{i:03d}", age=i)
    x = np.zeros((SR * 60, 2), np.float32)
    for i in range(400):
        burst = noise(0.03, SR, decay=0.008, seed=i)
        x[int(0.15 * SR) * i: int(0.15 * SR) * i + len(burst)] += burst[:, None].astype(np.float32)
    sf.write(C.file_path("takes", "take.wav"), x, SR, subtype="PCM_16")
    folder = C.folder("backups", "checkpoints")
    for i in range(300):
        with open(os.path.join(folder, f"20261016-{10 + i // 60:02d}{i % 60:02d}00-P{1 + i % 9:02d}-before-write.tar"), "wb") as f:
            f.write(virtual_device.projects[1])
    for i in range(60):
        srv.JOBS.start(f"job-{i:03d}", "render_song", "song", 100.0, lambda job, i=i: {"rows": ["x" * 80] * 100} if i % 3 else 1 / 0)
    while srv.JOBS.running():
        pass

    def played(_midi, bpm, bars, **_k):
        ons = [{"time_s": 60.0 / bpm / 4 * i, "note": 60, "velocity": 100, "channel": 1} for i in range(240)]
        return {"midi_note_ons": ons, "clock_jitter_ms": {"n": 0}, "recording": Recording(audio=x[: SR * 8], samplerate=SR, marks=[("start", 0)]), "start_sample": 0}
    monkeypatch.setattr(srv.player, "play_pattern", played)
    monkeypatch.setattr(srv.player, "play_notes", lambda _midi, events, **_k: {"sent": [{"time_s": e["time_s"], "scheduled_s": e["time_s"], "note": 60, "velocity": 100, "onset_latency_ms": 3.5} for e in events],
                                                                               "recording": Recording(audio=x[: SR], samplerate=SR), "start_sample": 0, "latency_stats_ms": {"n": len(events)}})
    monkeypatch.setattr(srv.player, "record", lambda _device, _seconds: Recording(audio=x[: SR], samplerate=SR, marks=[("start", 0)]))
    monkeypatch.setattr(srv, "Midi", FakeMidi)
    monkeypatch.setattr(srv, "SETTLE_SECONDS", 0.0)
    monkeypatch.setattr(GP, "_get_client", lambda *a, **k: FakeClient(gapped(24)))
    monkeypatch.setenv("GEMINI_API_KEY", "a-made-up-key")
    monkeypatch.setattr(listening, "ask", lambda *a, **k: {"answer": "a felt chord " * 600, "usable": True, "usd": 0.002, "seconds": 2.0})        # 2,048 tokens of it
    monkeypatch.setattr(EMB.Embedder, "_send", lambda self, batch: [EMB.normalize(np.ones(DIM)) for _ in batch])
    return virtual_device


@pytest.fixture
def calls(tmp_path) -> dict[str, dict]:
    """A call of every tool with what it needs and nothing that asks for more; those that delete come last."""
    loop, hits = str(tmp_path / "loop.wav"), str(tmp_path / "hits.wav")
    sf.write(loop, np.concatenate([noise(0.25, seed=i) for i in range(16)]), 46875, subtype="PCM_16")
    sf.write(hits, np.concatenate([noise(0.4, decay=0.01 + 0.004 * i, seed=i) for i in range(16)]), 46875, subtype="PCM_16")
    folder = tmp_path / "crate"
    folder.mkdir()
    for i in range(40):
        sf.write(folder / f"{i}.wav", tone(200 + 10 * i, 0.05), 46875, subtype="PCM_16")
    crate = [str(folder / f"{i}.wav") for i in range(12)]
    pattern = {"group": "A", "number": 1, "bars": 4, "events": [{"pad": "1", "tick": e["tick"]} for e in EVENTS]}
    return {
        "get_status": {}, "get_guide": {}, "search_manual": {"query": "chop"}, "human_steps": {"topic": "midi_clock_in"}, "set_config": {"default_bpm": 240},
        "list_sounds": {}, "describe_sound": {"slot": 1}, "audition_sound": {"slot": 1}, "describe_project": {"project": 1}, "list_checkpoints": {},
        "list_takes": {}, "get_take": {"take_id": "pattern-000"}, "measure_take": {"take_id": "pattern-000"}, "analyze_music": {"sound": "pattern-000", "semitones": 1.5}, "critique_take": {"take_id": "pattern-000", "use_gemini": False},
        "listen": {"sound": "pattern-000", "question": "what plays?"},
        "library_status": {}, "search_sounds": {"query": "felt"}, "find_similar_sounds": {"like": "1"}, "vibe_distance": {"take_id": "pattern-000", "references": ["dusty", "1"]},
        "list_labels": {}, "describe_library_sound": {"sound": "1"}, "tag_sound": {"sound": "1", "add": ["dusty"]}, "list_jobs": {}, "job_status": {"job_id": "job-059"},
        "cancel_job": {"job_id": "job-058"}, "import_sounds": {"paths": [str(folder)]}, "extract_sounds": {"wav_path": hits}, "generate_sounds": {"brief": "a felt chord", "kind": "notes", "wait": True},
        "upload_sound": {"wav_path": crate[0]}, "upload_sounds": {"wav_paths": crate, "wait": True}, "load_sound": {"sound": "wav-0000001001"}, "chop_sample": {"wav_path": loop, "project": 9, "wait": True},
        "play_pattern": {"project": 1, "scene": 1, "wait": True}, "render_song": {"project": 1, "wait": True}, "play_notes": {"notes": [{"time_s": 0.1 * i, "note": 60} for i in range(200)]},
        "record_audio": {"seconds": 1}, "write_pattern": {"project": 1, "pattern": pattern}, "assign_pads": {"project": 1, "pads": [{"group": "A", "pad": "1", "slot": 1}]},
        "write_project": {"project": 1, "spec": {"bpm": 99, "patterns": [pattern]}}, "select_project": {"project": 2}, "restore_checkpoint": {"project": 1}, "panic": {},
        "forget_sound": {"sound": "wav-0000001002"}, "delete_sound": {"slot": 700, "acknowledge": "DELETE SOUND 700"}, "sync_library": {}, "backup_device": {"wait": True}, "rebuild_library": {},
    }


def _size(result) -> int:
    """What a client may show of a result: its text or its structured content."""
    return max(sum(len(c.text) for c in result.content), len(json.dumps(result.structured_content or {}, ensure_ascii=False)))


def _ask(*asked: tuple[str, dict]) -> list:
    async def go():
        async with Client(srv._server) as c:
            return [(name, await c.call_tool(name, args)) for name, args in asked]
    return anyio.run(go)


def test_every_tool_answers_in_less_than_20000_characters(large, calls):
    async def names():
        async with Client(srv._server) as c:
            return {t.name for t in (await c.list_tools()).tools}
    assert set(calls) == anyio.run(names)
    results = _ask(*calls.items())
    assert [(name, r.content[0].text) for name, r in results if r.is_error] == []
    assert [name for name, r in results if r.structured_content is None] == [], "also without an output schema in the list"
    sizes = {name: _size(r) for name, r in results}
    print("\n" + ", ".join(f"{name} {n}" for name, n in sorted(sizes.items(), key=lambda kv: -kv[1])))
    assert {name: n for name, n in sizes.items() if n >= LIMIT} == {}


def test_the_full_records_of_a_project_come_when_named(large):
    short = srv.describe_project(1)
    assert short["patterns"]["C02"] == {"bars": 4, "events": 60, "lanes": {"lowpass": 8, "fx": 8}} and len(short["patterns"]) == 30 and len(short["pads"]) == 48
    assert short["pads"]["A:1"] == {"slot": 107, "name": "a felt chord 107", "trim_start": 100, "trim_end": 4588, "amplitude": 90, "release": 120, "choke": True, "play_mode": "key", "root_note": 60}
    full = srv.describe_project(1, patterns=["c02", "A01"], pads="A")
    assert len(full["patterns"]["C02"]["events"]) == len(full["patterns"]["A01"]["events"]) == 60 and full["patterns"]["C02"]["lanes"]["fx"][1]["step"] == 4.0
    assert full["patterns"]["B01"] == short["patterns"]["B01"] and full["pads"]["B:1"] == short["pads"]["B:1"]
    assert full["pads"]["A:1"]["sample_bpm"] == 120.0 and full["pads"]["A:1"]["member"] == "pads/a/p07" and full["pads"]["A:1"]["name"] == "a felt chord 107"
    with pytest.raises(ToolError, match="no pattern A77; it has A01"):
        srv.describe_project(1, patterns=["A77"])
    with pytest.raises(ToolError, match="2280 events and lane points.*fewer patterns"):
        srv.describe_project(1, patterns=PATTERNS)
    (_name, most), = _ask(("describe_project", {"project": 1, "patterns": PATTERNS[:15], "pads": "A"}))
    assert not most.is_error and _size(most) < 250_000


def test_the_list_of_sounds_comes_in_pages(large):
    page = srv.list_sounds()
    assert page["occupied"] == 650 and [s["slot"] for s in page["sounds"]] == list(range(1, 101))
    assert page["by_bank"] == {"kick": 99, "snare": 100, "hat": 100, "perc": 100, "bass": 100, "melodic": 100, "user": 51}
    assert page["next_page"].startswith("list_sounds(min_slot=101, max_slot=999, refresh=False): 550 more")
    assert len(page["sounds"][0]["description"]) == 80 and "description" not in page["sounds"][1] and page["free_slots_600_plus"][0] == 601
    seen, start = [], 1
    while start:
        page = srv.list_sounds(min_slot=start, refresh=False, limit=300)
        seen += [s["slot"] for s in page["sounds"]]
        start = int(page["next_page"].split("min_slot=")[1].split(",")[0]) if "next_page" in page else None
    assert seen == sorted(large.sounds)
    (_name, described), = _ask(("list_sounds", {"min_slot": 500}))
    assert _size(described) < LIMIT


def test_takes_are_listed_newest_first_and_shown_without_their_events(large):
    listed = srv.list_takes()
    assert listed["total"] == 250 and [t["take_id"] for t in listed["takes"]] == [f"pattern-{i:03d}" for i in range(30)]
    assert len(srv.list_takes(limit=1000)["takes"]) == 250
    take, full = srv.get_take("pattern-007"), srv.get_take("pattern-007", detail=True)
    assert take["left_out"] == {"expected": 240, "grade.all_onsets_s": 240, "grade.events": 240, "grade.silent_spans_s": 100, "midi_note_ons": 240}
    assert take["grade"] == {"expected": 240, "matched": 240, "offset_stats_ms": {"n": 240, "mean_ms": 3.5}} and take["wav"] == full["wav"]
    assert len(full["expected"]) == len(full["midi_note_ons"]) == len(full["grade"]["events"]) == 240 and "marks" not in full


def test_a_take_with_many_onsets_is_measured_in_a_short_answer(large):
    m = srv.measure_take("pattern-000")
    assert len(m["all_onsets_s"]) == 200 < m["onsets_total"] and m["silent_spans_total"] >= len(m["silent_spans_s"]) and m["events"] == []


def test_finished_jobs_are_listed_without_their_results(large):
    jobs = srv.list_jobs()
    assert len(jobs) >= 50 and not any("result" in j for j in jobs)
    assert {j["status"] for j in jobs} == {"done", "failed"} and all("ZeroDivisionError" in j["error"] for j in jobs if j["status"] == "failed")
    assert len(finished("job-059")["result"]["rows"]) == 100, "job_status has it"
