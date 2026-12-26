"""The MCP surface as a client sees it, driven in-process through the SDK's Client. No device needed: only the tools
that never touch it are called."""
import json
import os

import anyio
import pytest
from mcp import Client
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import config as C
from ko_bridge import gemini_producer as GP
from ko_bridge import knowledge, sampling, server as srv
from ko_bridge import project as PJ

from .test_sampling_offline import FakeClient, gapped
from .virtual_ep133 import EMPTY_PROJECT, make_project


def _data(result):
    return result.structured_content if result.structured_content is not None else json.loads(result.content[0].text)


# Every tool, by what it does to the device and the library, and what a client is told: (read-only, destructive, idempotent).
KINDS = {"reads": (True, None, None), "adds": (False, False, None), "sets": (False, False, True), "replaces": (False, True, None)}
TOOLS = {
    # nothing but the bridge's own caches is written
    "reads": {"get_status", "get_guide", "human_steps", "list_sounds", "describe_sound", "describe_project", "list_checkpoints", "list_takes",
              "get_take", "measure_take", "analyze_music", "library_status", "search_sounds", "find_similar_sounds", "vibe_distance", "list_labels",
              "search_manual", "describe_library_sound", "critique_take", "listen", "job_status", "list_jobs"},
    # it writes, and nothing that was there is gone afterwards; play_pattern and render_song put back what they change for the play
    "adds": {"upload_sounds", "backup_device", "import_sounds", "extract_sounds", "generate_sounds", "audition_sound", "play_notes", "play_pattern",
             "render_song", "record_audio", "cancel_job"},
    # one state, twice is the same as once
    "sets": {"set_config", "select_project", "tag_sound", "panic"},
    # it can replace or delete what is on the device or in the library
    "replaces": {"write_project", "assign_pads", "write_pattern", "restore_checkpoint", "upload_sound", "load_sound", "chop_sample", "delete_sound", "forget_sound",
                 "rebuild_library", "sync_library"},
}
ASKS_GOOGLE = {"generate_sounds", "critique_take", "listen", "search_sounds", "find_similar_sounds", "vibe_distance"}     # can send text or audio there


def _tools():
    async def go():
        async with Client(srv._server) as c:
            return await c.list_tools()
    return anyio.run(go)


def test_the_tools_are_exactly_these():
    assert sorted(t.name for t in _tools().tools) == sorted(name for names in TOOLS.values() for name in names)


def test_every_tool_says_what_it_does_to_the_device_and_the_library():
    assert sum(map(len, TOOLS.values())) == len(set().union(*TOOLS.values())), "each tool has one place in the table"
    said = {t.name: (t.annotations.read_only_hint, t.annotations.destructive_hint, t.annotations.idempotent_hint) for t in _tools().tools}
    assert said == {name: KINDS[kind] for kind, names in TOOLS.items() for name in names}


def test_a_tool_that_can_send_something_to_google_says_so():
    said = {t.name: t.annotations.open_world_hint for t in _tools().tools}
    assert said == {name: name in ASKS_GOOGLE for name in said}


def test_tool_list_is_typed_and_cached():
    res = _tools()
    tools = {t.name: t for t in res.tools}
    assert res.ttl_ms == 3_600_000
    assert all(t.title for t in res.tools)
    schema = tools["write_project"].input_schema
    spec = schema["$defs"]["ProjectSpec"]["properties"]
    assert {"bpm", "pads", "patterns", "scene", "fader_bases", "fx"} <= set(spec)
    pad = schema["$defs"]["PadSpec"]["properties"]
    assert pad["pad"]["enum"] == list(PJ.PAD_LABELS)
    assert (schema["properties"]["project"]["minimum"], schema["properties"]["project"]["maximum"]) == (1, 9)
    assert set(tools["human_steps"].input_schema["properties"]["topic"]["enum"]) == set(knowledge.HUMAN_STEPS)


def test_leaving_out_the_output_schemas_changes_no_result(monkeypatch):
    """The list says nothing about results; the results themselves, text and structured content, are what they are with the schemas."""
    calls = [("get_guide", {"topic": "human"}), ("set_config", {"default_bpm": 96}), ("list_takes", {}), ("list_jobs", {}), ("list_labels", {})]

    async def go():
        async with Client(srv._server) as c:
            listed = (await c.list_tools()).tools
            return listed, [await c.call_tool(name, args) for name, args in calls]
    C.write_json(C.file_path("takes", "pattern-1.json"), {"take_id": "pattern-1", "kind": "pattern"})
    slim, results = anyio.run(go)
    monkeypatch.setattr(srv._Server, "list_tools", MCPServer.list_tools)
    full, as_before = anyio.run(go)
    assert all(t.output_schema for t in full) and not any("output_schema" in t.model_fields_set for t in slim), "left out, not sent as null"
    assert [r.content for r in results] == [r.content for r in as_before] and [r.structured_content for r in results] == [r.structured_content for r in as_before]
    guide, config, *_ = results
    assert guide.structured_content == {"result": guide.content[0].text} and config.structured_content == json.loads(config.content[0].text)
    assert config.content[0].text == json.dumps(config.structured_content, indent=2), "the same JSON, byte for byte"


def test_guides_and_human_steps_over_mcp():
    async def go():
        async with Client(srv._server) as c:
            r = await c.call_tool("get_guide", {"topic": "quickstart"})
            assert "list_sounds" in r.content[0].text and "write_project" in r.content[0].text
            r = await c.call_tool("human_steps", {"topic": "midi_clock_in"})
            assert "SHIFT+ERASE" in r.content[0].text and "1 0 1" in r.content[0].text
            r = await c.call_tool("describe_project", {"project": 10})   # the schema refuses 10 before any device I/O
            assert r.is_error and "9" in r.content[0].text
    anyio.run(go)


@pytest.mark.parametrize("tool, args", [("upload_sound", {"wav_path": "x.wav"}), ("upload_sounds", {"wav_paths": ["x.wav"]})])
def test_a_peak_above_full_scale_is_refused_by_both_uploads(tool, args):
    async def go():
        async with Client(srv._server) as c:
            return await c.call_tool(tool, {**args, "normalize_dbfs": 0.5})
    r = anyio.run(go)
    assert r.is_error and "less than or equal to 0" in r.content[0].text


def test_set_config_round_trip():
    out = srv.set_config(midi_clock="in", default_bpm=96.0, scratch_project=9)
    assert out == {"midi_clock": "in", "default_bpm": 96.0, "scratch_project": 9}
    assert C.Config.load().default_bpm == 96.0


def test_get_take_reads_takes_and_nothing_else():
    C.write_json(C.file_path("takes", "pattern-1.json"), {"take_id": "pattern-1", "kind": "pattern", "marks": [["start", 0]]})
    assert srv.get_take("pattern-1") == {"take_id": "pattern-1", "kind": "pattern"}
    outside = C.write_json(C.file_path("private.json"), {"secret": "not a take"})
    inside = C.write_json(C.file_path("takes", "deeper", "nested.json"), {"secret": "not a take either"})
    assert os.path.isfile(os.path.join(C.HOME, "takes", "../private.json")), "the path a traversing id would open does exist"
    for take_id in ("../private", outside[:-5], "deeper/nested", inside[:-5], "..\\private", "..", ".", "", "a\0b"):
        with pytest.raises(ToolError, match="is not a take id"):
            srv.get_take(take_id)
    with pytest.raises(ToolError, match="no take 'pattern-2'"):
        srv.get_take("pattern-2")


def _generate(monkeypatch, client) -> tuple[dict, dict]:
    """generate_sounds called by an MCP client: what it answers, and the job once it has ended."""
    monkeypatch.setattr(GP, "_get_client", lambda *a, **k: client)

    async def go():
        async with Client(srv._server) as c:
            started = _data(await c.call_tool("generate_sounds", {"brief": "a glass bell", "kind": "notes", "name": "bell", "max_sounds": 4}))
            while (job := _data(await c.call_tool("job_status", {"job_id": started["job_id"]})))["status"] == "running":
                await anyio.sleep(0.01)
            return started, job
    return anyio.run(go)


def test_generate_sounds_is_a_job_whose_result_is_the_functions(virtual_device, monkeypatch):
    fake = FakeClient(gapped())
    started, job = _generate(monkeypatch, fake)
    assert started["status"] == "running" and 25 < started["expected_seconds"] < 40
    assert job["status"] == "done", job
    result = job["result"]
    assert [s["name"] for s in result["sounds"]] == ["bell 1", "bell 2", "bell 3", "bell 4"] and result["cost_usd"] == result["spend_today_usd"] == 0.10
    assert len(fake.requests) == 1 and "a glass bell" in fake.requests[0]["input"]
    direct = sampling.generate_sounds("a glass bell", "notes", max_sounds=4, name="bell", client=FakeClient(gapped()))
    assert result.keys() == direct.keys() and [s["id"] for s in result["sounds"]] == [s["id"] for s in direct["sounds"]]
    assert virtual_device.operations == [], "nothing is sent to the device"
    spending = srv.get_status()["spending"]
    assert (spending["today_usd"], spending["daily_limit_usd"]) == (0.20, 2.0)


def test_the_daily_limit_reaches_the_agent_as_a_sentence(monkeypatch):
    C.record_spend("lyria", "lyria-4", 1.95)
    fake = FakeClient(gapped())
    _started, job = _generate(monkeypatch, fake)
    assert job["status"] == "failed" and fake.requests == []
    assert job["error"].startswith("SpendLimitReached: not sent: this request costs $0.10 and $1.95 was already spent today") and "Only the human can raise it" in job["error"]


def test_project_spec_compiles_over_a_saved_archive():
    """A spec lowered onto an existing archive: a synthetic song with two scenes, of which the first names other patterns."""
    base = make_project(scenes=[[3, 1, 1, 4], [1, 1, 1, 1]], bpm=114.0)
    spec = PJ.ProjectSpec(bpm=100, pads=[PJ.PadSpec(group="C", pad=".", slot=600, trim_end=93750)],
                          patterns=[PJ.PatternSpec(group="C", number=2, bars=1, events=[PJ.NoteEvent(pad=".", step=0), PJ.NoteEvent(pad=".", step=8, velocity=80)],
                                                   lanes=[PJ.Lane(parameter="lowpass", points=[PJ.LanePoint(step=0, value=1.0), PJ.LanePoint(step=8, value=0.4)])])],
                          scene=PJ.SceneSpec(patterns={"C": 2}))
    tar, _doc, _changes = PJ.compile_spec(spec, base, {})
    desc = PJ.describe(tar)
    assert desc["bpm"] == 100.0
    assert desc["pads"]["C:."]["slot"] == 600 and desc["pads"]["C:."]["root_note"] == 60
    c02 = desc["patterns"]["C02"]
    assert [e["step"] for e in c02["events"]] == [0, 8] and c02["events"][0]["note"] == 60
    assert c02["lanes"]["lowpass"][1]["value"] == pytest.approx(0.4, abs=1e-3)
    assert desc["scenes"][0]["patterns"] == {"A": 3, "B": 1, "C": 2, "D": 4}, "groups left out keep the base's scene-1 reference"
    assert desc["scene_cursor"] == 1
    assert desc["patterns"]["A03"] == PJ.describe(base)["patterns"]["A03"], "a pattern the spec does not name is untouched"


def test_an_empty_slot_gets_silent_patterns_for_the_other_groups():
    """The device rejects a scene that leaves a group without a pattern, so the groups a spec leaves out get empty ones."""
    spec = PJ.ProjectSpec(patterns=[PJ.PatternSpec(group="C", number=2, bars=1, events=[PJ.NoteEvent(pad=".", step=0)])])
    desc = PJ.describe(PJ.compile_spec(spec, EMPTY_PROJECT, {})[0])
    assert desc["scenes"][0]["patterns"] == {"A": 1, "B": 1, "C": 2, "D": 1}
    assert {pid: len(p["events"]) for pid, p in desc["patterns"].items()} == {"A01": 0, "B01": 0, "C02": 1, "D01": 0}
    with pytest.raises(ValueError, match="no settings member"):
        PJ.compile_spec(PJ.ProjectSpec(bpm=100), EMPTY_PROJECT, {})
