"""How much text a client is sent before it has asked for anything: the tool list has a budget. A test that fails here says which
tools grew; make them shorter (detail belongs in a guide), or raise the number and say why."""
import json

import anyio
from mcp import Client

from ko_bridge import server as srv

TOTAL = 60_500              # characters of descriptions and schemas; 68,332 before the list was cut down, 56,000 until patterns got the drum grid, feel and copy_of,
                            # 60,000 until analyze_music, the groups alone in play_pattern and tuning_cents, which are 1,827 together
DESCRIPTION = 700           # characters of one tool's description
# Characters of each tool when the budget was set, 54,029 in all. Only the messages use them: they need not follow every change.
SIZES = {
    "write_project": 11013, "write_pattern": 3824, "assign_pads": 3438, "play_notes": 2948, "play_pattern": 2438, "chop_sample": 2382,
    "load_sound": 2074, "generate_sounds": 1790, "find_similar_sounds": 1692, "search_sounds": 1559, "extract_sounds": 1378, "upload_sound": 1265, "listen": 1217,
    "render_song": 1158, "describe_project": 1027, "upload_sounds": 840, "vibe_distance": 819, "restore_checkpoint": 805, "list_sounds": 796,
    "list_checkpoints": 791, "get_guide": 784, "critique_take": 762, "measure_take": 714, "delete_sound": 698, "import_sounds": 681,
    "set_config": 619, "human_steps": 574, "tag_sound": 427, "backup_device": 415, "panic": 406, "record_audio": 392, "get_take": 363, "forget_sound": 355,
    "get_status": 342, "library_status": 335, "search_manual": 332, "rebuild_library": 307, "describe_library_sound": 290, "describe_sound": 278,
    "sync_library": 271, "list_takes": 265, "audition_sound": 243, "select_project": 239, "job_status": 190, "cancel_job": 184, "list_labels": 156,
    "list_jobs": 153,
}
COUNT = 48                  # one tool more or less is a decision: change this and SIZES when it has been made


def _tools() -> list:
    async def go():
        async with Client(srv._server) as c:
            return (await c.list_tools()).tools
    return anyio.run(go)


def _size(tool) -> int:
    return len(tool.description) + sum(len(json.dumps(s, ensure_ascii=False)) for s in (tool.input_schema, tool.output_schema) if s)


def grown(sizes: dict[str, int]) -> str:
    """The tools that are larger than SIZES says, the one that grew most first."""
    more = {name: size - SIZES.get(name, 0) for name, size in sizes.items() if size > SIZES.get(name, 0)}
    return ", ".join(f"{name} +{n}{'' if name in SIZES else ' (new)'}" for name, n in sorted(more.items(), key=lambda kv: -kv[1])) or "nothing"


def titles(schema, where: str = "") -> list[str]:
    """Where a schema has a `title` that is a string. A property named "title" has a schema there, not a string."""
    if isinstance(schema, list):
        return [t for i, s in enumerate(schema) for t in titles(s, f"{where}/{i}")]
    if not isinstance(schema, dict):
        return []
    return ([f"{where}/title"] if isinstance(schema.get("title"), str) else []) + [t for k, s in schema.items() for t in titles(s, f"{where}/{k}")]


def refs(schema) -> set[str]:
    if isinstance(schema, list):
        return set().union(*map(refs, schema))
    if not isinstance(schema, dict):
        return set()
    return set().union({schema["$ref"]} if isinstance(schema.get("$ref"), str) else set(), *map(refs, schema.values()))


def test_the_tool_list_stays_within_its_budget():
    sizes = {t.name: _size(t) for t in _tools()}
    total = sum(sizes.values())
    assert total <= TOTAL, f"the tool list is {total:,} characters, {total - TOTAL:,} over its budget of {TOTAL:,}. Since that was set grew: {grown(sizes)}"


def test_no_description_is_long():
    over = {t.name: len(t.description) - DESCRIPTION for t in _tools() if len(t.description) > DESCRIPTION}
    assert not over, f"over {DESCRIPTION} characters: " + ", ".join(f"{name} by {n}" for name, n in over.items()) + "; move detail into a guide"


def test_the_number_of_tools_is_a_decision():
    names = {t.name for t in _tools()}
    assert len(names) == COUNT, f"{len(names)} tools, not {COUNT}: added {sorted(names - SIZES.keys())}, gone {sorted(SIZES.keys() - names)}"


def test_the_schemas_have_no_automatic_titles_and_are_otherwise_what_was_registered():
    registered = {t.name: t.parameters for t in srv._server._tool_manager.list_tools()}
    tools = _tools()
    left = {t.name: titles(t.input_schema) for t in tools if titles(t.input_schema)}
    assert not left, f"title annotations came back: {left}"
    for t in tools:
        assert t.input_schema.get("$defs", {}).keys() == registered[t.name].get("$defs", {}).keys()
        assert t.input_schema["properties"].keys() == registered[t.name]["properties"].keys()
        assert refs(t.input_schema) == refs(registered[t.name])
        assert {r.removeprefix("#/$defs/") for r in refs(t.input_schema)} <= t.input_schema.get("$defs", {}).keys()
    assert titles(registered["write_project"]), "pydantic adds them, and the registered schema is not touched"


def test_a_property_named_title_and_data_that_looks_like_a_title_survive():
    song = {"title": "Song", "type": "object", "properties": {"title": {"title": "Title", "type": "string"}, "default": {"title": "Default", "type": "object", "default": {"title": "a"}}}}
    slim = {"type": "object", "properties": {"title": {"type": "string"}, "default": {"type": "object", "default": {"title": "a"}}}}
    schema = {"title": "Arguments", "$defs": {"title": song}, "properties": {"songs": {"title": "Songs", "anyOf": [{"title": "One", "$ref": "#/$defs/title"}, {"enum": ["title"]}]}}}
    assert srv._untitled(schema) == {"$defs": {"title": slim}, "properties": {"songs": {"anyOf": [{"$ref": "#/$defs/title"}, {"enum": ["title"]}]}}}
    assert schema["title"] == "Arguments" and song["properties"]["title"]["title"] == "Title", "the schema given is not changed"


def test_the_message_says_what_grew_and_by_how_much():
    assert grown({**SIZES, "panic": SIZES["panic"] + 40, "sing": 300, "get_guide": 1}) == "sing +300 (new), panic +40"
    assert grown(SIZES) == "nothing"
