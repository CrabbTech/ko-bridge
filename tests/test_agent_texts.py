"""What an agent reads about the bridge, checked against the bridge: the server's instructions, the guides, the human's steps and
what every tool says about itself name only tools that exist, no function of the code, and nobody."""
import hashlib
import json
import re

import anyio
import pytest
from mcp import Client

from ko_bridge import embeddings as EMB
from ko_bridge import knowledge, server as srv

# Words that stand before a parenthesis in these texts and are no tools.
NOT_TOOLS: set[str] = set()
GONE = ("listen_to_take", "generate_lyria_chop_group", "compile_beat_with_gemini", "Lyria 3")
OWNER = "b258f8614815e4157b9eab23d55ac5d0ff77a97ef4a63800089141225d560eee"       # SHA-256 of the owner's first name in small letters


def _tools() -> list:
    async def go():
        async with Client(srv._server) as c:
            return (await c.list_tools()).tools
    return anyio.run(go)


TOOLS = {t.name: t for t in _tools()}
TEXTS = {"instructions": srv.INSTRUCTIONS, "no manual": knowledge.MANUAL_MISSING, **{f"guide {k}": v for k, v in knowledge.GUIDES.items()},
         **{f"steps {k}": v for k, v in knowledge.HUMAN_STEPS.items()},
         **{f"tool {t.name}": f"{t.description} {json.dumps(t.input_schema, ensure_ascii=False)}" for t in TOOLS.values()}}


def called(text: str) -> set[str]:
    """The words directly followed by an opening parenthesis."""
    return set(re.findall(r"([A-Za-z_][\w.]*)\(", text))


def names(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if hashlib.sha256(w.encode()).hexdigest() == OWNER}


@pytest.mark.parametrize("where", TEXTS)
def test_a_text_names_only_tools_that_exist(where):
    text = TEXTS[where]
    assert called(text) - set(TOOLS) - NOT_TOOLS == set()
    assert not re.search(r"\bko_bridge\.|\bgroove\b\.", text) and not [w for w in GONE if w in text]


def test_nobody_is_named():
    assert {where: names(text) for where, text in TEXTS.items() if names(text)} == {}
    missing = EMB.staleness(EMB.Store(), [{"id": "x", "path": "x"}])["action"]
    assert "ask the human to run" in missing and not names(missing)


def test_the_checks_would_find_what_they_look_for():
    assert called('call listen_to_take(id) or ko_bridge.groove.snap(4), not this (aside)') == {"listen_to_take", "ko_bridge.groove.snap"}


def test_the_guides_say_what_costs_money_and_the_instructions_stay_short():
    quick = knowledge.GUIDES["quickstart"]
    money = quick[quick.index("What costs money"):quick.index("What the bridge protects")]
    assert all(tool in money for tool in ("generate_sounds", "critique_take", "search_sounds", "find_similar_sounds", "vibe_distance")) and "$0.10" in money
    assert "$0.10" in TOOLS["generate_sounds"].description and TOOLS["generate_sounds"].description.count(". ") <= 2, "three sentences"
    assert "Google" in TOOLS["critique_take"].description
    assert len(srv.INSTRUCTIONS) < 1800 and all(word in srv.INSTRUCTIONS for word in ("sampler", "generate_sounds", "$0.10", "search_manual", "panic", "restore_checkpoint"))
    assert knowledge.guide("sampling") == knowledge.GUIDES["sampling"] and "sampling" in TOOLS["get_guide"].input_schema["properties"]["topic"]["enum"]
