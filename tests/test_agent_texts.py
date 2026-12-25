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
NOT_TOOLS = {"log2"}        # the arithmetic of a tempo by pitch, in the beats guide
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


# ----------------------------------------------------------------------------- what a human's instrument depends on

def flat(where: str) -> str:
    return " ".join(TEXTS[where].split())


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;?!])\s+", " ".join(text.split())) if s]


SWITCHING_ON = re.compile(r"\b(switch|turn|power)\w*\b[^.;]{0,20}\b(on|up)\b|\bstart(ing|s)?[ -]?up\b|\bboot", re.I)


def orders_a_format(text: str) -> list[str]:
    """The sentences that speak of ERASE while the device is switched on and do not begin by forbidding it. With these keys held
    the device formats its drive as it starts."""
    return [s for s in sentences(text) if "ERASE" in s and SWITCHING_ON.search(s) and not re.match(r"(never|do not) hold\b", s, re.I)]


def test_no_text_has_the_human_erase_the_instrument():
    assert knowledge.human_steps("never").startswith("Never hold SHIFT+ERASE while switching the device on: that formats the drive and erases every sound and project.")
    assert {where: orders_a_format(text) for where, text in TEXTS.items() if orders_a_format(text)} == {}
    assert orders_a_format("Hold SHIFT+ERASE while switching the device on. Then wait.") == ["Hold SHIFT+ERASE while switching the device on."]
    assert orders_a_format("Switch it off, then turn it on with SHIFT + ERASE held.") and not orders_a_format("System settings: press SHIFT+ERASE.")


# Every code of the MIDI clock setting in the human's steps, with the words beside it. Teenage Engineering's list of system
# settings: 100 clock off (the factory default), 101 clock in (receive only), 102 clock out (send only).
CLOCK_CODES = {
    ("midi_clock_in", "1 0 1"): "MIDI clock receive (needed for play_pattern and render_song; set it once and leave it): SHIFT+ERASE, type 1 0 1 on the pads; the display flashes IN;",
    ("midi_clock_out", "1 0 2"): "MIDI clock send: SHIFT+ERASE, type 1 0 2, MAIN.",
    ("midi_clock_off", "1 0 0"): "MIDI clock off (the factory default): SHIFT+ERASE, type 1 0 0, MAIN.",
    ("song_mode", "1 0 0"): "so MIDI clock must be internal (SHIFT+ERASE, 1 0 0, MAIN) unless the Mac is sending clock.",
    ("system_settings", "1 0 1"): "type a setting's code on the pads (e.g. 1 0 1);",
}


def test_every_midi_clock_code_stands_beside_its_meaning():
    found = [(topic, code) for topic, text in knowledge.HUMAN_STEPS.items() for code in re.findall(r"(?<!\d )\b1 0 \d\b", text)]
    assert sorted(found) == sorted(CLOCK_CODES), "a code that is not in the list above: add it with its meaning"
    for (topic, code), words in CLOCK_CODES.items():
        assert code in words and words in flat(f"steps {topic}")
    assert 'play_pattern and render_song need "in" (setting 101)' in flat("guide quickstart")
    assert "On internal clock (setting 100) the device ignores the Mac's START and clock." in flat("guide device")


@pytest.mark.parametrize("topic, words", [
    ("midi_channel", "1 1 0 for receive-all/send-1 (default), 1 1 1 .. 1 2 6 for channels 1-16 in and out, 1 2 7 to send only pads with a channel assigned in sound edit"),
    ("usb_audio_input", "5 1 0 sampler only (default) or 5 1 1 sampler + live monitoring"),
    ("record_sample_rate", "5 0 0 = 26,250 Hz, 5 0 1 = 32,000 Hz, 5 0 2 = 46,875 Hz (default)"),
])
def test_the_codes_of_the_other_settings(topic, words):
    """As in Teenage Engineering's list of system settings, each with the factory default, the way back."""
    assert words in flat(f"steps {topic}")


def test_the_factory_sounds_are_in_slots_1_to_599():
    quick = flat("guide quickstart")
    assert "kicks 1-99, snares 100-199, hats 200-299, perc 300-399, bass 400-499, melodic 500-599 from the factory, the human's own from 600 up" in quick
    assert "the factory sounds in 1-599" in quick and "Factory slots 1-599 need allow_factory=True" in flat("tool delete_sound")
    ranges = {(where, m[1]) for where in TEXTS for m in re.finditer(r"factory (?:sounds?|slots?|banks?)\b[^.;:]{0,30}?(\d+ ?(?:-|to) ?\d+)", flat(where), re.I)}
    assert len(ranges) >= 2 and {numbers for _where, numbers in ranges} == {"1-599"}, ranges


@pytest.mark.parametrize("where, sentence", [
    ("steps power_cycle", "stop everything, switch the device off, wait a few seconds, switch it on without holding any button, then run get_status and describe_project before any write."),
    ("steps sound_edit", "Hold SHIFT+SOUND two seconds to save edits, but not on the trim page: there it cuts the sample itself to the trim, for good."),
    ("steps never", "The bridge never changes system settings and never formats."),
    ("guide device", "bend, vibrato and sustain act only on a pad with a MIDI channel of its own, on that channel. On a pad's ordinary note they did nothing."),
    ("guide device", "The filter is open at X 0.5: below it is a low-pass, above it a high-pass"),
    ("guide device", "The device stores every knob move in the project"),
    ("guide device", "With the other effects nothing was measured"),
    ("guide device", "The knobs were tried on channel 1 only"),
    ("guide project", "\"type\" left out keeps the effect the slot has, \"off\" switches it off."),
    ("tool play_notes", "the effect's knobs are sent back afterwards unless keep_effect."),
    ("tool play_pattern", "the effect's knobs are sent back afterwards unless keep_effect."),
    ("tool assign_pads", "keep_unset=True changes only the fields given"),
    ("tool panic", "The effect and its knobs stay as they are."),
    ("guide device", "if a result speaks of a debug frame, the device no longer answers file requests. Stop, and ask the human for human_steps(\"power_cycle\")."),
    ("guide quickstart", "Do not assume that a slot from 600 up is free"),
    ("guide quickstart", "Use one the human calls expendable (get_status: scratch_project); else ask."),
    ("guide quickstart", "Checkpoints hold projects, not sounds. An occupied sound slot is replaced or deleted only with the acknowledgement text"),
    ("guide quickstart", "One thing at a time: long work runs as a job, and while it does the device takes no other call."),
    ("guide quickstart", "critique_take sends the recording to Google with every call; a few cents, by its length. With use_gemini=False it only measures and sends nothing. The daily limit covers these three together;"),
    ("guide listening", "what a drum hit is that already has a name: the name is right more often."),
    ("guide listening", "All three heard a \"deep bassline\" in a piece from which the bass had been removed"),
    ("guide listening", "The kind fitted the bank for 11, 16 and 14 of the 30, in that order."),
    ("guide project", "the record is written whole, so a field you leave out gets its default, not the value the pad had."),
    ("tool write_project", "a field left out gets its default, not the value the pad had."),
    ("tool assign_pads", "a field left out gets its default (the whole sample, amplitude 100, release 255, oneshot, no choke...), not the value the pad had."),
    ("tool play_pattern", "The device must be set to receive MIDI clock (human_steps(\"midi_clock_in\"))."),
    ("tool generate_sounds", "each call costs about $0.10 under the human's daily limit"),
    ("tool vibe_distance", "The take, its positions and every reference without a stored vector are sent to Google"),
    ("tool search_sounds", "the query is sent to Google"),
    ("guide project", "with another slot and no trim given the trim becomes the whole new sample."),
    ("guide project", "`left_in_place` names those the write did not hold."),
    ("guide device", "the cursor is moved back also when the play fails or is cancelled"),
    ("instructions", "restore_checkpoint makes the slot exactly what it was before the last write, briefly switching the device to another project if it is the active one."),
    ("guide device", "A written archive replaces the slot's files; only the active project always has a file for each of its 48 pads, also for those the archive lacks"),
    ("tool restore_checkpoint", "what was added since is gone, and a checkpoint of an empty slot empties it."),
    ("tool delete_sound", "The device has no undo"),
    ("tool critique_take", "Without the key, or with use_gemini=False, nothing is sent and the measurements come back alone."),
])
def test_a_warning_says_what_it_must(where, sentence):
    """Turned round, each of these costs the human a sound, a project, money or a recording that was to stay on the computer."""
    assert sentence in flat(where)
