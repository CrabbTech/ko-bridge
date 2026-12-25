"""Reading the device's own guide, and making its text from the pages. Both the manual and the page data here are made up,
because Teenage Engineering's guide is not distributed; nothing here uses the network or the device."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import config, knowledge, server as srv

MANUAL = """# source: https://example.com/guides/box
# version: ver 9.9
# fetched: 2001-02-03
# pages: 5
# format: 1

===== PAGE 1 index =====
the wooden box
a guide to its lid

===== PAGE 2 lids =====
--- 2-lids ---
((2)) | lids
a lid closes the box. it\u2019s made of oak.
--- 2.1-open-the-lid ---
[TURNKEY]
hold (LEVER)
and press [TURNKEY] to open it.
--- 2.1.1-hinge ---
the hinge needs oil
twice a year.

===== PAGE 3 paint =====
--- 3-paint ---
paint the box green. green paint dries slowly, blue paint faster.
--- 3.2-colour-table ---
code | colour
10 | green
11 | blue

===== PAGE 4 storage =====
--- 4-storage ---
keep the box dry. oil the hinge and paint the lid before winter.
paint it again in spring: paint lasts a year.

===== PAGE 5 repairs =====
a cracked lid can be glued. ask for a new hinge, then a coat of paint.
"""


@pytest.fixture
def manual(tmp_path, monkeypatch):
    """An installed copy without a checkout: the guide is in KO_BRIDGE_HOME/reference."""
    monkeypatch.setattr(config, "HOME", str(tmp_path / "home"))
    monkeypatch.setattr(knowledge, "REFERENCE_DIR", str(tmp_path / "checkout"))
    file = tmp_path / "home" / "reference" / knowledge.MANUAL_FILE
    file.parent.mkdir(parents=True)
    file.write_text(MANUAL, encoding="utf-8")
    return file


def places(result: str) -> list[str]:
    return re.findall(r"\[page (\d+ \S+ \u00b7 [^\]]+)\]", result)


def test_a_phrase_is_found_across_lines_keys_and_typeset_letters(manual):
    out = srv.search_manual("needs oil twice")
    assert places(out) == ["2 lids · 2.1.1-hinge"] and "the hinge needs oil twice a year." in out
    assert places(srv.search_manual("Hold lever and press turnkey")) == ["2 lids · 2.1-open-the-lid"], "keys are in brackets in the text"
    assert places(srv.search_manual("it's made")) == ["2 lids · 2-lids"]
    assert places(srv.search_manual("wooden box")) == ["1 index · top"], "before the first anchor"
    assert places(srv.search_manual("10 green")) == ["3 paint · 3.2-colour-table"]


def test_pages_with_all_the_words_come_when_nothing_has_the_phrase(manual):
    out = srv.search_manual("paint hinge")
    assert out.startswith("no section has 'paint hinge' as a phrase") and [p.split()[0] for p in places(out)] == ["4", "5"], "page 4 says them more often"
    assert [p.split()[0] for p in places(srv.search_manual("how do I oil the hinge?"))] == ["2", "4"], "what a question is made of is not looked for"
    assert srv.search_manual("paint submarine") == "no match for 'paint submarine' in the manual"
    with pytest.raises(ToolError, match="a word or a phrase"):
        srv.search_manual(" -> ")


def test_the_contents_page_comes_last(manual):
    """It names what every section is about, so it has every phrase; a passage of a section says more."""
    text = MANUAL.replace("a guide to its lid", "a guide to its lid\n3 | paint, page 40\n6 | oil the hinge, page 41")
    text += "".join(f"\n===== PAGE {n} more-{n} =====\n--- {n}.1-more ---\npaint number {n}\n" for n in range(6, 10))
    manual.write_text(text, encoding="utf-8")
    shown, _, also = srv.search_manual("paint").partition("also in: ")
    assert len(places(shown)) == 6 and "1 index · top" not in places(shown) and "1 index · top" in places(also)
    assert [p.split()[0] for p in places(srv.search_manual("hinge"))] == ["2", "4", "5", "1"]
    assert [p.split()[0] for p in places(srv.search_manual("winter hinge"))] == ["4"], "no page but one has both"
    out = srv.search_manual("hinge, page 41")
    assert places(out) == ["1 index · top"], "it is still found when nothing else is"


def test_a_phrase_only_the_contents_page_has_gives_way_to_the_pages_with_its_words(manual):
    manual.write_text(MANUAL.replace("a guide to its lid", "a guide to its lid\n2 | hinge oil, page 9"), encoding="utf-8")
    out = srv.search_manual("hinge oil")
    assert out.startswith("only the contents page has 'hinge oil' as a phrase") and [p.split()[0] for p in places(out)] == ["2", "4", "1"]


def test_a_section_is_read_by_anchor_number_page_or_slug(manual):
    hinge = srv.get_guide("manual", "2.1.1-hinge")
    assert hinge == "[page 2 lids · 2.1.1-hinge]\nthe hinge needs oil\ntwice a year."
    assert srv.get_guide("manual", section="2.1.1") == hinge
    opened = srv.get_guide("manual", "2.1")
    assert "[TURNKEY]\nhold (LEVER)" in opened and "hinge" not in opened, "2.1 is not 2.1.1"
    page = srv.get_guide("manual", "2")
    assert page == srv.get_guide("manual", "lids") and all(t in page for t in ("closes the box", "(LEVER)", "twice a year")) and "green" not in page
    assert "cracked lid" in srv.get_guide("manual", "5"), "a page without anchors"


def test_the_contents_name_the_version_the_pages_and_their_sections(manual):
    contents = srv.get_guide("manual")
    assert "# version: ver 9.9\n# fetched: 2001-02-03" in contents and "# format" not in contents
    assert contents.endswith("\n1. index\n2. lids\n   2-lids\n   2.1-open-the-lid\n   2.1.1-hinge\n3. paint\n   3-paint\n   3.2-colour-table\n"
                             "4. storage\n   4-storage\n5. repairs")
    note, _, rest = srv.get_guide("manual", "7.7").partition("\n\n")
    assert "no section '7.7'" in note and "\n" not in note and rest == contents


def test_the_checkout_comes_before_the_home_and_without_either_both_tools_say_how_to_get_it(manual, tmp_path):
    (tmp_path / "checkout").mkdir()
    (tmp_path / "checkout" / knowledge.MANUAL_FILE).write_text("===== PAGE 1 index =====\na tin box\n", encoding="utf-8")
    assert "a tin box" in srv.search_manual("box")
    (tmp_path / "checkout" / knowledge.MANUAL_FILE).unlink()
    assert "wooden" in srv.search_manual("box")
    manual.unlink()
    assert srv.search_manual("box") == srv.get_guide("manual") == srv.get_guide("manual", "2") == knowledge.MANUAL_MISSING
    assert "not distributed with ko-bridge" in knowledge.MANUAL_MISSING and "uv run scripts/fetch-manual.py" in knowledge.MANUAL_MISSING
    assert srv.get_guide("quickstart") == srv.get_guide("quickstart", "2") == knowledge.QUICKSTART, "the other guides have no sections"


@pytest.mark.parametrize("query", ["plank", "nail plank", "plank " * 3000, "nail " + "plank" * 4000])
def test_a_result_stays_under_6000_characters(manual, query):
    pages = [f"===== PAGE {n} page-{n}-{'x' * 60} =====\n" + "".join(f"--- {n}.{s}-{'y' * 60} ---\n{'plank and nail ' * 200}\n" for s in range(1, 9))
             for n in range(1, 60)]
    manual.write_text("\n".join(pages), encoding="utf-8")
    out = srv.search_manual(query)
    assert len(out) < 6000
    if query in ("plank", "nail plank"):
        assert len(places(out.split("also in: ")[0])) == 6 and re.search(r"also in: \[page .* and \d+ more$", out)


# ------------------------------------------------------------------ scripts/fetch-manual.py

@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("fetch_manual", Path(__file__).parents[1] / "scripts" / "fetch-manual.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module                                   # dataclasses looks the module up by its name
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def tx(text):
    return {"it": "tx", "tx": text}


def sp(*items):
    return {"it": "sp", "cls": "m tt", "c": [tx(i) if isinstance(i, str) else i for i in items]}


def txt(*items):
    return {"t": "txt", "a": {"c": [sp(i) if isinstance(i, str) else i for i in items]}}


def svg(**img):
    return {"t": "svg", "a": {"img": {"kind": "svg", **img}}}


def box(*children, **a):
    return {"t": "box", "a": a, "c": list(children)}


def px(value):
    return {"u": "u", "v": value}


def cell(text, width=200, height=40):
    return box(*([txt(text)] if text else []), w=px(width), h=px(height), ln={"b": True})


def page_html(content, chunks=1):
    """A page as the site sends it: values in one flat array that refer to each other by index, undefined as -5."""
    flat: list = []

    def put(value):
        if value is None:
            return -5
        at = len(flat)
        flat.append(value)
        if isinstance(value, dict):
            flat[at] = {f"_{put(k)}": put(v) for k, v in value.items()}
        elif isinstance(value, list):
            flat[at] = [put(v) for v in value]
        return at

    put({"loaderData": {"root": {"theme": None}, "te013-splat": {"title": "box", "content": content}}, "actionData": None})
    data = json.dumps(flat) + "\n"
    size = len(data) // chunks + 1
    calls = "".join(f"<script>window.__reactRouterContext.streamController.enqueue({json.dumps(data[i:i + size])});</script>"
                    for i in range(0, len(data), size))
    return f"<html><body>{calls}<script>window.__reactRouterContext.streamController.close();</script></body></html>"


def lines(script, *children, slug="lids", counts=None):
    return script.Page(slug, counts or script.Counts()).lines({"t": "page", "a": {}, "c": list(children)})


def test_the_stream_decodes_to_the_content_tree(script):
    content = {"t": "page", "a": {"bc": None, "deep": [[1, 2.5], ["x", None]]}, "c": [txt("a \u201cquoted\u201d line\nwith </b> in it")]}
    for chunks in (1, 3):
        assert script.page_content(page_html(content, chunks), Counter()) == content
    lost = Counter()
    flat = [{"_1": 2, "_3": 4, "_5": 6, "_7": -1}, "when", ["D", 123], "what", ["Z", 9], "list", [1, -7], "none"]
    assert script.resolve(flat, lost) == {"when": 123, "what": None, "list": ["when", None], "none": None} and lost == {"Z": 1}
    for broken in ("<html></html>", page_html(content).replace("[{", "[", 1), page_html(None)):
        with pytest.raises(script.GuideError, match="cannot be decoded"):
            script.page_content(broken, Counter())


def test_text_keeps_reading_order_paragraphs_lists_and_anchors(script):
    br = {"it": "br"}
    counts = script.Counts()
    bullets = {"it": "ul", "c": [{"it": "li", "c": [tx("one")]}, {"it": "li", "c": [tx("two")]}]}
    out = lines(script, box(txt("before")),
                box(txt(sp("first ", {"it": "sp", "c": [tx("nested")]}, br, "goes on", br, br, "second")), id="8.2.3-envelope"),
                box(txt(bullets, {"it": "blink", "c": [tx("kept")]}), id="215-screen"),
                {"t": "marquee", "c": [txt("inside")]}, counts=counts)
    assert out == ["before", "--- 8.2.3-envelope ---", "first nested goes on", "second", "- one", "- two", "kept", "inside"]
    assert counts.inline_lost == {"blink": 1} and counts.nodes_lost == {"marquee": 1} and counts.nodes["txt"] == 4
    assert "blink 0/1" in counts.report() and "marquee 0/1" in counts.report()


def test_images_have_their_name_or_say_that_they_have_none(script):
    counts = script.Counts()
    out = lines(script, box(box(txt("hold"), w=px(50)), box(svg(name="SHIFT.svg"), w=px(30)), box(txt("and"), w=px(50)), box(svg(), w=px(30))),
                box(svg(name="Frame 150-3.svg")), box(svg(alt="a lid")), box(box(svg()), id="arrow"), counts=counts)
    assert out == ["hold [SHIFT] and [image]", "[image]", "[a lid]", "[arrow]"]
    assert counts.images_unnamed == 2 and counts.images_named == {"SHIFT": 1, "a lid": 1, "arrow": 1}


def test_short_cells_side_by_side_are_one_line(script):
    long = "this is a paragraph and not a cell, " * 4
    path = box(box(txt("mid"), w=px(40)), box(svg(), w=px(20), id="arrow"), box(txt("off"), w=px(40)), w=px(200), ln={"b": True})
    table = box(box(cell("code"), cell("path"), cell("")), box(cell("100"), path, cell("clock off")))
    assert lines(script, table) == ["code | path | ", "100 | mid [arrow] off | clock off"]
    assert lines(script, box(box(txt("left"), w=px(400)), box(txt(long), w=px(400)))) == ["left", long.strip()]
    assert lines(script, box(cell("one", 600), cell("two", 600))) == ["one", "two"], "too wide to stand side by side"
    columns = [cell("mode", height=80), cell("clock")], [cell("default"), cell(""), cell("sent")], [cell("1"), cell("2"), cell("x")]
    assert lines(script, box(*(box(*cells, w=px(200)) for cells in columns))) == ["mode | default | 1", "mode |  | 2", "clock | sent | x"], "a table made of columns"


def test_a_copied_section_id_gives_way_to_the_printed_number(script):
    def heading(number, title, **a):
        return box(box(txt(number), w=px(65)), box(txt(title), w=px(600)), **a)
    counts = script.Counts()
    assert lines(script, heading("((8))", "lid modes!", id="1.3-hinges"), box(heading("8.1", "oak"), id="8.1-oak"), counts=counts) == [
        "--- 8-lid-modes ---", "((8)) | lid modes!", "--- 8.1-oak ---", "8.1 | oak"]
    assert counts.renamed == [("lids", "1.3-hinges", "8-lid-modes")]


def test_what_phones_show_again_is_left_out(script):
    phone, desktop = {"dc": True, "dcm": True}, {"dc": True, "dcd": True}
    both = [{"t": "cond", "a": phone, "c": [txt("open the lid")]}, {"t": "cond", "a": desktop, "c": [txt("open the lid"), txt("slowly")]}]
    counts = script.Counts()
    assert lines(script, box(*both), counts=counts) == ["open the lid", "slowly"] and sum(counts.nodes_lost.values()) == 2
    assert lines(script, box({"t": "cond", "a": phone, "c": [txt("only here")]}, both[1])) == ["only here", "open the lid", "slowly"]


def link(slug, **a):
    return box(txt(slug), lnk={"t": "path", "v": f"guides/ep-133/{slug}", "d": {}}, **a)


@pytest.fixture
def saved(script, tmp_path, monkeypatch):
    """A made-up guide of three saved pages; any request fails the test."""
    monkeypatch.setattr(script, "fetch", lambda path: pytest.fail(f"a request for {path}"))
    monkeypatch.setattr(script, "EXPECTED", ["lids", "paint"])
    folder = tmp_path / "html"
    folder.mkdir()
    index = box(txt("the box"), txt("ver 9.9"), link("paint"), link("lids", id="1.-lids"), link("paint", id="2.-paint"))
    for slug, content in {"index": index, "lids": box(txt("a lid"), id="1.1-lid"), "paint": box(txt("green"))}.items():
        (folder / f"{slug}.html").write_text(page_html(content), encoding="utf-8")
    return folder


def test_saved_pages_become_a_text_the_tools_read(script, saved, manual, capsys):
    assert script.main(["--from-html", str(saved), "--out", str(manual)]) == 0
    text = manual.read_text(encoding="utf-8")
    assert text.startswith("# source: https://teenage.engineering/guides/ep-133\n# version: ver 9.9\n# fetched: ") and "# pages: 3\n# format: 1\n" in text
    assert text.endswith("===== PAGE 2 lids =====\n--- 1.1-lid ---\na lid\n\n===== PAGE 3 paint =====\ngreen\n") and "--- 1.-lids" not in text, "the index links to it"
    assert "txt 7/0" in capsys.readouterr().out
    assert srv.get_guide("manual", "1.1") == "[page 2 lids · 1.1-lid]\na lid" and "ver 9.9" in srv.get_guide("manual")


def test_a_page_without_text_or_a_missing_one_writes_nothing(script, saved, tmp_path, capsys):
    out = tmp_path / "guide.txt"
    (saved / "paint.html").write_text(page_html(box(svg(), id="2.1-empty")), encoding="utf-8")
    assert script.main(["--from-html", str(saved), "--out", str(out)]) == 1 and "paint: the page yields no text" in capsys.readouterr().err
    (saved / "paint.html").unlink()
    assert script.main(["--from-html", str(saved), "--out", str(out)]) == 1 and not out.exists()


def test_check_compares_the_versions_and_writes_nothing(script, saved, tmp_path, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(script, "fetch", lambda path: asked.append(path) or (saved / "index.html").read_text(encoding="utf-8"))
    out = tmp_path / "guide.txt"
    assert script.main(["--check", "--out", str(out)]) == 1 and not out.exists() and "no copy" in capsys.readouterr().out
    out.write_text("# version: ver 9.8\n", encoding="utf-8")
    assert script.main(["--check", "--out", str(out)]) == 1 and out.read_text(encoding="utf-8") == "# version: ver 9.8\n"
    printed = capsys.readouterr().out
    assert "ver 9.9" in printed and "ver 9.8" in printed
    out.write_text("# version: ver 9.9\n", encoding="utf-8")
    assert script.main(["--check", "--out", str(out)]) == 0 and asked == ["guides/ep-133"] * 3


def test_a_fetch_asks_for_each_page_once_a_second_apart_and_saves_what_it_got(script, saved, tmp_path, monkeypatch, capsys):
    def contents(folder):
        return {f.name: f.read_text(encoding="utf-8") for f in folder.iterdir()}
    asked, pauses = [], []
    monkeypatch.setattr(script, "fetch", lambda path: asked.append(path) or contents(saved)[path.split("/")[-1].replace("ep-133", "index") + ".html"])
    monkeypatch.setattr(script.time, "sleep", pauses.append)
    monkeypatch.setattr(script, "HTML_DIR", str(tmp_path / "got"))
    monkeypatch.setattr(script, "EXPECTED", ["lids", "paint", "varnish"])
    out = tmp_path / "guide.txt"
    assert script.main(["--out", str(out)]) == 0
    assert asked == ["guides/ep-133", "guides/ep-133/lids", "guides/ep-133/paint"] and pauses == [1.0, 1.0]
    assert contents(tmp_path / "got") == contents(saved)
    assert "no longer links to varnish" in capsys.readouterr().err and "===== PAGE 3 paint =====" in out.read_text(encoding="utf-8")


def test_a_failed_request_is_tried_once_more(script, monkeypatch, capsys):
    tries = []

    def refuse(request, timeout):
        tries.append((request.full_url, timeout))
        raise script.urllib.error.URLError("no route")
    monkeypatch.setattr(script.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    with pytest.raises(script.GuideError, match="no route"):
        script.fetch("guides/ep-133")
    assert tries == [("https://teenage.engineering/guides/ep-133", 30)] * 2
