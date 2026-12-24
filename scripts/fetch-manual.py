# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Fetch Teenage Engineering's EP-133 K.O. II guide and write the text file that search_manual and get_guide("manual") read.

The guide exists only online and is not distributed with ko-bridge. From a checkout:

    uv run scripts/fetch-manual.py                    fetch every page (about 20 requests, one a second)
    uv run scripts/fetch-manual.py --check            has the guide's version changed since the local copy was made?
    uv run scripts/fetch-manual.py --from-html DIR    make the text again from saved pages, without the network

The pages land in docs/reference/ep-133-guide-html/ and the text in docs/reference/ep-133-guide.txt (--out PATH writes it
elsewhere), both ignored by git. In the text a "===== PAGE <n> <slug> =====" line starts each page and a "--- <anchor> ---"
line each numbered section; a table row is one line with " | " between its cells; an image is its name in square brackets,
or [image] when the guide does not name it. What could not be carried over is counted and printed at the end.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

SITE, GUIDE = "https://teenage.engineering/", "guides/ep-133"
REFERENCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "reference")
HTML_DIR, OUT = os.path.join(REFERENCE, "ep-133-guide-html"), os.path.join(REFERENCE, "ep-133-guide.txt")
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"
PAUSE_S, TIMEOUT_S = 1.0, 30
FORMAT = 1
# The pages known when this was written. The list that is fetched comes from the index page; this one only warns.
EXPECTED = ("whats-new hardware-overview power-on screen buttons-and-combos guide-conventions workflow get-started modes play-and-record "
            "functions effects how-to system erase-drive tech-specs credits warnings-warranty-fcc software-licenses").split()

ENQUEUE = "streamController.enqueue("
ROW_PX = 890                                                          # the guide's content width, laid out in 12 columns
CELL_CHARS, PLAIN_CELL_CHARS = 90, 42                                 # a longer text beside another one is a paragraph, not a cell (with, without borders)
ANCHOR = re.compile(r"(\d{1,2}(?:\.\d{1,2})*)\.?-\S")                 # "8.2.3-envelope", "1.-hardware-overview"; not "215-screen", a width
PRINTED_NUMBER = re.compile(r"\(*(\d{1,2}(?:\.\d{1,2})*)\.?\)*")      # "8.2.3", "4.", "((8))"
DRAWING_NAME = re.compile(r"(frame|group|vector|layer|image|asset|rectangle|untitled|original)?[\W\d_]*", re.I)   # a drawing program's own names
VERSION = re.compile(r"\bver(?:sion)?\.?\s*\d[\w.]*", re.I)


class GuideError(Exception):
    """The guide could not be fetched or read."""


# ------------------------------------------------------------------ the page's data

def resolve(flat: list, lost: Counter):
    """The value a React Router stream stands for. Element 0 is the root; the values of a dict and the elements of a list are
    indexes into `flat`, a dict's key "_12" is the string at index 12, and a negative index is undefined or null."""
    memo: dict[int, object] = {}

    def at(i: int):
        if i < 0:
            return None
        if i in memo:
            return memo[i]
        value = flat[i]
        if isinstance(value, dict):
            out = memo[i] = {}
            for key, ref in value.items():
                out[flat[int(key[1:])]] = at(ref)
            return out
        if isinstance(value, list):
            if value and isinstance(value[0], str):                   # typed: a date, a URL and a big number hold their value, others are not needed
                if value[0] in ("D", "U", "B"):
                    return value[1]
                lost[value[0]] += 1
                return None
            out = memo[i] = []
            out.extend(at(ref) for ref in value)
            return out
        return value

    return at(0)


def page_content(html: str, lost: Counter) -> dict:
    """The content tree of one page, from the data its scripts hand to the page."""
    chunks, at = [], html.find(ENQUEUE)
    try:
        while at >= 0:
            chunk, end = json.JSONDecoder().raw_decode(html, at + len(ENQUEUE))
            chunks.append(chunk)
            at = html.find(ENQUEUE, end)
        root = resolve(json.loads("".join(chunks).split("\n", 1)[0]), lost)
        return next(r["content"] for r in root["loaderData"].values() if isinstance(r, dict) and r.get("content"))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, StopIteration) as e:
        raise GuideError(f"the page's data stream cannot be decoded ({type(e).__name__}: {e})") from e


def _dicts(node):
    """Every dict of a tree in reading order."""
    if isinstance(node, dict):
        yield node
    for child in node.values() if isinstance(node, dict) else node if isinstance(node, list) else ():
        yield from _dicts(child)


def page_links(content: dict) -> list[str]:
    """The guide's sub-pages in its own order: as the numbered index lists them, then the ones linked from elsewhere on the page."""
    def slugs(node):
        for d in _dicts(node):
            target = d["lnk"].get("v") if isinstance(d.get("lnk"), dict) else None
            m = re.match(rf"(?:{re.escape(SITE)}|/)?{GUIDE}/([\w-]+)", target) if isinstance(target, str) else None
            if m:
                yield m[1]
    numbered = [d for d in _dicts(content) if isinstance(d.get("id"), str) and ANCHOR.match(d["id"])]
    return list(dict.fromkeys([*slugs(numbered), *slugs(content)]))


# ------------------------------------------------------------------ the text

@dataclass
class Line:
    text: str
    kind: str = "text"                                                # text, row (joined cells), image (nothing names it) or anchor


@dataclass
class Counts:
    """What a conversion met: how many nodes and inline items of each type were rendered, and how many were not."""
    nodes: Counter = field(default_factory=Counter)
    nodes_lost: Counter = field(default_factory=Counter)
    inline: Counter = field(default_factory=Counter)
    inline_lost: Counter = field(default_factory=Counter)
    typed_lost: Counter = field(default_factory=Counter)
    images_named: Counter = field(default_factory=Counter)
    images_unnamed: int = 0
    links: int = 0
    renamed: list = field(default_factory=list)

    def report(self) -> str:
        def table(rendered: Counter, lost: Counter) -> str:
            return ", ".join(f"{t} {rendered[t]}/{lost[t]}" for t in sorted({*rendered, *lost}, key=str)) or "none"
        out = [f"node types, rendered/not rendered: {table(self.nodes, self.nodes_lost)}",
               f"inline types, rendered/not rendered: {table(self.inline, self.inline_lost)}",
               f"typed values of the stream not decoded: {table(Counter(), self.typed_lost)}",
               f"images: {sum(self.images_named.values())} named, {self.images_unnamed} unnamed ([image] in the text)",
               "  named: " + (", ".join(f"[{n}] {c}" for n, c in self.images_named.most_common()) or "none"),
               f"link targets not shown (the linked words are): {self.links}",
               f"section ids copied from another section, written as the heading prints them or left out: {len(self.renamed)}"]
        return "\n".join(out + [f"  {slug}: {was} -> {now}" for slug, was, now in self.renamed])


def _width(node: dict) -> float | None:
    """How wide a node is laid out; None when it takes the whole width."""
    width = (node.get("a") or {}).get("w") if node.get("t") == "box" else None
    if not isinstance(width, dict) or not isinstance(width.get("v"), (int, float)):
        return None
    return width["v"] if width.get("u") == "u" else width["v"] * ROW_PX / 12


def _bordered(node: dict) -> bool:
    return bool((node.get("a") or {}).get("ln"))


def _numbered_ids(content: dict) -> set[str]:
    return {d["id"].strip() for d in _dicts(content) if isinstance(d.get("id"), str) and ANCHOR.match(d["id"])}


class Page:
    """Turns one page's content tree into lines. `copied` are the section ids that several pages carry."""

    def __init__(self, slug: str, counts: Counts, copied: frozenset[str] = frozenset()):
        self.slug, self.counts, self.copied = slug, counts, copied
        self.stacks: dict[int, list[tuple[float, str]]] = {}          # by id() of a box: the height and text of the cells stacked in it

    def lines(self, content: dict) -> list[str]:
        out, last = [], None
        for line in self.node(content, ROW_PX):
            if line.kind == "anchor":
                number = ANCHOR.match(line.text)[1]
                if number == last:                                    # a box and the heading in it often both carry the section's id
                    continue
                last = number
                out.append(f"--- {line.text} ---")
            else:
                last = None
                out.append(line.text)
        return out

    # inline items
    def paragraphs(self, items) -> list[str]:
        """The lines of a text node. Its top-level items stand on lines of their own; inside one a single break is a space (the
        guide breaks lines in the middle of sentences) and two are a new paragraph."""
        return [line for item in items or [] for part in re.split(r"\n\s*\n|\r", self.inline(item)) if (line := " ".join(part.split()))]

    def inline(self, item) -> str:
        if not isinstance(item, dict):
            self.counts.inline_lost[type(item).__name__] += 1
            return ""
        kind, children = item.get("it"), item.get("c") or []
        known = kind in ("tx", "br", "sp", "lnk", "ul", "ol", "li")
        (self.counts.inline if known else self.counts.inline_lost)[kind] += 1
        self.counts.links += bool(item.get("lnk"))
        if kind == "tx":
            return item.get("tx") or ""
        if kind == "br":
            return "\n"
        if kind in ("ul", "ol"):
            bullets = (f"{n}. " if kind == "ol" else "- " for n in range(1, len(children) + 1))
            return "\r" + "".join(f"{b}{self.inline(c).strip()}\r" for b, c in zip(bullets, children))
        return "".join(map(self.inline, children))

    # nodes
    def node(self, node: dict, avail: float) -> list[Line]:
        kind, a = node.get("t"), node.get("a") or {}
        known = kind in ("page", "box", "txt", "svg", "cond", "embed")
        (self.counts.nodes if known else self.counts.nodes_lost)[kind] += 1
        self.counts.links += bool(a.get("lnk"))
        if kind == "txt":
            return [Line(p) for p in self.paragraphs(a.get("c"))]
        if kind == "svg":
            return [self.image(a)]
        if kind == "embed":
            return [Line(f"[{a.get('type') or 'embedded page'} {a.get('id') or ''}".rstrip() + "]")]
        width = _width(node)
        lines, parts = self.children(node.get("c") or [], avail if width is None else min(avail, width))
        heights = [(part.get("a") or {}).get("h") for part, _ in parts]
        texts = [" ".join(line.text for line in ls) for _, ls in parts]
        if (len(parts) > 1 and all(_bordered(part) and len(text) <= CELL_CHARS for (part, _), text in zip(parts, texts))
                and all(isinstance(h, dict) and h.get("u") == "u" for h in heights)):
            self.stacks[id(node)] = [(h["v"], text) for h, text in zip(heights, texts)]
        return self.box(node, a, lines) if kind == "box" else lines

    def box(self, node: dict, a: dict, lines: list[Line]) -> list[Line]:
        box_id = a["id"].strip() if isinstance(a.get("id"), str) else ""
        if len(lines) == 1 and lines[0].kind == "image" and re.fullmatch(r"[A-Za-z][A-Za-z -]*", box_id):
            self.counts.images_unnamed -= 1
            return [self.named(box_id.replace("-", " "))]             # the box around one image names it: arrow, previous, next
        if ANCHOR.match(box_id) and not (self.slug == "index" and a.get("lnk")):   # on the index page these are links to the sections
            anchor = self.anchor(box_id, node)
            return [Line(anchor, "anchor"), *lines] if anchor else lines
        return lines

    def anchor(self, box_id: str, node: dict) -> str:
        """The section's id. Headings of the guide were copied with their ids (ten page titles say "1.3-sync-connections"), so an id
        with another number than its heading prints becomes the printed number and title, and a copied one without a number is none."""
        texts = Page(self.slug, Counts()).texts(node)                 # counted on its own: the box itself is rendered elsewhere
        printed = PRINTED_NUMBER.fullmatch(texts[0]) if texts else None
        if printed[1] == ANCHOR.match(box_id)[1] if printed else box_id not in self.copied:
            return box_id
        words = "-".join(re.findall(r"[a-z0-9]+", (texts[1] if len(texts) > 1 else "section").lower()))
        anchor = f"{printed[1]}-{words}" if printed else ""
        self.counts.renamed.append((self.slug, box_id, anchor or "left out"))
        return anchor

    def texts(self, node: dict) -> list[str]:
        """The first two paragraphs under a node."""
        out = []
        for d in _dicts(node):
            if d.get("t") == "txt":
                out += self.paragraphs((d.get("a") or {}).get("c"))
            if len(out) > 1:
                break
        return out[:2]

    def image(self, a: dict) -> Line:
        img = a.get("img") if isinstance(a.get("img"), dict) else {}
        stem = os.path.splitext(img["name"])[0] if isinstance(img.get("name"), str) else ""
        for name in (a.get("tt"), a.get("title"), a.get("alt"), img.get("title"), img.get("alt"), "" if DRAWING_NAME.fullmatch(stem) else stem):
            if isinstance(name, str) and name.strip():
                return self.named(" ".join(name.split()))
        self.counts.images_unnamed += 1
        return Line("[image]", "image")

    def named(self, name: str) -> Line:
        self.counts.images_named[name] += 1
        return Line(f"[{name}]", "named")

    def children(self, nodes: list, avail: float) -> tuple[list[Line], list[tuple[dict, list[Line]]]]:
        """The children's lines, with the ones laid out side by side taken together; and each child with its own lines."""
        parts = [(node, self.node(node, avail)) for node in nodes if not self.phone_only(node)]
        shown = {line.text for _, lines in parts for line in lines}
        for at, node in enumerate(nodes):
            if self.phone_only(node):                                 # left out when what larger screens show beside it says the same
                trial = Counts()
                if {line.text for line in Page(self.slug, trial).node(node, avail) if line.kind == "text"} <= shown:
                    for kind, n in (trial.nodes + trial.nodes_lost).items():
                        self.counts.nodes_lost[f"{kind} (phone version of what is rendered)"] += n
                else:
                    parts.insert(at, (node, self.node(node, avail)))
        out, row, used = [], [], 0.0
        for node, lines in parts:
            width = _width(node)
            if row and (width is None or used + width > avail * 1.03):
                out += self.row(row)
                row, used = [], 0.0
            row.append((node, lines))
            used += avail if width is None else width
        return out + self.row(row), parts

    @staticmethod
    def phone_only(node: dict) -> bool:
        a = node.get("a") or {}
        return node.get("t") == "cond" and bool(a.get("dcm")) and not a.get("dcd")

    def row(self, cells: list[tuple[dict, list[Line]]]) -> list[Line]:
        """Side by side: short texts are the cells of a table row, or words with images between them; anything longer is read
        column by column."""
        stacks = [self.stacks.get(id(node)) for node, lines in cells if lines]
        if len(stacks) > 1 and all(stacks) and len({sum(h for h, _ in stack) for stack in stacks}) == 1:
            return self.grid(stacks)
        bordered = any(_bordered(node) for node, lines in cells if lines)
        filled = [lines for node, lines in cells if lines or (bordered and _bordered(node))]
        lines = [line for cell in filled for line in cell]
        longest = CELL_CHARS if bordered else PLAIN_CELL_CHARS
        if (sum(map(bool, filled)) < 2 or any(len(cell) > 1 for cell in filled) or any(line.kind in ("row", "anchor") for line in lines)
                or any(len(line.text) > longest for line in lines)):
            return lines
        if not bordered and any(line.kind in ("image", "named") for line in lines):
            return [Line(" ".join(line.text for line in lines))]
        return [Line(" | ".join(cell[0].text if cell else "" for cell in filled), "row")]

    @staticmethod
    def grid(stacks: list[list[tuple[float, str]]]) -> list[Line]:
        """A table laid out as columns of stacked cells: one line for each height at which a cell starts, a tall cell's text in every
        line it reaches."""
        columns = []
        for stack in stacks:
            top, column = 0.0, []
            for height, text in stack:
                column.append((top, text))
                top += height
            columns.append(column)
        starts = sorted({top for column in columns for top, _ in column})
        rows = [[next(text for top, text in reversed(column) if top <= y) for column in columns] for y in starts]
        return [Line(" | ".join(row), "row") for row in rows if any(row)]


def cover_version(content: dict) -> str:
    """The version as the cover prints it."""
    m = VERSION.search("\n".join(Page("index", Counts()).lines(content)))
    if not m:
        raise GuideError("the index page prints no version")
    return m[0]


def convert(pages: dict[str, str], fetched: str, counts: Counts) -> str:
    """The text file for pages given as {slug: html}, the index first."""
    contents = {}
    for slug, html in pages.items():
        try:
            contents[slug] = page_content(html, counts.typed_lost)
        except GuideError as e:
            raise GuideError(f"{slug}: {e}") from e
    version, body = cover_version(contents["index"]), []
    on_pages = Counter(i for slug, content in contents.items() if slug != "index" for i in _numbered_ids(content))
    copied = frozenset(i for i, n in on_pages.items() if n > 1)
    for n, (slug, content) in enumerate(contents.items(), 1):
        lines = Page(slug, counts, copied).lines(content)
        if not any(re.sub(r"\[[^\]]*\]|^---.*---$", "", line).strip() for line in lines):
            raise GuideError(f"{slug}: the page yields no text")
        body += ["", f"===== PAGE {n} {slug} =====", *lines]
    head = [f"# source: {SITE}{GUIDE}", f"# version: {version}", f"# fetched: {fetched}", f"# pages: {len(pages)}", f"# format: {FORMAT}",
            "# note: this text belongs to Teenage Engineering; it is a local copy and is not redistributed"]
    return "\n".join(head + body) + "\n"


# ------------------------------------------------------------------ fetching

def fetch(path: str) -> str:
    request = urllib.request.Request(SITE + path, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as reply:
                return reply.read().decode("utf-8")
        except (OSError, UnicodeDecodeError) as e:                    # URLError, a timeout and a dropped connection are all OSError
            if attempt == 2:
                raise GuideError(f"{SITE}{path}: {e}") from e
            print(f"{path}: {e}; trying once more", file=sys.stderr)
            time.sleep(PAUSE_S)
    raise AssertionError("unreachable")


def slugs_of(index_html: str) -> list[str]:
    slugs = [s for s in page_links(page_content(index_html, Counter())) if s != "index"]
    if not slugs:
        raise GuideError("the index page links to no sub-page")
    for slug in EXPECTED:
        if slug not in slugs:
            print(f"warning: the index page no longer links to {slug}", file=sys.stderr)
    return slugs


def fetch_pages() -> dict[str, str]:
    pages = {"index": fetch(GUIDE)}
    for slug in slugs_of(pages["index"]):
        time.sleep(PAUSE_S)
        pages[slug] = fetch(f"{GUIDE}/{slug}")
        print(f"fetched {slug} ({len(pages[slug])} characters)")
    return pages


def read_pages(folder: str) -> dict[str, str]:
    def read(slug: str) -> str:
        with open(os.path.join(folder, slug + ".html"), encoding="utf-8") as f:
            return f.read()
    index = read("index")
    return {"index": index} | {slug: read(slug) for slug in slugs_of(index)}


def header_value(path: str, key: str) -> str | None:
    """A value of an existing text file's header; None without the file or the line."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        m = re.search(rf"^# {key}: (.*)$", f.read(2000), re.M)
    return m[1].strip() if m else None


def check(out: str) -> int:
    online, local = cover_version(page_content(fetch(GUIDE), Counter())), header_value(out, "version")
    print(f"online: {online}\nlocal:  {local or 'no copy'} ({out})")
    return 0 if online == local else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", metavar="PATH", default=OUT, help="the text file to write (or, with --check, to compare)")
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--from-html", metavar="DIR", help="make the text from the pages saved in DIR; no network")
    how.add_argument("--check", action="store_true", help="compare the guide's version with the local copy's; exit 1 when they differ")
    args = parser.parse_args(argv)
    counts = Counts()
    try:
        if args.check:
            return check(args.out)
        if args.from_html:
            pages = read_pages(args.from_html)
            fetched = datetime.date.fromtimestamp(os.path.getmtime(os.path.join(args.from_html, "index.html")))
        else:
            pages, fetched = fetch_pages(), datetime.date.today()
            os.makedirs(HTML_DIR, exist_ok=True)
            for slug, html in pages.items():
                with open(os.path.join(HTML_DIR, slug + ".html"), "w", encoding="utf-8") as f:
                    f.write(html)
        text = convert(pages, fetched.isoformat(), counts)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    except (GuideError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {len(pages)} pages, {len(text)} characters, {text.count(chr(10))} lines to {args.out}")
    print(counts.report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
