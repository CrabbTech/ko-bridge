# Reference material

The bridge can answer questions about the device from Teenage Engineering's own EP-133 K.O. II guide
(`search_manual`, `get_guide("manual")`). The guide belongs to Teenage Engineering and is not distributed with
ko-bridge: fetch your own copy and the tools pick it up. Without it they say how to get it, and everything else
works as usual.

The guide exists only online, at https://teenage.engineering/guides/ep-133. One command, run from the repository
root, fetches it (about 20 pages, one request a second):

    uv run scripts/fetch-manual.py

| File | What it is |
|---|---|
| `ep-133-guide.txt` | The guide as text, which is what the tools read. Its first lines name the guide's version and the date it was fetched; a `===== PAGE n slug =====` line starts each page and a `--- anchor ---` line each numbered section |
| `ep-133-guide-html/` | The pages as they were fetched. `uv run scripts/fetch-manual.py --from-html docs/reference/ep-133-guide-html` makes the text from them again without the network |

To see whether Teenage Engineering has published a newer version of the guide:

    uv run scripts/fetch-manual.py --check

It prints the version on the guide's cover and the one of the local copy, and exits with 1 when they differ. Run
the first command again to renew the copy.

The guide shows many steps as drawings. The text has a drawing's name in square brackets, or `[image]` where the
guide gives it none; keys are in the text itself, in parentheses, such as `(SHIFT)`.

An installed copy without a checkout reads the same file from `reference/` in `KO_BRIDGE_HOME`
(`~/Music/ko-bridge/reference/` by default); `--out PATH` writes it there.

These files are listed in `.gitignore` so a local copy never ends up in a commit.
