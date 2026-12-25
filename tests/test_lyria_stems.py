"""Edits of an earlier piece and reference clips in generate_sounds: what exactly reaches Google's client, what is refused
before anything is sent, the ledger, the refusals' advice, and what a piece loses in mono. No request leaves the process."""
import base64
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import config as C
from ko_bridge import gemini_producer as GP
from ko_bridge import library as L
from ko_bridge import sampling as S
from ko_bridge import server as srv

from .test_sampling_offline import SR, BadRequestError, FakeClient, bursts, gapped, ledger, tone

WAV_ANSWER = {"type": "audio", "mime_type": "audio/wav"}
KEY = "AIzaFAKEKEY1234567890"


class Google(FakeClient):
    """The fake client with a Files API: `uploads` are the paths it was given, `calls` the order of everything."""

    def __init__(self, x=None, upload_error=None, stereo=None, **kw):
        super().__init__(x, **kw)
        if stereo is not None:
            buf = io.BytesIO()
            sf.write(buf, stereo.astype(np.float32), SR, format="WAV", subtype="PCM_16")
            self.data = base64.b64encode(buf.getvalue()).decode()
        self.uploads, self.upload_error, self.calls = [], upload_error, []
        self.files = SimpleNamespace(upload=self.upload)

    def upload(self, *, file):
        self.calls.append("upload")
        self.uploads.append(file)
        if self.upload_error:
            raise self.upload_error
        return SimpleNamespace(uri="https://files.example/abc", mime_type="audio/x-wav")

    def create(self, **request):
        self.calls.append("create")
        return super().create(**request)


@pytest.fixture
def clip(tmp_path):
    def make(seconds=7.0, name="groove.wav"):
        path = tmp_path / name
        sf.write(path, np.zeros(int(round(seconds * 8000))), 8000)
        return str(path)
    return make


def details(home) -> list[tuple[float, dict]]:
    return [(row["usd"], row["detail"]) for row in ledger(home)]


# ----------------------------------------------------------------------------- what is sent

@pytest.mark.parametrize("edit, brief, prompt", [
    ("isolate", "the bass guitar.", "Isolate only the bass guitar."),
    ("remove", " electric piano ", "Remove the electric piano across the entire song while keeping everything else unchanged."),
    ("add", "a warm electric bass guitar line that locks to the kick drum.", "Add a warm electric bass guitar line that locks to the kick drum."),
    ("swap", "the Rhodes electric piano for a warm vibraphone.", "Swap the Rhodes electric piano for a warm vibraphone."),
])
def test_an_edit_names_the_earlier_piece_and_says_only_what_changes(isolated, edit, brief, prompt):
    fake = Google(gapped())
    res = S.generate_sounds(brief, "notes", from_piece="int-001", edit=edit, client=fake)
    assert fake.requests == [{"model": "lyria-4", "input": prompt, "response_format": WAV_ANSWER, "previous_interaction_id": "int-001"}] and fake.uploads == []
    assert res["prompt"] == prompt and res["edit_of"] == "int-001" and res["interaction_id"] == "int-123" and "reference" not in res
    assert details(isolated) == [(0.10, {"for": "sounds:notes", "edit_of": "int-001", "interaction_id": "int-123"})]


def test_a_reference_is_uploaded_and_sent_beside_the_prompt(isolated, clip):
    fake, path = Google(gapped()), clip()
    res = S.generate_sounds("a felt piano", "notes", like=path, client=fake)
    prompt = ("Using the tempo, the feel and the sound of this reference, not a song: a felt piano. " + S.SENTENCES["notes"] + " Instrumental only, no vocals.")
    assert fake.uploads == [path] and fake.calls == ["upload", "create"]
    assert fake.requests == [{"model": "lyria-4", "response_format": WAV_ANSWER,
                              "input": [{"type": "text", "text": prompt}, {"type": "audio", "uri": "https://files.example/abc", "mime_type": "audio/x-wav"}]}]
    assert res["prompt"] == prompt and res["reference"] == "groove.wav" and "edit_of" not in res
    assert details(isolated) == [(0.10, {"for": "sounds:notes", "reference": "groove.wav", "interaction_id": "int-123"})], "the name alone, not where it lies"


def test_a_plain_request_is_as_before(isolated):
    fake = Google(gapped())
    res = S.generate_sounds("a bell", "notes", client=fake)
    assert fake.requests == [{"model": "lyria-4", "input": res["prompt"], "response_format": WAV_ANSWER}] and fake.calls == ["create"]
    assert not {"edit_of", "reference"} & set(res) and details(isolated) == [(0.10, {"for": "sounds:notes", "interaction_id": "int-123"})]


def test_verbatim_sends_the_brief_alone_and_skips_the_checks_of_its_words(clip):
    fake = Google(gapped())
    S.generate_sounds("Give me the drums", "notes", from_piece="int-001", edit="isolate", verbatim=True, client=fake)
    S.generate_sounds("My own words", "notes", like=clip(), verbatim=True, client=fake)
    assert fake.requests[0]["input"] == "Give me the drums" and fake.requests[1]["input"][0]["text"] == "My own words"
    res = S.generate_sounds("Make the piano a harp", "notes", from_piece="int-001", edit="swap", verbatim=True, client=fake)
    assert fake.requests[2]["input"] == "Make the piano a harp" and L.Library().get(res["sounds"][0]["id"])["description"] == "Make the piano a harp"


def test_the_tempo_of_a_loop_is_the_references_unless_one_is_given(clip):
    fake, path = Google(bursts(bpm=90.0)), clip()
    res = S.generate_sounds("a dusty groove", "loop", like=path, client=fake)
    S.generate_sounds("a dusty groove", "loop", like=path, bpm=100, client=fake)
    S.generate_sounds("a dusty groove", "loop", like=path, vocals=True, client=fake)
    texts = [r["input"][0]["text"] for r in fake.requests]
    assert "BPM" not in texts[0] and "A steady pattern of 2 bars in 4/4" in texts[0] and "2 bars at 100 BPM in 4/4" in texts[1]
    assert "Instrumental only" in texts[0] and "Instrumental only" not in texts[2]
    assert res["loops"] and not any("BPM was asked for" in s for s in res["asked_vs_measured"]), "the configured tempo was not asked for"


def test_an_edit_is_not_held_to_what_a_new_piece_is_asked_for():
    res = S.generate_sounds("electric piano", "loop", from_piece="int-001", edit="isolate", client=Google(bursts(bpm=90.0)))
    assert res["loops"] and res["asked_vs_measured"] == []
    rest = S.generate_sounds("bass", "hits", from_piece="int-001", edit="remove", client=Google(gapped() + 0.05))
    assert rest["measured"]["share_under_minus_40_dbfs"] < 0.1 and rest["asked_vs_measured"] == []


@pytest.mark.parametrize("edit, brief, first, description", [
    ("isolate", "bass guitar", "bass guitar 1", "bass guitar"),
    ("remove", "the bass guitar", "no bass 1", "what is left of a piece without its bass guitar"),
    ("add", "a soft organ", "soft organ 1", "a piece with a part added: a soft organ"),
    ("swap", "the piano for a soft organ.", "soft organ 1", "a piece with one part swapped: piano for a soft organ"),
    ("swap", "piano FOR the harp for two hands", "harp for two 1", "a piece with one part swapped: piano FOR the harp for two hands"),
])
def test_the_cuts_are_filed_as_what_they_are(edit, brief, first, description):
    res = S.generate_sounds(brief, "notes", from_piece="int-001", edit=edit, client=Google(gapped()))
    assert res["sounds"][0]["name"] == first and L.Library().get(res["sounds"][0]["id"])["description"] == description


# ----------------------------------------------------------------------------- what is not sent

EDITING = {"from_piece": "int-001", "edit": "isolate"}


@pytest.mark.parametrize("bad, says", [
    ({"edit": "isolate"}, "go together"),
    ({"from_piece": "int-001"}, r"\(isolate, remove, add or swap\) go together"),
    ({**EDITING, "edit": "mute"}, "edit must be one of isolate, remove, add, swap"),
    ({**EDITING, "bpm": 90}, "^bpm cannot be given with edit"),
    ({**EDITING, "bars": 4}, "^bars cannot"),
    ({**EDITING, "key": "E minor", "seconds": 30}, "^key, seconds cannot"),
    ({**EDITING, "vocals": True}, "^vocals cannot"),
    ({**EDITING, "verbatim": True, "bpm": 90}, "^bpm cannot"),
    *[({**EDITING, "brief": brief}, 'kind="hits" or kind="loop"') for brief in ("drums", "the drum stem", "Drum kit", "percussion", "hi-hat", "the snare", "KICK", "snares", "hats", "hihats", "the kicks", "cymbals", "toms")],
    *[({**EDITING, "edit": "swap", "brief": brief}, 'joined by "for"') for brief in ("electric piano", "piano, forte", "for a vibraphone", "the for a vibraphone", "electric piano for.")],
])
def test_arguments_that_do_not_go_together_cost_nothing(isolated, bad, says):
    fake = Google(gapped())
    with pytest.raises(ValueError, match=says):
        S.generate_sounds(**{"brief": "bass guitar", "kind": "notes", "client": fake, **bad})
    assert fake.calls == [] and ledger(isolated) == []


def test_only_the_drums_alone_are_refused_here():
    fake = Google(gapped())
    S.generate_sounds("drums", "notes", from_piece="int-001", edit="remove", client=fake)
    S.generate_sounds("a brushed snare", "notes", from_piece="int-001", edit="add", client=fake)
    S.generate_sounds("kitchen marimba", "notes", from_piece="int-001", edit="isolate", client=fake)
    assert len(fake.requests) == 3


def test_like_and_from_piece_cannot_be_combined(isolated, clip):
    fake, path = Google(gapped()), clip()
    with pytest.raises(ValueError, match="like and from_piece cannot be combined"):
        S.generate_sounds("bass guitar", "notes", like=path, client=fake, **EDITING)
    with pytest.raises(ValueError, match="cannot be combined"):
        GP.request_lyria("bass guitar", client=fake, previous_interaction_id="int-001", reference=path)
    assert fake.calls == [] and ledger(isolated) == []


@pytest.mark.parametrize("seconds, taken", [(2.9, False), (3.0, True), (307.0, True), (308.0, False)])
def test_the_length_of_a_clip_is_checked_before_the_upload(isolated, clip, seconds, taken):
    fake, path = Google(gapped()), clip(seconds)
    if taken:
        S.generate_sounds("a bell", "notes", like=path, client=fake)
        assert fake.uploads == [path]
    else:
        with pytest.raises(ValueError, match=f"3 to 307 seconds, and 'groove.wav' lasts {seconds}"):
            S.generate_sounds("a bell", "notes", like=path, client=fake)
        assert fake.calls == [] and ledger(isolated) == []


def test_a_clip_must_be_a_wav_or_mp3_that_can_be_read(isolated, clip, tmp_path):
    fake, broken = Google(gapped()), tmp_path / "broken.wav"
    broken.write_bytes(b"not audio" * 50)
    for path, error, says in ((str(tmp_path / "none.wav"), FileNotFoundError, "no such reference clip"), (clip(name="groove.flac"), ValueError, "WAV or MP3"),
                              (str(broken), ValueError, "cannot be read as audio")):
        with pytest.raises(error, match=says):
            S.generate_sounds("a bell", "notes", like=path, client=fake)
    assert fake.calls == [] and ledger(isolated) == []
    S.generate_sounds("a bell", "notes", like=clip(name="groove.mp3"), client=fake)
    assert fake.calls == ["upload", "create"]


def test_the_limit_refuses_an_edit_and_a_reference_before_the_upload(isolated, clip):
    C.record_spend("lyria", "lyria-4", 1.95)
    fake = Google(gapped())
    for asked in (EDITING, {"like": clip()}):
        with pytest.raises(C.SpendLimitReached):
            S.generate_sounds("bass guitar", "notes", client=fake, **asked)
    assert fake.calls == [] and len(ledger(isolated)) == 1


# ----------------------------------------------------------------------------- refusals and failures

def test_a_refused_edit_says_that_drums_are_made_on_their_own(isolated):
    with pytest.raises(GP.LyriaRefused) as e:
        S.generate_sounds("bass guitar", "notes", client=Google(error=BadRequestError()), **EDITING)
    text = str(e.value)
    assert all(words in text for words in ("of the two together", "kept chords, a melody or a voice", "8 times in 8", "generate them on their own", "not billed")) and "isolated single hits" not in text
    assert details(isolated) == [(0.0, {"for": "sounds:notes", "edit_of": "int-001", "refused": "recitation"})] and not L.Library().records


@pytest.mark.parametrize("code", ["prohibited_content", "recitation", "safety", "blocklist", "content_blocked", "SAFETY"])
def test_the_block_codes_google_documents_are_refusals(isolated, code):
    with pytest.raises(GP.LyriaRefused) as e:
        S.generate_sounds("a bell", "notes", client=Google(error=BadRequestError(code)))
    assert e.value.code == code.lower() and details(isolated) == [(0.0, {"for": "sounds:notes", "refused": code.lower()})]


def test_a_400_with_another_code_is_a_failure_and_no_refusal(isolated):
    with pytest.raises(GP.LyriaError, match="Lyria request failed") as e:
        S.generate_sounds("bass guitar", "notes", client=Google(error=BadRequestError("invalid_argument")), **EDITING)
    assert not isinstance(e.value, GP.LyriaRefused) and "refused" not in str(e.value)
    assert details(isolated) == [(0.0, {"for": "sounds:notes", "edit_of": "int-001", "failed": "BadRequestError"})] and not L.Library().records


def test_a_refused_reference_says_what_the_clip_must_be(isolated, clip):
    path = clip()
    with pytest.raises(GP.LyriaRefused, match="must be purely instrumental") as e:
        S.generate_sounds("a bell", "notes", like=path, client=Google(error=BadRequestError("prohibited_content")))
    assert e.value.code == "prohibited_content"
    with pytest.raises(GP.LyriaRefused, match="without a reference"):
        S.generate_sounds("a drum break", "hits", like=path, client=Google(error=BadRequestError()))
    with pytest.raises(GP.LyriaRefused) as plain:
        S.generate_sounds("a bell", "notes", client=Google(error=BadRequestError("prohibited_content")))
    assert "instrumental" not in str(plain.value)
    assert details(isolated) == [(0.0, {"for": "sounds:notes", "reference": "groove.wav", "refused": "prohibited_content"}),
                                 (0.0, {"for": "sounds:hits", "reference": "groove.wav", "refused": "recitation"}),
                                 (0.0, {"for": "sounds:notes", "refused": "prohibited_content"})]


def test_an_upload_that_fails_costs_nothing_and_asks_for_no_music(isolated, clip, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    fake = Google(gapped(), upload_error=TimeoutError(f"https://example/upload?key={KEY}"))
    with pytest.raises(GP.LyriaError, match="could not be uploaded") as e:
        S.generate_sounds("a bell", "notes", like=clip(), client=fake)
    assert KEY not in str(e.value) and "<GEMINI_API_KEY>" in str(e.value) and fake.calls == ["upload"]
    assert details(isolated) == [(0.0, {"for": "sounds:notes", "reference": "groove.wav", "failed": "TimeoutError"})]


def test_the_key_is_in_no_error_and_in_no_ledger_entry(isolated, clip, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    refusal = BadRequestError()
    refusal.body["error"]["message"] = f"blocked, header {KEY}"
    path = clip()
    for error in (refusal, RuntimeError(f"bad header {KEY}")):
        for asked in (EDITING, {"like": path}):
            with pytest.raises(GP.LyriaError) as e:
                S.generate_sounds("bass guitar", "notes", client=Google(error=error), **asked)
            assert KEY not in str(e.value) and "<GEMINI_API_KEY>" in str(e.value)
    S.generate_sounds("bass guitar", "notes", client=Google(gapped()), **EDITING)
    assert len(ledger(isolated)) == 5 and KEY not in (isolated / "spend.jsonl").read_text()


# ----------------------------------------------------------------------------- mono

def test_what_a_piece_loses_in_mono():
    left = gapped()
    alike = S.generate_sounds("a bell", "notes", client=Google(left))
    assert alike["mono_loss_db"] == 0.0 and "note" not in alike and "-0" not in json.dumps(alike["mono_loss_db"])
    flipped = S.generate_sounds("a bell", "texture", client=Google(stereo=np.stack([left, -0.5 * left], axis=1)))
    assert flipped["mono_loss_db"] == pytest.approx(20 * np.log10(0.25 / np.sqrt(1.25 / 2)), abs=0.06)
    assert "loses 10 dB" in flipped["note"] and "mono=False" in flipped["note"]
    slightly = S.generate_sounds("a bell", "notes", client=Google(stereo=np.stack([left, 0.4 * left], axis=1)))
    assert -1.5 < slightly["mono_loss_db"] < 0 and "note" not in slightly


# ----------------------------------------------------------------------------- the tool and the guide

def _tool(monkeypatch, fake, **arguments):
    monkeypatch.setattr(GP, "_get_client", lambda *a, **k: fake)
    return srv.generate_sounds("bass guitar", "notes", wait=True, **arguments)


def test_the_tool_passes_an_edit_on(monkeypatch):
    fake = Google(gapped())
    assert _tool(monkeypatch, fake, **EDITING)["edit_of"] == "int-001" and fake.requests[0]["previous_interaction_id"] == "int-001"


def test_the_tool_finds_the_file_of_what_like_names(monkeypatch, clip):
    take, path = C.file_path("takes", "take-1.wav"), clip()
    sf.write(take, np.zeros(4 * SR), SR)
    C.write_json(C.file_path("takes", "take-1.json"), {"take_id": "take-1", "wav": take})
    sound = L.Library().import_audio(tone(220, 4.0), SR, "a tone", {})
    fake = Google(gapped())
    for like in ("take-1", sound["id"], path):
        _tool(monkeypatch, fake, like=like)
    assert fake.uploads == [take, sound["source"]["path"], path]


def test_the_tool_refuses_a_like_without_a_file_to_send(monkeypatch):
    L.Library().note_upload(600, (tone(220, 4.0) * 32767).astype("<i2").tobytes(), SR, 1, "a tone", None)
    fake = Google(gapped())
    for like in ("a warm felt piano", "600", "take-9"):
        with pytest.raises((ValueError, ToolError), match="WAV or MP3"):
            _tool(monkeypatch, fake, like=like)
    assert fake.calls == [] and srv.JOBS.running() == []


def test_the_guide_covers_stems_and_references():
    assert all(word in S.GUIDE for word in ("from_piece", "interaction_id", "55 days", "Documented", "Measured by 2026-12-25", "2026-12-24", "Drums alone were refused every time",
                                            "8 of 8", "drumless version", "not built here", "like=",
                                            "3 to 307 seconds", "instrumental", "mono_loss_db", "one more request at the same price"))
    assert all(f'edit="{edit}"' in S.GUIDE for edit in S.EDIT_PROMPTS)
