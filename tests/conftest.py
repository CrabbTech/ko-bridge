"""Functional tests only, in three kinds.

Offline (every test without a marker): nothing of the owner's can be reached. The bridge's home is a folder of the
test's own that does not exist yet, and opening the EP-133, a MIDI port, an audio stream or a network connection fails
the test. A test that asks for the `virtual_device` fixture finds an EP-133 made of software (virtual_ep133.py).

`device`: needs the EP-133. It skips cleanly when the instrument is not connected over USB, and also when
KO_BRIDGE_DEVICE_TESTS=1 is not set, because several sessions and apps drive the same hardware at once and a device run
must be an explicit choice. Writes go to the scratch project (KO_BRIDGE_SCRATCH_PROJECT, default 9, a slot the owner
declared expendable) and to free sound slots from 600 up; what a test changed is put back when it ends, but a pattern it
added stays in the slot, because no write removes one. The real KO_BRIDGE_HOME is used so checkpoints of real writes are kept.

`paid`: sends a real request to Gemini. Without KO_BRIDGE_PAID_TESTS=1 the key is removed from the test process and the
secrets files are not consulted, so any cloud path raises GeminiUnavailable instead of calling out.
"""
from __future__ import annotations

import os
import socket
import threading
import time

import mido
import pytest
import sounddevice as sd
from epsysex.fileclient import FileClient

from ko_bridge import cli
from ko_bridge import config as C
from ko_bridge import ep133 as E
from ko_bridge import server as srv
from ko_bridge.audio import find_audio_input
from ko_bridge.jobs import Jobs
from ko_bridge.midi import find_port

from .virtual_ep133 import VirtualEP133

SCRATCH = int(os.environ.get("KO_BRIDGE_SCRATCH_PROJECT", "9"))
DEVICE_OPT_IN = "KO_BRIDGE_DEVICE_TESTS"
PAID_OPT_IN = "KO_BRIDGE_PAID_TESTS"
OWNERS_HOME = C.HOME        # the home of whoever runs the tests, before a test gets its own
STREAMS = ("Stream", "InputStream", "OutputStream", "RawStream", "RawInputStream", "RawOutputStream")
ATTEMPTS: list[str] = []    # what the current offline test tried to reach; kept because a job thread swallows its failure


# ----------------------------------------------------------------------------- device and paid tests

def device_present() -> bool:
    return find_port(mido.get_output_names(), "EP-133") is not None and find_audio_input("EP-133") is not None


def device_allowed() -> bool:
    """The device may be used by this test run: opted in AND connected."""
    return os.environ.get(DEVICE_OPT_IN) == "1" and device_present()


def _device_skip_reason() -> str:
    if os.environ.get(DEVICE_OPT_IN) != "1":
        return f"device tests run only with {DEVICE_OPT_IN}=1 (several bridge processes share the hardware)"
    return "EP-133 not connected over USB (MIDI and audio)"


def pytest_collection_modifyitems(items):
    """The ports are only listed when the run opted in and holds a device test."""
    device = [item for item in items if item.get_closest_marker("device")]
    if device and not device_allowed():
        for item in device:
            item.add_marker(pytest.mark.skip(reason=_device_skip_reason()))
    if os.environ.get(PAID_OPT_IN) != "1":
        for item in items:
            if item.get_closest_marker("paid"):
                item.add_marker(pytest.mark.skip(reason=f"paid tests run only with {PAID_OPT_IN}=1"))


@pytest.fixture(scope="session", autouse=True)
def no_paid_calls():
    """Without KO_BRIDGE_PAID_TESTS=1 no test can reach Gemini or Lyria: the key leaves the environment for the whole run
    and config.load_secrets answers from a report that consulted no file."""
    if os.environ.get(PAID_OPT_IN) == "1":
        yield
        return
    saved = {k: os.environ.pop(k) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") if k in os.environ}
    report_before = C._SECRETS_REPORT
    C._SECRETS_REPORT = {"file": None, "loaded": [], "already_set": [], "skipped_lines": 0,
                         "note": f"secrets not consulted by the tests: set {PAID_OPT_IN}=1 to allow paid calls"}
    try:
        yield
    finally:
        C._SECRETS_REPORT = report_before
        os.environ.update(saved)


@pytest.fixture(scope="session")
def scratch() -> int:
    return SCRATCH


# ----------------------------------------------------------------------------- the guard around offline tests

def _refuse(what: str):
    def refuse(*_a, **_k):
        ATTEMPTS.append(f"an offline test tried to {what}")
        pytest.fail(ATTEMPTS[-1])
    return refuse


class _NoFileClient:
    def __init__(self, *_a, **_k):
        _refuse("open the EP-133")()


def _point_home_at(patch: pytest.MonkeyPatch, home: str, users: str, secrets_too: bool = True) -> None:
    """The bridge's home, and every path that was derived from it, or from the user's own home, when a module was imported."""
    patch.setattr(C, "HOME", home)
    patch.setenv("KO_BRIDGE_HOME", home)
    patch.setenv("HOME", users)
    patch.setattr(cli, "CLAUDE_CONFIG", os.path.join(users, "claude_desktop_config.json"))
    if secrets_too:
        files = (os.path.join(home, "secrets.env"),)
        patch.setattr(C, "SECRETS_FILES", files)
        patch.setattr(C.load_secrets, "__defaults__", tuple(files if d == _SECRETS_BEFORE else d for d in C.load_secrets.__defaults__))


_SECRETS_BEFORE = C.SECRETS_FILES
_GUARD = pytest.MonkeyPatch()


def _install_guard(patch: pytest.MonkeyPatch, paid: bool) -> None:
    patch.setattr(E, "FileClient", _NoFileClient)
    patch.setattr(FileClient, "_session", _refuse("open the EP-133"))          # whoever holds epsysex's class itself
    for name in ("open_input", "open_output", "open_ioport"):
        patch.setattr(mido, name, _refuse(f"open a MIDI port (mido.{name})"))
    for name in ("get_input_names", "get_output_names", "get_ioport_names"):
        patch.setattr(mido, name, lambda: [])
    for name in STREAMS:
        patch.setattr(sd, name, _refuse(f"open an audio stream (sounddevice.{name})"))
    patch.setattr(sd, "query_devices", lambda *_a, **_k: [])
    for name in ("_terminate", "_initialize"):                                 # a refresh of the device list restarts PortAudio
        patch.setattr(sd, name, lambda: None)
    if not paid:
        connect = socket.socket.connect

        def local_only(self, address):
            return connect(self, address) if self.family == socket.AF_UNIX else _refuse(f"reach the network ({address})")()
        patch.setattr(socket.socket, "connect", local_only)
        patch.setattr(socket.socket, "connect_ex", local_only)
        patch.setattr(socket, "getaddrinfo", _refuse("reach the network"))
    # until the test's own home is in place, for fixtures that outlive one test: any path under a file fails loudly
    _point_home_at(patch, os.path.join(os.devnull, "a-shared-fixture-needs-a-home-of-its-own"), os.devnull, secrets_too=not paid)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """In place before the first fixture of the test, also one shared by a module; a device test finds everything real."""
    _GUARD.undo()
    if item.get_closest_marker("device") is None:
        _install_guard(_GUARD, paid=item.get_closest_marker("paid") is not None and os.environ.get(PAID_OPT_IN) == "1")


def pytest_unconfigure():
    _GUARD.undo()


@pytest.fixture(autouse=True)
def isolated(request, tmp_path, monkeypatch):
    """The offline test's own home (a path that does not exist yet), a server that has run nothing, and at the end the
    proof that nothing real was asked for, also by a job in the background."""
    if request.node.get_closest_marker("device"):
        yield None
        return
    home = tmp_path / "ko-bridge-home"
    _point_home_at(monkeypatch, str(home), str(tmp_path / "users-home"), secrets_too=request.node.get_closest_marker("paid") is None)
    monkeypatch.setattr(srv, "JOBS", Jobs())
    monkeypatch.setattr(srv, "_device_lock", threading.Lock())
    monkeypatch.setattr(E, "LAST_FILE_IO", 0.0)
    ATTEMPTS.clear()
    yield home
    for job in srv.JOBS.running():
        job.cancel.set()
    deadline = time.monotonic() + 10.0
    while srv.JOBS.running() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not srv.JOBS.running(), "a job of this test is still running"
    assert not ATTEMPTS, ATTEMPTS


@pytest.fixture
def virtual_device(request, isolated, monkeypatch):
    """A seeded VirtualEP133 behind the bridge's client, connected as far as the port and audio device lists show.
    Playing and recording still fail the test: the virtual device has no MIDI input and makes no sound."""
    assert request.node.get_closest_marker("device") is None, "a device test uses the real EP-133"
    device = VirtualEP133.seeded()
    monkeypatch.setattr(E, "FileClient", device.client_class())
    monkeypatch.setattr(E, "time", device.clock)
    monkeypatch.setattr(mido, "get_input_names", lambda: ["EP-133"])
    monkeypatch.setattr(mido, "get_output_names", lambda: ["EP-133"])
    monkeypatch.setattr(sd, "query_devices", lambda *_a, **_k: [{"name": "EP-133", "max_input_channels": 2, "max_output_channels": 2,
                                                                 "default_samplerate": 48000.0}])
    yield device
    device.release_all()


def finished(job_id: str, timeout: float = 10.0) -> dict:
    """The job's status once it has ended."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = srv.job_status(job_id)
        if status["status"] not in ("running", "cancelling"):
            return status
        time.sleep(0.005)
    raise AssertionError(f"job {job_id} did not end in {timeout:g} s: {srv.job_status(job_id)}")
