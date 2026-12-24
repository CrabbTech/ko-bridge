"""The guard around the offline tests holds: nothing of the owner's is read, written, opened or called, and the server
runs on the virtual device without a single real client, port or stream being made."""
import os
import socket
import sys
from pathlib import Path

import mido
import pytest
import sounddevice as sd
from epsysex.fileclient import FileClient

from ko_bridge import config as C
from ko_bridge import ep133 as E
from ko_bridge import library as L
from ko_bridge import server as srv

from .conftest import ATTEMPTS, OWNERS_HOME, STREAMS
from .virtual_ep133 import VirtualFileClient


def test_the_server_runs_on_the_virtual_device_and_opens_nothing_real(virtual_device, monkeypatch):
    made = []
    monkeypatch.setattr(FileClient, "__init__", lambda self, *a, **k: made.append((a, k)))
    st = srv.get_status()
    assert st["device"]["connected"] and st["active_project"] == {"fid": 4000, "project": 2}
    assert {s["slot"] for s in srv.list_sounds()["sounds"]} == set(virtual_device.sounds)
    assert srv.describe_project(1)["bpm"] == 126.0
    r = srv.write_project(9, {"pads": [{"group": "A", "pad": "1", "slot": 1}]}, wait=True)
    assert r["identical"] and srv.describe_project(9)["pads"]["A:1"]["slot"] == 1
    assert issubclass(E.FileClient, VirtualFileClient) and not issubclass(E.FileClient, FileClient)
    assert virtual_device.calls("write_project_archive")[0]["project"] == 9
    assert made == [] and ATTEMPTS == [], "no FileClient of epsysex, no MIDI port, no audio stream"


@pytest.mark.parametrize("reach", [
    lambda: E.EP133(),
    lambda: FileClient(input_name="no such port", output_name="no such port", use_lock=False).list_sounds(),
    lambda: mido.open_output("no such port"),
    lambda: mido.open_input("no such port"),
    *[lambda name=name: getattr(sd, name)(device="no such device") for name in STREAMS],
    lambda: socket.create_connection(("127.0.0.1", 9), timeout=0.1),
    lambda: socket.socket().connect(("127.0.0.1", 9)),
], ids=["EP133", "FileClient", "open_output", "open_input", *STREAMS, "create_connection", "connect"])
def test_reaching_for_something_real_fails_the_test(reach):
    with pytest.raises(pytest.fail.Exception, match="an offline test tried to"):
        reach()
    assert len(ATTEMPTS) == 1, "remembered, so an attempt on a background thread fails the test as well"
    ATTEMPTS.clear()


def test_without_the_virtual_device_nothing_is_connected():
    assert mido.get_output_names() == mido.get_input_names() == []
    st = srv.get_status()
    assert st["device"]["connected"] is False and st["device"]["audio_device"] is None and "active_project" not in st
    assert "connect it" in st["device"]["hint"]
    with pytest.raises(Exception, match="not found over USB MIDI"):
        srv.describe_project(1)


def test_the_home_is_the_tests_own(isolated, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_SECRETS_REPORT", None)
    assert Path(C.HOME) == isolated and tmp_path in isolated.parents and not isolated.exists()
    assert Path(os.path.expanduser("~")).is_relative_to(tmp_path)
    assert C.load_secrets(environ={})["file"] is None
    assert L.Library().records == {} and Path(L.index_path()).is_relative_to(isolated)


def test_no_module_still_holds_a_path_into_the_owners_home():
    """Paths made from the home when a module was imported: module globals and the defaults of functions."""
    def texts(value):
        if isinstance(value, (str, Path)):
            yield str(value)
        elif isinstance(value, (tuple, list, set, frozenset)):
            for v in value:
                yield from texts(v)
        elif isinstance(value, dict):
            yield from texts(tuple(value.values()))

    held = []
    for module_name, module in list(sys.modules.items()):
        if module_name.split(".")[0] != "ko_bridge":
            continue
        for name, value in vars(module).items():
            if name.startswith("__"):
                continue
            defaults = (getattr(value, "__defaults__", None) or (), getattr(value, "__kwdefaults__", None) or {})
            if any(t.startswith(OWNERS_HOME) for t in texts((value, *defaults))):
                held.append(f"{module_name}.{name}")
    assert held == []
