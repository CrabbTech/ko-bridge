"""`ko-bridge serve` speaks stdio and nothing else: no option, parameter or code path opens a network port. No server is
started here; the server's run is replaced in every test that parses a command line."""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from ko_bridge import cli, server as srv


@pytest.fixture
def runs(monkeypatch):
    """The calls the command line made to the server's run, as (args, kwargs)."""
    calls = []
    monkeypatch.setattr(srv, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    return calls


@pytest.mark.parametrize("options", [["--http"], ["--host", "x"], ["--port", "1"], ["--path-secret", "auto"], ["--public"]],
                         ids=lambda o: o[0])
def test_serve_refuses_network_options(runs, capsys, options):
    with pytest.raises(SystemExit) as e:
        cli.main(["serve", *options])
    assert e.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    assert runs == []


def test_serve_runs_the_server_once_without_arguments(runs):
    assert cli.main(["serve"]) == 0
    assert runs == [((), {})]


def test_run_takes_no_parameters():
    assert not inspect.signature(srv.run).parameters


@pytest.mark.parametrize("module", [cli, srv], ids=["cli", "server"])
@pytest.mark.parametrize("word", ["streamable", "TransportSecuritySettings", "path_secret", "path-secret", "dns_rebinding", "0.0.0.0"])
def test_source_has_no_network_transport(module, word):
    assert word.lower() not in Path(module.__file__).read_text(encoding="utf-8").lower()
