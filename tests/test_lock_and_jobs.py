"""One call at a time on the device, and long work on a background job: what a second caller is told, what job_status says
while a job runs, when it is done, when it failed, where cancel_job stops it, and what becomes of a call's work when the
client cancels the call or the server ends."""
import threading
import time
from types import SimpleNamespace

import anyio
import pytest
import soundfile as sf
from epsysex.devicelock import DeviceLockError
from epsysex.sysex import EPSysExError
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import ep133 as E
from ko_bridge import library as L
from ko_bridge import server as srv
from ko_bridge.jobs import Cancelled, Jobs, check

from .conftest import finished
from .virtual_ep133 import tone


@pytest.fixture
def crate(tmp_path) -> list[str]:
    paths = [str(tmp_path / f"chop {i}.wav") for i in range(4)]
    for i, path in enumerate(paths):
        sf.write(path, tone(220 * (i + 1), 0.05), 46875, subtype="PCM_16")
    return paths


def test_a_second_call_is_refused_while_one_holds_the_device(virtual_device):
    hold = virtual_device.hold("read_project_archive")
    got = []
    first = threading.Thread(target=lambda: got.append(srv.describe_project(1)))
    first.start()
    assert hold.reached.wait(5)
    with pytest.raises(ToolError, match="busy with another call"):
        srv.describe_sound(600)
    assert virtual_device.names() == ["read_project_archive"], "the refused call never reached the device"
    st = srv.get_status()
    assert st["device"]["connected"] and "active_project" not in st, "the status answers without the device"
    hold.release()
    first.join(5)
    assert got[0]["project"] == 1 and srv.describe_sound(600)["slot"] == 600, "free again afterwards"


def test_a_call_refused_because_of_a_job_names_the_job(virtual_device):
    hold = virtual_device.hold("read_project_archive", after=2)
    started = srv.backup_device(wait=False)
    assert started["status"] == "running" and started["kind"] == "backup_device" and hold.reached.wait(5)
    with pytest.raises(ToolError) as ex:
        srv.select_project(9)
    for part in ("busy with job", started["job_id"], "backup_device", "project 3", "cancel_job"):
        assert part in str(ex.value)
    assert virtual_device.active == 2
    assert [j["job_id"] for j in srv.get_status()["jobs_running"]] == [started["job_id"]]
    hold.release()
    assert finished(started["job_id"])["status"] == "done" and srv.select_project(9)["project"] == 9


def test_playback_waits_until_six_seconds_after_the_last_file_operation(virtual_device, monkeypatch):
    slept = []
    now = E.time.monotonic()
    monkeypatch.setattr(srv, "time", SimpleNamespace(monotonic=lambda: now + 2.0, sleep=slept.append))
    monkeypatch.setattr(E, "LAST_FILE_IO", now)
    assert srv._settle(None) == pytest.approx(4.0) and slept == [pytest.approx(4.0)]
    monkeypatch.setattr(E, "LAST_FILE_IO", now - 5.0)
    assert srv._settle(None) == 0.0 and len(slept) == 1
    before = E.time.monotonic()
    E.EP133().active_project()
    assert E.LAST_FILE_IO >= before, "every operation moves the mark"


def test_a_failed_call_lets_go_of_the_device(virtual_device):
    virtual_device.fail_next("read_project_archive", EPSysExError("timed out"))
    with pytest.raises(ToolError, match="EPSysExError: timed out"):
        srv.describe_project(1)
    assert srv.describe_project(1)["project"] == 1


def test_another_process_holding_the_device_is_reported(virtual_device):
    virtual_device.lock_for("another bridge")
    with pytest.raises(ToolError, match="DeviceLockError.*another bridge"):
        srv.describe_project(1)
    assert "another bridge" in srv.get_status()["active_project"]["error"], "the status says so instead of failing"
    virtual_device.lock_for(None)
    assert srv.get_status()["active_project"]["project"] == 2


def test_job_status_reports_the_stage_and_then_the_result_of_a_direct_call(virtual_device):
    hold = virtual_device.hold("read_sound", after=1)
    job_id = srv.backup_device(wait=False)["job_id"]
    assert hold.reached.wait(5)
    st = srv.job_status(job_id)
    assert st["status"] == "running" and st["stage"].startswith("sound 100 (2/7") and st["progress"] < 1 and "result" not in st
    hold.release()
    st = finished(job_id)
    assert (st["status"], st["stage"], st["progress"], st["error"]) == ("done", "finished", 1.0, None)
    direct = srv.backup_device(wait=True)
    assert set(st["result"]) == set(direct) and st["result"]["projects"].keys() == direct["projects"].keys()
    assert st["result"]["sounds"] == direct["sounds"] and [j["job_id"] for j in srv.list_jobs()] == [job_id]
    with pytest.raises(ToolError, match="no job 'job-none'"):
        srv.job_status("job-none")


@pytest.mark.parametrize("error", [EPSysExError("the cable was pulled"), DeviceLockError("the cable was pulled")])
def test_a_job_that_raises_is_reported_as_failed(virtual_device, error):
    virtual_device.fail_next("read_project_archive", error, after=3)
    st = finished(srv.backup_device(wait=False)["job_id"])
    assert (st["status"], st["result"], st["error"]) == ("failed", None, f"{type(error).__name__}: the cable was pulled")
    assert srv.describe_project(1)["project"] == 1, "and has let go of the device"


def test_cancel_stops_a_backup_between_two_sounds(virtual_device, isolated):
    hold = virtual_device.hold("read_sound", after=2)
    job_id = srv.backup_device(wait=False)["job_id"]
    assert hold.reached.wait(5)
    assert srv.cancel_job(job_id)["status"] == "cancelling"
    hold.release()
    st = finished(job_id)
    assert (st["status"], st["error"], st["result"]) == ("cancelled", "cancelled", None)
    assert [c["slot"] for c in virtual_device.calls("read_sound")] == [1, 100, 200], "the sound under way is finished, no other begun"
    root, = [p for p in (isolated / "backups").iterdir() if p.name != "checkpoints"]
    assert root.name.endswith(".partial") and (root / "sounds" / "200.pcm").is_file() and not (root / "manifest.json").exists()


def test_cancel_stops_a_crate_upload_between_two_sounds(virtual_device, crate):
    hold = virtual_device.hold("upload_sound", after=1)
    job_id = srv.upload_sounds(crate, wait=False)["job_id"]
    assert hold.reached.wait(5) and srv.job_status(job_id)["stage"] == "uploading 2/4: chop 1 -> slot 603"
    srv.cancel_job(job_id)
    hold.release()
    st = finished(job_id)
    assert st["error"] is None and st["result"]["slots"] == [602, 603], "what went up is reported"
    assert set(virtual_device.sounds) & set(range(602, 700)) == {602, 603}
    assert L.Library().get(603)["name"] == "chop 1" and L.Library().get(604) is None
    with pytest.raises(ToolError, match="no job"):
        srv.cancel_job("job-none")


# ----------------------------------------------------------------------------- work a call waits for

def test_a_cancelled_call_stops_its_work(virtual_device, isolated):
    """Through the SDK: the client gives the call up while the third project is read, and the backup begins no fourth."""
    hold = virtual_device.hold("read_project_archive", after=2)

    async def go():
        async with Client(srv._server) as c:
            async with anyio.create_task_group() as group:
                group.start_soon(c.call_tool, "backup_device", {"sounds": False, "wait": True})
                while not hold.reached.is_set():
                    await anyio.sleep(0.01)
                assert [(j.kind, j.background) for j in srv.JOBS.running()] == [("backup_device", False)]
                threading.Timer(0.2, hold.release).start()          # the client waits for the thread of the call it gave up
                group.cancel_scope.cancel()
            with anyio.fail_after(5):
                while srv.JOBS.running():
                    await anyio.sleep(0.01)
    anyio.run(go)
    assert len(virtual_device.calls("read_project_archive")) == 3 and not srv._device_lock.locked()


def test_another_call_is_told_what_the_first_one_does(virtual_device):
    hold = virtual_device.hold("read_project_archive")
    first = threading.Thread(target=lambda: srv.backup_device(sounds=False, wait=True))
    first.start()
    assert hold.reached.wait(5)
    with pytest.raises(ToolError, match=r"busy with another call \(backup_device 'backup', project 1"):
        srv.describe_sound(600)
    hold.release()
    first.join(5)


def test_stop_reaches_jobs_and_calls():
    jobs, seen, ready = Jobs(), [], [threading.Event(), threading.Event()]

    def work(i):
        def run(job):
            ready[i].set()
            assert job.cancel.wait(5)
            check(job.cancel)
        return run

    def call():
        try:
            jobs.run("test", "call", 1.0, work(1))
        except Cancelled as e:
            seen.append(str(e))
    job = jobs.start("j1", "test", "job", 1.0, work(0))
    waiting = threading.Thread(target=call)
    waiting.start()
    assert all(r.wait(5) for r in ready)
    assert [j.background for j in jobs.stop()] == [True, False] and jobs.over is False
    waiting.join(5)
    while not job.done:
        time.sleep(0.001)
    assert seen == ["it was stopped before it was done"] and (job.status, job.error) == ("cancelled", "cancelled") and jobs.running() == []


def test_a_job_that_fails_after_a_cancel_is_failed_and_not_cancelled():
    jobs = Jobs()

    def work(job):
        job.cancel.wait(5)
        raise RuntimeError("the scenes could not be put back")
    job = jobs.start("j1", "test", "job", 1.0, work)
    jobs.cancel("j1")
    while not job.done:
        time.sleep(0.001)
    assert job.status == "failed" and "could not be put back" in job.error


def test_the_server_lets_a_write_finish_before_it_ends(virtual_device, monkeypatch):
    hold = virtual_device.hold("write_project_archive")
    monkeypatch.setattr(srv._server, "run", lambda transport: None)
    job_id = srv.write_project(1, {"bpm": 99}, wait=False)["job_id"]
    assert hold.reached.wait(5)
    threading.Timer(0.2, hold.release).start()
    srv.run()
    assert "reload_project" in virtual_device.names() and finished(job_id)["status"] == "done"
    with pytest.raises(ToolError, match="about to end"):
        srv.describe_project(1)
