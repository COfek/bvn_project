"""The notice at the end of a campaign (src/campaign/notify.py) and the launcher's calls to it."""
from src.campaign import launcher, notify, status
from tests.test_campaign_launcher import fake, spec_at


def test_toast_passes_text_through_the_environment(monkeypatch):
    calls = []
    monkeypatch.setattr(notify, "_popen", lambda args, env: calls.append((args, env)))
    monkeypatch.setattr(notify.sys, "platform", "win32")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert notify.toast("my_campaign: done", "6 of 6 steps; it's \"quoted\" & $(odd)")
    args, env = calls[0]
    assert args[0] == "powershell.exe" and "$(odd)" not in " ".join(args)
    assert env["BVN_TOAST_TITLE"] == "my_campaign: done" and "$(odd)" in env["BVN_TOAST_BODY"]


def test_no_toast_during_tests_or_off_windows(monkeypatch):
    calls = []
    monkeypatch.setattr(notify, "_popen", lambda args, env: calls.append(args))
    assert notify.toast("t", "b") is False                     # PYTEST_CURRENT_TEST is set
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(notify.sys, "platform", "linux")
    assert notify.toast("t", "b") is False and calls == []


def test_toast_never_raises(monkeypatch):
    def boom(args, env):
        raise OSError("no powershell")
    monkeypatch.setattr(notify, "_popen", boom)
    monkeypatch.setattr(notify.sys, "platform", "win32")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert notify.toast("t", "b") is False


def test_launcher_tells_at_the_end(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "SAMPLE_S", 0.05)
    told = []
    monkeypatch.setattr(launcher.notify, "toast", lambda title, body: told.append((title, body)) or True)
    p = spec_at(tmp_path, [fake(tmp_path, "a"), fake(tmp_path, "bad", code=2)])
    assert launcher.run_campaign(str(p)) == 1
    assert told == [("Campaign t failed", "1 of 2 steps done; failed: bad")]
    (tmp_path / status.PAUSE).write_text("", encoding="utf-8")
    launcher.run_campaign(str(p))
    assert told[-1] == ("Campaign t paused", "1 of 2 steps done; resume it in BvN Lab (Runs)")
