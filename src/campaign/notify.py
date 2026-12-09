"""A Windows notification when a campaign ends (done, failed or paused).

Best effort: it never raises and never delays the campaign (PowerShell is started and not waited
for). The text goes through environment variables, never into the PowerShell command itself. No
notification is shown off Windows or while the tests run.
"""
from __future__ import annotations

import os
import subprocess
import sys

# The AppUserModelID of Windows PowerShell: registered on every Windows, so the toast shows
# without installing anything.
_APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
_SCRIPT = (
    "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
    "$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
    "[Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
    "$t = $x.GetElementsByTagName('text');"
    "$null = $t.Item(0).AppendChild($x.CreateTextNode($env:BVN_TOAST_TITLE));"
    "$null = $t.Item(1).AppendChild($x.CreateTextNode($env:BVN_TOAST_BODY));"
    "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('" + _APP_ID + "')"
    ".Show([Windows.UI.Notifications.ToastNotification]::new($x))"
)


def _popen(args: list[str], env: dict) -> None:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, creationflags=flags)


def toast(title: str, body: str) -> bool:
    """Show a Windows notification; True if PowerShell was started."""
    if sys.platform != "win32" or "PYTEST_CURRENT_TEST" in os.environ:
        return False
    env = {**os.environ, "BVN_TOAST_TITLE": title[:120], "BVN_TOAST_BODY": body[:240]}
    try:
        _popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-Command", _SCRIPT], env)
        return True
    except Exception:
        return False
