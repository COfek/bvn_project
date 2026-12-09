"""A stand-in step for the launcher's tests: prints progress, sleeps, exits with a given code.

    python -m src.campaign._fake_step <seconds> <exit code> [marker]
With a marker path, the first run creates the marker and exits with the code; later runs exit 0.
"""
import sys
import time
from pathlib import Path

secs, code = float(sys.argv[1]), int(sys.argv[2])
marker = Path(sys.argv[3]) if len(sys.argv) > 3 else None
print("INFO Progress: 1/2 matrices processed (50%)", flush=True)
time.sleep(secs)
print("INFO Progress: 2/2 matrices processed (100%)", flush=True)
if marker is not None:
    if marker.exists():
        sys.exit(0)
    marker.write_text("x")
sys.exit(code)
