import argparse
import sys

from src.campaign.launcher import run_campaign, start_detached

ap = argparse.ArgumentParser(prog="python -m src.campaign", description="Run a campaign spec (JSON), or the queue.")
ap.add_argument("spec", nargs="?")
ap.add_argument("--start", action="store_true", help="start detached and return")
ap.add_argument("--resume", action="store_true", help="clear a pause first")
ap.add_argument("--queue", action="store_true", help="run the campaign queue (.bvn_lab/queue.json) in order")
a = ap.parse_args()
if a.queue:
    from src.campaign.queue import run_queue
    sys.exit(run_queue())
if not a.spec:
    ap.error("give a spec, or --queue")
if a.start:
    print(f"started, pid {start_detached(a.spec, resume=a.resume)}")
    sys.exit(0)
sys.exit(run_campaign(a.spec, resume=a.resume))
