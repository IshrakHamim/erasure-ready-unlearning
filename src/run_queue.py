"""GPU job runner: runs the commands in results/queue.txt top to bottom (priority order), one at a time.
- Lines starting with '#' are skipped; a line is marked done in results/queue_done.txt when its command exits 0
  (experiments are themselves idempotent, so re-running a finished one is cheap).
- Obeys results/PAUSE: stops before starting a job, and jobs stop themselves at the next epoch.
- Re-reads the queue after every job, so new lines can be appended while it runs.
Start detached:  nohup .venv/bin/python -m src.run_queue > logs/queue_runner.log 2>&1 & echo $! >> results/.pids
"""
import shlex
import subprocess
import sys
import time

from src.common import PAUSE_FILE, ROOT

QUEUE = ROOT / "results" / "queue.txt"
DONE = ROOT / "results" / "queue_done.txt"


def pending():
    done = set(DONE.read_text().splitlines()) if DONE.exists() else set()
    lines = [l.strip() for l in QUEUE.read_text().splitlines()] if QUEUE.exists() else []
    return [l for l in lines if l and not l.startswith("#") and l not in done]


def main():
    while True:
        if PAUSE_FILE.exists():
            print(time.strftime("%H:%M"), "PAUSE set: runner exits", flush=True); return
        todo = pending()
        if not todo:
            print(time.strftime("%H:%M"), "queue empty: runner exits", flush=True); return
        cmd = todo[0]
        name = "".join(ch if ch.isalnum() else "_" for ch in cmd)[-80:]
        print(time.strftime("%H:%M"), "START", cmd, flush=True)
        with open(ROOT / "logs" / f"job_{name}.log", "a") as f:
            rc = subprocess.call(shlex.split(cmd), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        print(time.strftime("%H:%M"), f"END rc={rc}", cmd, flush=True)
        if rc == 0 and not PAUSE_FILE.exists():
            with open(DONE, "a") as f:
                f.write(cmd + "\n")
        elif rc != 0 and not PAUSE_FILE.exists():
            print("job failed; moving it to the end is NOT automatic — skipping it this run", flush=True)
            with open(DONE, "a") as f:
                f.write(cmd + "\n")
            with open(ROOT / "results" / "queue_failed.txt", "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M')} rc={rc} {cmd}\n")


if __name__ == "__main__":
    sys.exit(main())
