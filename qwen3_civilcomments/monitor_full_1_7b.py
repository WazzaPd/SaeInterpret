"""Record the long Qwen3-1.7B SAE run's status until it finishes or stops."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import time


COUNT = re.compile(r"Counted ([\d,]+) packed training tokens")
TOTAL = re.compile(r"Full training split: ([\d,]+) packed tokens")
TRAIN = re.compile(r"(\d+)/(\d{7,})")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def read_tail(path: Path, size: int = 200_000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - size))
        return stream.read().decode("utf-8", errors="replace")


def status(results: Path) -> tuple[str, str, bool]:
    pid = int((results / "train-1.7b-full.pid").read_text().strip())
    log = read_tail(results / "train-1.7b-full.log")
    exit_path = results / "train-1.7b-exit-code.txt"
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    count = COUNT.findall(log)
    total = TOTAL.findall(log)
    train = TRAIN.findall(log)
    is_alive = alive(pid)

    if exit_path.exists():
        code = int(exit_path.read_text().strip())
        weights = results / "sae/sae_weights.safetensors"
        stage = "finished successfully" if code == 0 and weights.is_file() else f"failed (exit code {code})"
        terminal = True
    elif not is_alive:
        stage = "stopped unexpectedly; no exit status recorded"
        terminal = True
    elif train:
        done, target = map(int, train[-1])
        stage = f"training SAE: {done:,} / {target:,} tokens ({done / target:.1%})"
        terminal = False
    elif "Waiting for a GPU" in log:
        stage = "waiting for a GPU with enough free memory"
        terminal = False
    elif total:
        stage = f"counted {total[-1]} training tokens; preparing model"
        terminal = False
    elif count:
        stage = f"counting dataset: {count[-1]} packed tokens counted"
        terminal = False
    else:
        stage = "starting dataset count"
        terminal = False
    report = f"Updated: {now}\nStatus: {stage}\nProcess: {pid} ({'running' if is_alive else 'not running'})\n"
    return stage, report, terminal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("interval must be positive")
    results = args.results.expanduser().resolve()
    report_path = results / "train-1.7b-status.txt"
    event_path = results / "train-1.7b-events.log"
    last_stage = None
    while True:
        stage, report, terminal = status(results)
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(report)
        temporary.replace(report_path)
        if stage != last_stage:
            with event_path.open("a") as events:
                events.write(report)
                events.write("\n")
            last_stage = stage
        if terminal:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
