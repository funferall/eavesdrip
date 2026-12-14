"""Bounded, ordered CPU jobs. Only the caller writes GIS records."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json


def run_jobs(fn, jobs, workers, init=None, args=()):
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        if init:
            init(*args)
        yield from map(fn, jobs)
        return
    # Spawn on Linux too, so Windows behavior is tested. Avoid submitting the
    # entire tile to Executor.map on Python versions without buffersize.
    with ProcessPoolExecutor(
        workers, mp_context=get_context("spawn"), initializer=init, initargs=args
    ) as pool:
        pending = deque()
        for job in jobs:
            pending.append(pool.submit(fn, job))
            if len(pending) >= workers * 4:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def volume_lines(folder):
    """Keep compact JSON bytes, not nested Python geometry, in the writer."""
    lines = {}
    with (Path(folder) / "volumes.jsonl").open("rb") as f:
        for line in f:
            uid = json.loads(line)["PARENT_ID"]
            if uid in lines:
                raise ValueError("duplicate volume " + uid)
            lines[uid] = line
    return lines
