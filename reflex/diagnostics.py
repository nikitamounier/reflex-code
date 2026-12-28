"""Opt-in Python stack snapshots for long-running training workers."""

import os
import sys
import threading
import time
import traceback
from contextlib import contextmanager


def _dump_thread_stacks():
    frames = sys._current_frames()
    frames.pop(threading.get_ident(), None)
    lines = [f"Python thread stacks at {time.time():.6f}\n"]
    for identity, frame in frames.items():
        lines.append(f"Thread {identity:#x}\n")
        lines.extend(traceback.format_stack(frame))
    # Avoid taking the training thread's buffered stderr lock. Frame references
    # are released when this call returns, before the next sampling interval.
    os.write(2, "".join(lines).encode(errors="replace"))


@contextmanager
def periodic_stack_dumps(interval):
    if interval is None:
        yield
        return
    stop = threading.Event()

    def sample():
        while not stop.wait(interval):
            _dump_thread_stacks()

    worker = threading.Thread(target=sample, name="training-stack-sampler", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=1)
