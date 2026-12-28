"""Committed exposure across explicit global-batch changes."""

from collections.abc import Mapping


def committed_windows(state: Mapping, global_batch: int) -> int:
    """Keep optimizer updates and the data cursor continuous at a batch boundary."""
    step = state["step"]
    start_step = state.get("batch_start_step", 0)
    start_windows = state.get("batch_start_windows", 0)
    if (
        type(global_batch) is not int
        or global_batch < 1
        or any(type(value) is not int or value < 0 for value in (step, start_step, start_windows))
        or start_step > step
    ):
        raise ValueError("invalid committed batch boundary")
    return start_windows + (step - start_step) * global_batch
