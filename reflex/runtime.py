"""Serialize Python module dispatch while compiled policy work may invoke FX tracing.

FX symbolic tracing temporarily patches nn.Module.__call__ process-wide. A frozen
encoder running in the feature thread can otherwise enter the policy's tracer and
fail with 'module is not installed as a submodule'. This guard covers policy
forward/backward and frozen forward dispatch; CUDA streams still own GPU ordering.
Keep this compatibility boundary outside model math and data sampling.
"""

from threading import RLock

module_execution = RLock()
