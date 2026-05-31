"""Deterministic parallelism helpers built on joblib.

The convention here is that every parallel task receives a per-task seed
derived from a single ``SeedSequence``, so multiple-restart optimizations
(e.g. 4PL fits) are bit-identical across runs and across worker counts.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence, TypeVar

import numpy as np
from joblib import Parallel, delayed

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["spawn_seeds", "parallel_map"]


def spawn_seeds(seed: int, n: int) -> list[int]:
    """Spawn ``n`` independent seeds from a single SeedSequence.

    Using ``SeedSequence`` rather than ``np.random.default_rng(seed)`` is
    important: the former guarantees that the per-task seeds are independent
    streams and independent of ``n`` itself (the first k seeds are stable as
    ``n`` grows).
    """
    ss = np.random.SeedSequence(seed)
    children = ss.spawn(n)
    return [int(c.generate_state(1)[0]) for c in children]


def parallel_map(
    func: Callable[..., R],
    items: Sequence[T],
    n_jobs: int = -1,
    seed: int | None = None,
    verbose: int = 0,
    backend: str = "loky",
    batch_size: str | int = "auto",
) -> list[R]:
    """Parallel ``map`` with optional deterministic per-task seeding.

    If ``seed`` is given, each call receives a keyword ``rng_seed=int``
    derived from a single SeedSequence(seed). ``func`` must accept that
    kwarg in that case.
    """
    items = list(items)
    if seed is not None:
        seeds = spawn_seeds(seed, len(items))
        jobs = (delayed(func)(x, rng_seed=s) for x, s in zip(items, seeds, strict=True))
    else:
        jobs = (delayed(func)(x) for x in items)
    return Parallel(n_jobs=n_jobs, verbose=verbose, backend=backend, batch_size=batch_size)(jobs)
