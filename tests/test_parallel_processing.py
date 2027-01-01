"""Tests for 'parallel_process', the map over a process pool that every pipeline stage uses."""

import os
import signal
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from gausspyplus.parallel_processing import parallel_processing

ROOT = Path(os.path.realpath(__file__)).parents[1]


def _square_unless_multiple_of_seven(i):
    #  uneven durations, so that tasks finish in another order than they were submitted
    time.sleep(0.002 * (i % 5))
    if i and i % 7 == 0:
        raise ValueError(f"item {i}")
    return i * i


def _scaled(value, factor):
    return value * factor


def _die_at_item_twenty(i):
    if i == 20:
        os._exit(1)
    time.sleep(0.01)
    return i


def _sleep_briefly(i):
    time.sleep(0.001)
    return i


def test_only_a_limited_number_of_tasks_waits(monkeypatch):
    n_jobs = 2
    unfinished_at_submit = []

    class CountingExecutor(ProcessPoolExecutor):
        def submit(self, *args, **kwargs):
            self.__dict__.setdefault("seen", []).append(super().submit(*args, **kwargs))
            unfinished_at_submit.append(sum(not future.done() for future in self.seen))
            return self.seen[-1]

    monkeypatch.setattr(parallel_processing, "ProcessPoolExecutor", CountingExecutor)
    assert parallel_processing.parallel_process(range(500), _sleep_briefly, n_jobs=n_jobs) == list(range(500))
    assert len(unfinished_at_submit) == 500 - 3  # the first three run serially
    assert max(unfinished_at_submit) <= parallel_processing.MAX_PENDING_PER_JOB * n_jobs


def test_order_and_returned_exceptions():
    results = parallel_processing.parallel_process(range(100), _square_unless_multiple_of_seven, n_jobs=2)
    assert len(results) == 100
    for i, result in enumerate(results):
        if i and i % 7 == 0:
            assert isinstance(result, ValueError) and str(result) == f"item {i}"
        else:
            assert result == i * i


def test_kwargs():
    array = [{"value": i, "factor": 3} for i in range(50)]
    results = parallel_processing.parallel_process(array, _scaled, n_jobs=2, use_kwargs=True)
    assert results == [3 * i for i in range(50)]


def test_dead_worker_is_reported_per_item():
    results = parallel_processing.parallel_process(range(100), _die_at_item_twenty, n_jobs=2)
    assert len(results) == 100
    assert results[:3] == [0, 1, 2]
    assert isinstance(results[20], BrokenProcessPool)
    assert isinstance(results[-1], BrokenProcessPool)


def test_many_tasks_do_not_hang():
    """Regression test for https://github.com/python/cpython/issues/105829 (Python 3.10).

    One result that is slow to receive keeps the executor's manager thread busy. With all 20,000 tasks submitted at
    once the pipe that wakes this thread fills up in the meantime, and parent and thread wait for each other forever.
    A hang can only be stopped from outside, hence the subprocess.
    """
    script = textwrap.dedent(
        """
        import time
        from gausspyplus.parallel_processing import parallel_processing

        def load_slowly():
            time.sleep(1)

        class SlowToReceive:
            def __reduce__(self):
                return load_slowly, ()

        def task(i):
            return SlowToReceive() if i == 3 else None

        assert len(parallel_processing.parallel_process(range(20_000), task, n_jobs=2)) == 20_000
        """
    )
    #  own process group, so that the forked workers can be stopped together with their parent
    process = subprocess.Popen([sys.executable, "-c", script], cwd=ROOT, start_new_session=True)
    try:
        assert process.wait(timeout=120) == 0
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def test_two_processes_give_the_same_decomposition_as_one(grs_5x5):
    results = []
    for use_ncpus in [1, 2]:
        decompose = grs_5x5.decompose_settings()
        decompose.use_ncpus, decompose.suffix = use_ncpus, f"_ncpus{use_ncpus}"
        decompose.decompose()
        results.append(np.load(grs_5x5.path_decomposed(f"_ncpus{use_ncpus}_fit_fin"), allow_pickle=True))

    serial, parallel = results
    assert serial.keys() == parallel.keys()
    for key in serial:
        assert serial[key] == parallel[key], key
