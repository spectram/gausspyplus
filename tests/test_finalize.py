import multiprocessing

from gausspyplus.parallel_processing import parallel_processing
from gausspyplus.processing.finalize import Finalize


def test_finalize_dct_uses_use_ncpus(grs_5x5_phase_2, monkeypatch):
    """Finalize.use_ncpus is passed on to the neighbour search inside finalize_dct (issue #17)."""
    used = []
    original = parallel_processing.func

    def spy(use_ncpus=None, function="noise"):
        used.append(use_ncpus)
        return original(use_ncpus=use_ncpus, function=function)

    monkeypatch.setattr(parallel_processing, "func", spy)
    n_processes = 1 if multiprocessing.cpu_count() < 2 else 2
    finalize = Finalize(
        path_to_pickle_file=grs_5x5_phase_2["prepared"],
        path_to_decomp_file=grs_5x5_phase_2["phase_2"],
    )
    finalize.use_ncpus = n_processes
    finalize.finalize_dct()

    assert used == [n_processes]
    assert len(finalize.decomposition["n_centroids"]) == finalize.length
