"""pytest tests for gausspyplus/utils/output.py"""

from gausspyplus.utils.output import set_up_logger


def test_each_stage_run_logs_to_its_own_file(tmp_path):
    #  basicConfig configured logging once per process, so a second stage logged into the first stage's file
    #  (#15, C6).
    first = set_up_logger(tmp_path, "field_g+_fit_fin", method="g+_spatial_refitting_p1")
    first.info("phase 1 message")
    second = set_up_logger(tmp_path, "field_g+_fit_fin_sf-p2", method="g+_spatial_refitting_p3")
    second.info("phase 3 message")
    for handler in second.handlers:
        handler.flush()

    logs = {path.name: path.read_text() for path in (tmp_path / "gpy_log").iterdir()}
    (p1_name,) = [name for name in logs if "_p1_" in name]
    (p3_name,) = [name for name in logs if "_p3_" in name]
    assert "phase 1 message" in logs[p1_name] and "phase 3 message" not in logs[p1_name]
    assert "phase 3 message" in logs[p3_name]
