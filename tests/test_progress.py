from __future__ import annotations

from io import StringIO

from riskdrive.progress import TerminalProgressCallback, format_duration


def test_format_duration_is_compact() -> None:
    assert format_duration(9) == "9s"
    assert format_duration(125) == "2m 05s"
    assert format_duration(3_900) == "1h 05m"


def test_terminal_progress_line_includes_stage_elapsed_and_eta() -> None:
    output = StringIO()
    callback = TerminalProgressCallback(
        total_steps=1_000,
        stream=output,
        force_output=True,
        clock=lambda: 100.0,
    )
    callback._start_time = 0.0
    callback.completed_steps = 500
    callback.set_stage(
        level_index=3,
        level_count=7,
        scenario="safety_moderate_2x",
        block_index=2,
        block_count=5,
    )

    line = callback._line(100.0)

    assert "50.00%" in line
    assert "500/1,000 steps" in line
    assert "level 3/7 safety_moderate_2x" in line
    assert "block 2/5" in line
    assert "elapsed 1m 40s" in line
    assert "ETA 1m 40s" in line


def test_terminal_progress_finish_adds_status_and_newline() -> None:
    output = StringIO()
    callback = TerminalProgressCallback(
        total_steps=100,
        stream=output,
        force_output=True,
        clock=lambda: 10.0,
    )
    callback._start_time = 0.0
    callback.completed_steps = 100

    callback.finish("all curriculum levels passed")

    assert "100.00%" in output.getvalue()
    assert "all curriculum levels passed" in output.getvalue()
    assert output.getvalue().endswith("\n")
