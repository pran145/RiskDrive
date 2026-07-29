"""Low-overhead terminal progress reporting for long training runs."""

from __future__ import annotations

import sys
from collections.abc import Callable
from time import monotonic
from typing import TextIO

from stable_baselines3.common.callbacks import BaseCallback


def format_duration(seconds: float) -> str:
    """Format a duration compactly for the terminal progress line."""

    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3_600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {remaining_seconds:02d}s"
    return f"{remaining_seconds}s"


class TerminalProgressCallback(BaseCallback):
    """Display overall budget, curriculum stage, elapsed time, and ETA."""

    def __init__(
        self,
        *,
        total_steps: int,
        update_seconds: float = 1.0,
        enabled: bool = True,
        stream: TextIO | None = None,
        clock: Callable[[], float] = monotonic,
        force_output: bool = False,
    ) -> None:
        super().__init__(verbose=0)
        if total_steps < 1:
            raise ValueError("total_steps must be positive")
        if update_seconds <= 0:
            raise ValueError("update_seconds must be positive")

        self.total_steps = total_steps
        self.update_seconds = update_seconds
        self.stream = stream or sys.stdout
        self.clock = clock
        self.enabled = enabled and (
            force_output or bool(getattr(self.stream, "isatty", lambda: False)())
        )
        self.completed_steps = 0
        self.level_index = 1
        self.level_count = 1
        self.scenario = "initializing"
        self.block_index = 1
        self.block_count = 1
        self._start_time: float | None = None
        self._last_update_time = float("-inf")
        self._last_line_width = 0
        self._finished = False

    def set_stage(
        self,
        *,
        level_index: int,
        level_count: int,
        scenario: str,
        block_index: int,
        block_count: int,
    ) -> None:
        """Update the curriculum labels shown beside the progress bar."""

        self.level_index = level_index
        self.level_count = level_count
        self.scenario = scenario
        self.block_index = block_index
        self.block_count = block_count
        self._render(force=True)

    def _on_training_start(self) -> None:
        if self._start_time is None:
            self._start_time = self.clock()
        self._render(force=True)

    def _on_step(self) -> bool:
        environment_count = int(getattr(self.training_env, "num_envs", 1))
        self.completed_steps = min(
            self.total_steps,
            self.completed_steps + environment_count,
        )
        self._render()
        return True

    def _on_training_end(self) -> None:
        # One curriculum run invokes learn() once per block. Keep the same
        # timer and counter alive between blocks and only finalize explicitly.
        self._render(force=True)

    def _line(self, now: float, status: str | None = None) -> str:
        start_time = self._start_time if self._start_time is not None else now
        elapsed = max(0.0, now - start_time)
        fraction = min(self.completed_steps / self.total_steps, 1.0)
        filled = int(30 * fraction)
        bar = "█" * filled + "░" * (30 - filled)
        rate = self.completed_steps / elapsed if elapsed > 0 else 0.0
        remaining_steps = max(self.total_steps - self.completed_steps, 0)
        eta = remaining_steps / rate if rate > 0 else 0.0
        eta_text = format_duration(eta) if rate > 0 else "calculating"
        stage = (
            f"level {self.level_index}/{self.level_count} {self.scenario} | "
            f"block {self.block_index}/{self.block_count}"
        )
        suffix = f" | {status}" if status else ""
        return (
            f"[{bar}] {fraction:6.2%} | "
            f"{self.completed_steps:,}/{self.total_steps:,} steps | "
            f"{stage} | elapsed {format_duration(elapsed)} | "
            f"ETA {eta_text} | {rate:,.0f} steps/s{suffix}"
        )

    def _render(self, *, force: bool = False, status: str | None = None) -> None:
        if not self.enabled or self._finished:
            return
        now = self.clock()
        if not force and now - self._last_update_time < self.update_seconds:
            return
        line = self._line(now, status)
        padding = " " * max(0, self._last_line_width - len(line))
        self.stream.write(f"\r{line}{padding}")
        self.stream.flush()
        self._last_line_width = len(line)
        self._last_update_time = now

    def finish(self, status: str = "training session ended") -> None:
        """Write a final status and move subsequent terminal output to a new line."""

        if not self.enabled or self._finished:
            return
        self._render(force=True, status=status)
        self.stream.write("\n")
        self.stream.flush()
        self._finished = True
