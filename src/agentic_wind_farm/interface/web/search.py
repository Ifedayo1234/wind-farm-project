"""Exhaustive yaw search, chunked so it can report progress and be cancelled.

Deliberately free of Reflex: this is a generator, driven by a background event
handler that does nothing but forward progress and check a flag. That keeps the
part with the arithmetic in it directly testable, and the async plumbing down to
about twenty lines with nothing to get wrong.

It does not go through ``SweepOptimiser``, for two reasons worth recording.

First, memory. ``SweepOptimiser.candidates`` materialises a ``YawSettings`` per
candidate and ``search`` a ``FarmEvaluation`` per result -- at 226,981 candidates
across sixteen turbines that is millions of frozen pydantic models, and building
them would cost far more than the arithmetic they carry. Its own
``DEFAULT_MAX_CANDIDATES`` of 5,000 is that limit admitting itself. Here the
candidates live in one numpy array and only the winner becomes a domain object.

Second, semantics. ``SweepOptimiser`` sets every non-adjustable turbine to zero
yaw, which is right for the two-turbine study it was written for. In the
workbench a turbine that is not in the adjustable set may still have been yawed by
hand, and "optimise these, leave the rest alone" is what the control actually
promises -- so the held angles are carried through.

The ceiling check and its exception are reused, because a search that is too large
should fail the same way wherever it is asked for.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from agentic_wind_farm.application.selection import best_candidate
from agentic_wind_farm.application.sweep_optimiser import SearchTooLargeError
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    YawSettings,
)

_TARGET_UPDATES = 30
"""Roughly how many progress reports a search should produce.

Chunk size is chosen for this rather than to avoid stalling the event loop. The
arithmetic turned out far quicker than budgeted -- the full 226,981-candidate
search runs in about fifty milliseconds -- so the constraint is that the progress
bar should be *visible* and cancellation should feel immediate, not that a chunk
might block.
"""

_MAX_CHUNK = 16_384
"""Bound on the working array, so a large search cannot spike memory."""

_MIN_CHUNK = 256
"""Floor, so a small search does not report progress it does not need.

Sixty-one candidates finish in under a millisecond. Splitting that into thirty
chunks would send thirty deltas over the websocket to animate a bar nobody sees.
"""


class PowerGridSimulator(Protocol):
    """A simulator that can price a batch of yaw settings without ceremony.

    Narrower than :class:`~agentic_wind_farm.domain.ports.WakeSimulator` on
    purpose: that port returns a ``FarmEvaluation`` per candidate, which is the
    one thing this search cannot afford. Wiring FLORIS in behind this would mean
    giving it a method that returns bare powers.
    """

    def farm_power_grid(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        yaw_grid: NDArray[np.float64],
    ) -> NDArray[np.float64]: ...


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    """The best setting found, and what it is worth."""

    yaw: YawSettings
    adjustable: tuple[int, ...]
    angles: tuple[float, ...]
    """The winning angles, one per adjustable turbine, in ``adjustable`` order."""

    power_w: float
    baseline_w: float
    evaluated: int
    at_bound: bool
    """True when any winning angle sits on the yaw limit.

    Reported rather than glossed over: a search that stopped at the bound has not
    found an interior optimum, it has run out of room, and the true best may lie
    outside the range.
    """

    @property
    def gain_w(self) -> float:
        return self.power_w - self.baseline_w

    @property
    def gain_percent(self) -> float:
        if self.baseline_w <= 0.0:
            return 0.0
        return self.gain_w / self.baseline_w * 100.0


@dataclass(frozen=True, slots=True)
class SearchStep:
    """One chunk's worth of progress. ``outcome`` is set on the final step only."""

    done: int
    total: int
    outcome: SearchOutcome | None = None

    @property
    def fraction(self) -> float:
        return self.done / self.total if self.total else 1.0

    @property
    def finished(self) -> bool:
        return self.outcome is not None


def candidate_total(n_adjustable: int, constraints: YawConstraints) -> int:
    """How many settings an exhaustive search would evaluate.

    Grows as ``angles ** turbines``, which is why exhaustive search stops being
    an option at four adjustable machines rather than gradually slowing down.
    """
    if n_adjustable <= 0:
        return 0
    return len(constraints.candidates()) ** n_adjustable


def chunk_size_for(total: int) -> int:
    """A chunk that gives a visible progress bar without a large working array."""
    return max(_MIN_CHUNK, min(_MAX_CHUNK, total // _TARGET_UPDATES))


def run_exhaustive(
    simulator: PowerGridSimulator,
    layout: FarmLayout,
    conditions: AtmosphericConditions,
    held_angles: Sequence[float],
    adjustable: Sequence[int],
    constraints: YawConstraints,
    ceiling: int,
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[SearchStep]:
    """Walk the whole candidate space, yielding a step per chunk.

    Cancellation is a callable rather than a flag so the caller can look at
    whatever it likes -- in the app, state that another event may have written.
    A cancelled search stops without an outcome; it does not return a partial
    answer dressed up as a result.

    Raises:
        SearchTooLargeError: if the candidate count exceeds ``ceiling``.
    """
    adjustable = tuple(adjustable)
    if not adjustable:
        raise ValueError("an exhaustive search needs at least one adjustable turbine")

    grid = constraints.candidates()
    total = candidate_total(len(adjustable), constraints)
    if total > ceiling:
        raise SearchTooLargeError(
            f"{total:,} candidates exceeds the ceiling of {ceiling:,}"
        )

    held = np.asarray(held_angles, dtype=np.float64)
    baseline_w = float(
        simulator.farm_power_grid(
            layout, conditions, np.zeros((1, len(held)), dtype=np.float64)
        )[0]
    )

    chunk = chunk_size_for(total)
    combinations = itertools.product(grid, repeat=len(adjustable))
    columns = np.asarray(adjustable, dtype=np.intp)

    best_power = -np.inf
    best_angles: tuple[float, ...] = tuple(0.0 for _ in adjustable)
    done = 0

    while done < total:
        if should_cancel is not None and should_cancel():
            return

        block = np.asarray(
            list(itertools.islice(combinations, chunk)), dtype=np.float64
        )
        if not block.size:
            break

        # Every candidate starts from the held angles, then the adjustable
        # columns are overwritten. This is what carries a hand-set yaw on a
        # turbine that is not part of the search.
        settings = np.tile(held, (block.shape[0], 1))
        settings[:, columns] = block

        powers = simulator.farm_power_grid(layout, conditions, settings)
        local = best_candidate([float(p) for p in powers], [tuple(row) for row in block])
        contest = [best_power, float(powers[local])]
        if best_candidate(contest, [best_angles, tuple(block[local])]) == 1:
            best_power = float(powers[local])
            best_angles = tuple(float(a) for a in block[local])

        done += block.shape[0]
        if done < total:
            yield SearchStep(done=done, total=total)

    winning = held.copy()
    winning[columns] = best_angles
    yield SearchStep(
        done=total,
        total=total,
        outcome=SearchOutcome(
            yaw=YawSettings(angles=tuple(float(a) for a in winning)),
            adjustable=adjustable,
            angles=best_angles,
            power_w=best_power,
            baseline_w=baseline_w,
            evaluated=total,
            at_bound=any(constraints.is_at_bound(a, tolerance=1e-6) for a in best_angles),
        ),
    )
