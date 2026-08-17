"""Command line entry point.

This is the composition root: the only module that constructs concrete
adapters and injects them into the application layer. Everything below this
point depends on protocols, not on FLORIS or Groq.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from agentic_wind_farm.application.evaluation import (
    AdvisorScorecard,
    run_advisor,
    score_advisor,
)
from agentic_wind_farm.application.observation import (
    build_observation,
    describe_observation,
)
from agentic_wind_farm.application.sweep_optimiser import (
    SearchTooLargeError,
    SweepOptimiser,
)
from agentic_wind_farm.domain.constraints import YawConstraints
from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmLayout,
    OptimisationOutcome,
)
from agentic_wind_farm.infrastructure.config import MissingCredentialsError
from agentic_wind_farm.infrastructure.floris_simulator import FlorisWakeSimulator
from agentic_wind_farm.infrastructure.groq_advisor import (
    GroqAdvisorError,
    GroqYawAdvisor,
)
from agentic_wind_farm.infrastructure.telemetry import configure_telemetry

# The two-turbine validation case: 500 m apart, roughly four rotor diameters,
# close enough that the downstream machine sits squarely in the wake.
DEFAULT_LAYOUT_X = (0.0, 500.0)
DEFAULT_LAYOUT_Y = (0.0, 0.0)

RULE = "=" * 62


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="awf",
        description=(
            "Wake steering for a wind farm: exhaustive search, LLM guidance, "
            "and a comparison between the two."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("observe", "report the farm state with every rotor aligned"),
        ("sweep", "find the best yaw setting by exhaustive search"),
        ("advise", "ask the LLM for a yaw recommendation"),
        ("compare", "score the LLM against the exhaustive search"),
        ("visualise", "plot the wake field for the best yaw setting"),
    ):
        subparser = subparsers.add_parser(name, help=help_text)
        _add_common_arguments(subparser)
        if name == "visualise":
            subparser.add_argument(
                "--advisor",
                choices=("sweep", "llm"),
                default="sweep",
                help="which advisor supplies the yaw setting (default: sweep)",
            )
            subparser.add_argument(
                "--save",
                metavar="PATH",
                help="write the figure to PATH instead of opening a window",
            )

    return parser


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wind-speed", type=float, default=8.0, help="m/s (default: 8.0)"
    )
    parser.add_argument(
        "--wind-direction",
        type=float,
        default=270.0,
        help="degrees the wind blows from (default: 270.0, a westerly)",
    )
    parser.add_argument(
        "--ti",
        type=float,
        default=0.06,
        dest="turbulence_intensity",
        help="turbulence intensity (default: 0.06)",
    )
    parser.add_argument(
        "--layout-x",
        type=float,
        nargs="+",
        default=list(DEFAULT_LAYOUT_X),
        help="turbine x positions in metres",
    )
    parser.add_argument(
        "--layout-y",
        type=float,
        nargs="+",
        default=list(DEFAULT_LAYOUT_Y),
        help="turbine y positions in metres",
    )
    parser.add_argument(
        "--min-yaw", type=float, default=-30.0, help="degrees (default: -30.0)"
    )
    parser.add_argument(
        "--max-yaw", type=float, default=30.0, help="degrees (default: 30.0)"
    )
    parser.add_argument(
        "--yaw-step", type=float, default=1.0, help="degrees (default: 1.0)"
    )
    parser.add_argument(
        "--adjustable",
        type=int,
        nargs="+",
        default=None,
        help=(
            "turbine indices allowed to yaw during the sweep "
            "(default: all of them)"
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # The command line's composition root, so this is where telemetry is switched
    # on. Inert without a LOGFIRE_TOKEN, and never reached from the test suite.
    configure_telemetry()

    layout = FarmLayout(x=tuple(args.layout_x), y=tuple(args.layout_y))
    conditions = AtmosphericConditions(
        wind_speed=args.wind_speed,
        wind_direction=args.wind_direction,
        turbulence_intensity=args.turbulence_intensity,
    )
    constraints = YawConstraints(
        min_deg=args.min_yaw, max_deg=args.max_yaw, step_deg=args.yaw_step
    )

    simulator = FlorisWakeSimulator()
    sweep = SweepOptimiser(
        simulator, constraints=constraints, adjustable=args.adjustable
    )

    try:
        if args.command == "observe":
            return _observe(simulator, layout, conditions, constraints)
        if args.command == "sweep":
            return _report_advisor(
                simulator, sweep, layout, conditions, constraints, "Sweep"
            )
        if args.command == "advise":
            advisor = GroqYawAdvisor(constraints=constraints)
            return _report_advisor(
                simulator, advisor, layout, conditions, constraints, "LLM"
            )
        if args.command == "compare":
            return _compare(simulator, sweep, layout, conditions, constraints)
        if args.command == "visualise":
            return _visualise(
                simulator, sweep, layout, conditions, constraints, args
            )
    except SearchTooLargeError as error:
        print(f"Search too large: {error}", file=sys.stderr)
        return 2
    except MissingCredentialsError as error:
        print(f"Missing credentials: {error}", file=sys.stderr)
        return 3
    except GroqAdvisorError as error:
        print(f"LLM advisor failed: {error}", file=sys.stderr)
        return 4

    return 1


def _observe(simulator, layout, conditions, constraints) -> int:
    from agentic_wind_farm.application.evaluation import evaluate_baseline

    baseline = evaluate_baseline(simulator, layout, conditions)
    observation = build_observation(layout, baseline, constraints)
    print(f"\n{RULE}\nFARM STATE (all rotors aligned)\n{RULE}\n")
    print(describe_observation(observation))
    print()
    return 0


def _report_advisor(
    simulator, advisor, layout, conditions, constraints, title: str
) -> int:
    outcome = run_advisor(simulator, advisor, layout, conditions, constraints)
    print(f"\n{RULE}\n{title.upper()} RECOMMENDATION\n{RULE}\n")
    _print_outcome(outcome)
    return 0


def _compare(simulator, sweep, layout, conditions, constraints) -> int:
    ground_truth = run_advisor(simulator, sweep, layout, conditions, constraints)
    llm_advisor = GroqYawAdvisor(constraints=constraints)
    candidate = run_advisor(
        simulator, llm_advisor, layout, conditions, constraints
    )
    scorecard = score_advisor(candidate, ground_truth)

    print(f"\n{RULE}\nGROUND TRUTH (exhaustive search)\n{RULE}\n")
    _print_outcome(ground_truth)
    print(f"\n{RULE}\nLLM RECOMMENDATION\n{RULE}\n")
    _print_outcome(candidate)
    print(f"\n{RULE}\nSCORECARD\n{RULE}\n")
    _print_scorecard(scorecard)
    return 0


def _visualise(simulator, sweep, layout, conditions, constraints, args) -> int:
    import matplotlib.pyplot as plt

    from agentic_wind_farm.interface.visualisation import plot_wake_field

    advisor = (
        sweep
        if args.advisor == "sweep"
        else GroqYawAdvisor(constraints=constraints)
    )
    outcome = run_advisor(simulator, advisor, layout, conditions, constraints)
    figure = plot_wake_field(simulator, layout, outcome)

    if args.save:
        figure.savefig(args.save, dpi=150)
        print(f"Figure written to {args.save}")
    else:
        plt.show()
    return 0


def _print_outcome(outcome: OptimisationOutcome) -> None:
    recommendation = outcome.recommendation
    angles = ", ".join(f"{angle:.1f}°" for angle in recommendation.yaw.angles)

    print(f"Advisor          : {recommendation.source}")
    print(f"Yaw angles       : {angles}")
    if recommendation.target_turbines:
        targets = ", ".join(str(i) for i in recommendation.target_turbines)
        print(f"Turbines adjusted: {targets}")
    print(f"Baseline power   : {outcome.baseline.farm_power_mw:.3f} MW")
    print(f"Recommended power: {outcome.recommended.farm_power_mw:.3f} MW")
    print(
        f"Gain             : {outcome.gain_mw:+.3f} MW "
        f"({outcome.gain_percent:+.2f}%)"
    )

    print("\nPer turbine:")
    for turbine in outcome.recommended.turbines:
        print(
            f"  Turbine {turbine.index}: yaw={turbine.yaw_angle:6.1f}°  "
            f"power={turbine.power_mw:.3f} MW  "
            f"wake loss={turbine.wake_loss_percent:5.1f}%"
        )

    if recommendation.expected_objective:
        print(f"\nObjective : {recommendation.expected_objective}")
    if recommendation.rationale:
        print(f"Rationale : {recommendation.rationale}")

    if outcome.optimum_at_bound:
        print(
            "\nNote: the recommendation sits on a yaw limit, so the true "
            "optimum may lie beyond the admissible range."
        )
    print()


def _print_scorecard(scorecard: AdvisorScorecard) -> None:
    print(f"Advisor              : {scorecard.advisor}")
    print(f"Advisor gain         : {scorecard.advisor_gain_percent:+.2f}%")
    print(f"Best available gain  : {scorecard.optimal_gain_percent:+.2f}%")
    print(f"Share of best gain   : {scorecard.captured_percent:.1f}%")
    print(f"Largest angle error  : {scorecard.max_angle_error:.1f}°")
    print(
        f"Beat aligned baseline: {'yes' if scorecard.beat_baseline else 'no'}"
    )
    print()


if __name__ == "__main__":
    raise SystemExit(main())
