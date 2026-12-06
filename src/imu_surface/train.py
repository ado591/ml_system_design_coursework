"""Command line entry point for pinned development training."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-smoke", help="create the pinned synthetic fixture")
    prepare.add_argument("--directory", type=Path, default=Path("artifacts/ml-00-smoke"))
    run = commands.add_parser("run", help="train and evaluate using a TOML experiment config")
    run.add_argument("config", type=Path)
    run.add_argument("--journal", type=Path, default=Path("EXPERIMENTS.md"))
    run.add_argument("--output-root", type=Path, default=Path("artifacts/training"))
    args = parser.parse_args()

    try:
        if args.command == "prepare-smoke":
            from imu_surface.training._smoke_data import prepare_smoke

            prepare_smoke(args.directory)
        else:
            from imu_surface.training.runner import run_experiment

            run_experiment(
                args.config,
                args.journal,
                args.output_root,
                ["python", "-m", __spec__.name, *sys.argv[1:]],
            )
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
