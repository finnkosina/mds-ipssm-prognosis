"""Run the analysis, rebuild figures, or verify the reported results."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def verify(actual_file, reference_file):
    """Compare reported values and intervals at absolute tolerance 1e-8."""
    actual = json.loads(Path(actual_file).read_text())
    reference = json.loads(Path(reference_file).read_text())
    if actual["cohort"] != reference["cohort"]:
        raise ValueError("Cohort summary differs.")
    if set(actual["tables"]) != set(reference["tables"]):
        raise ValueError("Result table names differ.")
    for name, table in reference["tables"].items():
        expected, observed = pd.DataFrame(**table), pd.DataFrame(
            **actual["tables"][name]
        )
        if expected.shape != observed.shape or list(expected.columns) != list(
            observed.columns
        ):
            raise ValueError(f"Table structure differs: {name}")
        for column in expected:
            if pd.api.types.is_numeric_dtype(expected[column]):
                equal = np.allclose(
                    expected[column],
                    observed[column],
                    atol=1e-8,
                    rtol=0,
                    equal_nan=True,
                )
            else:
                equal = (
                    expected[column]
                    .fillna("")
                    .astype(str)
                    .equals(observed[column].fillna("").astype(str))
                )
            if not equal:
                raise ValueError(f"Values differ: {name} / {column}")
    return len(reference["tables"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Fit both cohorts from source data")
    for option in ["challenge-zip", "targets", "patients", "samples"]:
        run.add_argument("--" + option, type=Path, required=True)
    run.add_argument("--output", type=Path, default=Path("results/run"))
    figures = commands.add_parser(
        "figures", help="Rebuild figures without patient data"
    )
    figures.add_argument("--results", type=Path, default=Path("results/reference.json"))
    figures.add_argument("--output", type=Path, default=Path("results/figures"))
    check = commands.add_parser(
        "verify", help="Compare a run with the reported results"
    )
    check.add_argument("--actual", type=Path, default=Path("results/run/results.json"))
    check.add_argument("--reference", type=Path, default=Path("results/reference.json"))
    args = parser.parse_args()
    if args.command == "verify":
        print(
            f"Verified {verify(args.actual, args.reference)} result tables and cohort summary."
        )
        return
    from .figures import render_figures

    if args.command == "figures":
        render_figures(args.results, args.output)
        return

    from .data import load_data, cohorts, input_hashes
    from .analysis import describe, forecasts, evaluate, feature_comparisons

    paths = dict(
        challenge_zip=args.challenge_zip,
        targets=args.targets,
        patient_file=args.patients,
        sample_file=args.samples,
    )
    if any(not path.is_file() for path in paths.values()):
        parser.error("One or more input files are missing.")
    if args.output.exists():
        parser.error("Choose a new output directory to preserve existing results.")
    data, flow = load_data(**paths)
    args.output.mkdir(parents=True)
    start = time.monotonic()
    results = {
        "tables": {},
        "provenance": {
            "python": platform.python_version(),
            "input_sha256": input_hashes(paths),
            "dependencies": {
                name: version(name)
                for name in [
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "scikit-survival",
                    "matplotlib",
                    "threadpoolctl",
                    "joblib",
                ]
            },
        },
    }
    with threadpool_limits(limits=1):
        groups = cohorts(data)
        describe(groups["mds"], flow, results)
        for label, group in groups.items():
            print(f"Analyzing {label}: {len(group)} patients", flush=True)
            evaluate(group, label, forecasts(group, label), results)
            feature_comparisons(group, label, results)
    results["provenance"]["elapsed_seconds"] = round(time.monotonic() - start, 1)
    output = args.output / "results.json"
    output.write_text(
        json.dumps(results, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    render_figures(output, args.output / "figures")
    print(f"Completed: {output}")


if __name__ == "__main__":
    main()
