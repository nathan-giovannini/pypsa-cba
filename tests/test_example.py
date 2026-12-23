import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


def test_synthetic_workflow_end_to_end(tmp_path):
    source = Path(__file__).parents[1] / "examples" / "synthetic"
    example = tmp_path / "synthetic"
    shutil.copytree(source, example)
    subprocess.run(
        [sys.executable, str(example / "run_example.py"), "--jobs", "2"],
        cwd=example,
        check=True,
        timeout=180,
    )
    results = example / "results"
    manifest = pd.read_csv(results / "scenario_manifest.csv")
    expected = pd.read_csv(example / "expected" / "scenario_manifest.csv")
    pd.testing.assert_frame_equal(manifest, expected)
    validation = pd.read_csv(results / "analysis" / "validation_checks.csv")
    expected_validation = pd.read_csv(example / "expected" / "validation_checks.csv")
    pd.testing.assert_frame_equal(validation[["check", "passed"]], expected_validation)
    assert validation["passed"].all()
    summary = pd.read_csv(results / "analysis" / "project_summary.csv")
    assert set(summary["scenario"]) == {
        "Existing interconnector",
        "Candidate interconnector",
        "Sum of projects",
        "Bundle",
    }
    compensation = pd.read_csv(results / "analysis" / "compensation.csv")
    assert set(compensation["case"]) == {"1a", "1b", "1c", "2a", "2b", "2c"}
    assert (results / "analysis" / "figures" / "gross_welfare_npv.png").is_file()
