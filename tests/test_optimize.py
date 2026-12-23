import json

import pytest

from pypsa_cba.optimize import require_successful_scenarios


def test_failed_scenario_blocks_downstream_cba(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({"status": "failed", "termination_condition": "infeasible"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="requires every scenario"):
        require_successful_scenarios([path])


def test_suboptimal_scenario_is_rejected(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({"status": "ok", "termination_condition": "suboptimal"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="requires every scenario"):
        require_successful_scenarios([path])


def test_optimal_scenarios_pass_downstream_gate(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({"status": "ok", "termination_condition": "optimal"}), encoding="utf-8"
    )
    require_successful_scenarios([path])
