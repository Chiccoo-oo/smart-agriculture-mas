"""
tests/test_agents.py
Basic unit tests — run without an API key to verify code structure.
Run with: python -m pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pytest
from data.scenario_generator import (
    scenario_irrigation, scenario_pest, scenario_yield, generate_batch
)


# ── SCENARIO GENERATOR TESTS ───────────────────────────────────────

def test_irrigation_scenario_has_required_keys():
    s = scenario_irrigation(seed=1)
    required = ["type", "crop", "soil_moisture_pct", "field_capacity_pct",
                "wilting_point_pct", "temperature_c", "rain_forecast_7d_mm"]
    for key in required:
        assert key in s, f"Missing key: {key}"

def test_irrigation_scenario_type_value():
    s = scenario_irrigation(seed=1)
    assert s["type"] == "irrigation_decision"

def test_pest_scenario_has_required_keys():
    s = scenario_pest(seed=2)
    required = ["type", "crop", "symptoms_observed", "affected_area_pct",
                "temperature_c", "humidity_pct"]
    for key in required:
        assert key in s, f"Missing key: {key}"

def test_yield_scenario_has_required_keys():
    s = scenario_yield(seed=3)
    required = ["type", "crop", "soil_ph", "soil_nitrogen_kg_ha",
                "target_yield_ton_ha"]
    for key in required:
        assert key in s, f"Missing key: {key}"

def test_generate_batch_count():
    batch = generate_batch(n_per_type=5)
    assert len(batch) == 15  # 3 types × 5

def test_generate_batch_ids_unique():
    batch = generate_batch(n_per_type=4)
    ids = [s["scenario_id"] for s in batch]
    assert len(ids) == len(set(ids)), "Scenario IDs are not unique"

def test_scenarios_are_json_serializable():
    for gen_fn in [scenario_irrigation, scenario_pest, scenario_yield]:
        s = gen_fn(seed=99)
        try:
            json.dumps(s)
        except TypeError as e:
            pytest.fail(f"Scenario not JSON-serializable: {e}")

def test_soil_moisture_within_range():
    for i in range(20):
        s = scenario_irrigation(seed=i)
        assert 0 <= s["soil_moisture_pct"] <= 60

def test_temperature_within_range():
    for i in range(20):
        s = scenario_irrigation(seed=i)
        assert 15 <= s["temperature_c"] <= 50

def test_affected_area_pct_within_range():
    for i in range(20):
        s = scenario_pest(seed=i)
        assert 0 <= s["affected_area_pct"] <= 100


# ── EVALUATION MODULE TESTS ────────────────────────────────────────

def test_reference_templates_exist():
    from evaluation.scorer import REFERENCE_TEMPLATES
    for key in ["irrigation_decision", "pest_detection", "yield_optimization"]:
        assert key in REFERENCE_TEMPLATES
        assert len(REFERENCE_TEMPLATES[key]) > 20

def test_metrics_import():
    from evaluation.metrics import compute_summary, plot_accuracy_comparison
    assert callable(compute_summary)
    assert callable(plot_accuracy_comparison)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
