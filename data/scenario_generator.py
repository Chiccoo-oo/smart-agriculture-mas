"""
data/scenario_generator.py
Generates synthetic but agronomically realistic test scenarios.
"""

import json
import random
from pathlib import Path


CROPS_IRRIGATION = ["wheat", "maize", "rice", "cotton", "sugarcane", "soybean"]
CROPS_PEST       = ["tomato", "potato", "cotton", "soybean", "brinjal", "chilli"]
CROPS_YIELD      = ["wheat", "maize", "soybean", "sunflower", "groundnut"]

GROWTH_STAGES    = ["seedling", "vegetative", "flowering", "grain_fill", "maturity"]

PEST_SYMPTOMS = [
    "yellowing leaves with brown circular spots, 30% leaf area affected",
    "white powdery coating on leaves and stems, curling of young leaves",
    "small round holes in leaves, sticky honeydew residue on underside",
    "dark brown lesions at stem base, sudden wilting of whole plant",
    "orange rust pustules on leaf surface, 15% coverage across field",
    "silvery streaks on leaves, distorted fruit, tiny insects visible",
    "mosaic yellowing pattern on leaves, stunted plant growth overall",
    "water-soaked lesions turning dark brown, fruit rotting rapidly",
]

PREVIOUS_CROPS = ["legume", "cereal", "vegetable", "fallow", "oilseed"]


def scenario_irrigation(seed: int = None) -> dict:
    """Generate an irrigation decision scenario."""
    if seed is not None:
        random.seed(seed)

    crop = random.choice(CROPS_IRRIGATION)
    stage = random.choice(GROWTH_STAGES)
    field_capacity = 40
    wilting_point  = 18
    soil_moisture  = round(random.uniform(wilting_point - 2, field_capacity + 5), 1)

    return {
        "type": "irrigation_decision",
        "crop": crop,
        "growth_stage": stage,
        "soil_moisture_pct": soil_moisture,
        "field_capacity_pct": field_capacity,
        "wilting_point_pct": wilting_point,
        "temperature_c": round(random.uniform(22, 42), 1),
        "humidity_pct": round(random.uniform(25, 80), 1),
        "wind_speed_kmh": round(random.uniform(5, 35), 1),
        "rain_forecast_7d_mm": round(random.uniform(0, 40), 1),
        "days_since_last_irrigation": random.randint(1, 12),
        "field_area_ha": round(random.uniform(0.5, 15), 1),
        "irrigation_system": random.choice(["drip", "sprinkler", "flood"]),
        "water_source": random.choice(["borewell", "canal", "rainwater_tank"]),
    }


def scenario_pest(seed: int = None) -> dict:
    """Generate a pest/disease detection scenario."""
    if seed is not None:
        random.seed(seed)

    return {
        "type": "pest_detection",
        "crop": random.choice(CROPS_PEST),
        "growth_stage": random.choice(GROWTH_STAGES),
        "symptoms_observed": random.choice(PEST_SYMPTOMS),
        "affected_area_pct": round(random.uniform(5, 70), 1),
        "symptom_duration_days": random.randint(2, 14),
        "temperature_c": round(random.uniform(18, 38), 1),
        "humidity_pct": round(random.uniform(45, 95), 1),
        "recent_rainfall_mm": round(random.uniform(0, 30), 1),
        "neighboring_farm_affected": random.choice([True, False]),
        "previous_pesticide_used": random.choice(["none", "organophosphate", "pyrethroid", "neem_oil"]),
        "days_since_last_spray": random.randint(0, 21),
        "organic_farming": random.choice([True, False]),
    }


def scenario_yield(seed: int = None) -> dict:
    """Generate a crop yield optimization scenario."""
    if seed is not None:
        random.seed(seed)

    return {
        "type": "yield_optimization",
        "crop": random.choice(CROPS_YIELD),
        "target_yield_ton_ha": round(random.uniform(2.5, 8.0), 1),
        "soil_ph": round(random.uniform(5.2, 8.0), 1),
        "soil_nitrogen_kg_ha": round(random.uniform(60, 220), 1),
        "soil_phosphorus_kg_ha": round(random.uniform(15, 90), 1),
        "soil_potassium_kg_ha": round(random.uniform(80, 320), 1),
        "soil_organic_matter_pct": round(random.uniform(0.8, 4.5), 2),
        "soil_type": random.choice(["loamy", "clay", "sandy", "silty", "black_cotton"]),
        "avg_rainfall_mm_season": round(random.uniform(250, 900), 1),
        "irrigation_available": random.choice([True, False]),
        "previous_crop": random.choice(PREVIOUS_CROPS),
        "farm_size_ha": round(random.uniform(1, 20), 1),
        "budget_inr_per_ha": random.choice([8000, 12000, 18000, 25000, 35000]),
    }


GENERATORS = {
    "irrigation": scenario_irrigation,
    "pest":       scenario_pest,
    "yield":      scenario_yield,
}


def generate_batch(n_per_type: int = 10, base_seed: int = 42) -> list:
    """
    Generate n_per_type scenarios for each of the 3 types.
    Returns a flat list of scenario dicts.
    """
    scenarios = []
    types = ["irrigation", "pest", "yield"]

    for i, stype in enumerate(types):
        for j in range(n_per_type):
            seed = base_seed + i * 1000 + j
            s = GENERATORS[stype](seed=seed)
            s["scenario_id"] = f"{stype}_{j+1:02d}"
            scenarios.append(s)

    return scenarios


def save_sample_scenarios(path: str = "data/sample_scenarios.json", n: int = 10):
    """Save pre-built sample scenarios for quick demos."""
    scenarios = generate_batch(n_per_type=n)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(scenarios, f, indent=2)
    print(f"✅ Saved {len(scenarios)} scenarios to {path}")
    return scenarios


if __name__ == "__main__":
    save_sample_scenarios()
