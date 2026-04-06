"""
demo/demo.py
Live presentation demo — run this in front of your audience.

Usage:
    python demo/demo.py --mode specialized
    python demo/demo.py --mode general
    python demo/demo.py --mode both        (run both back-to-back)
    python demo/demo.py --scenario pest    (change scenario type)
"""

import os
import sys
import json
import time
import argparse

# Make sure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from groq import Groq
from colorama import Fore, Back, Style, init as colorama_init

colorama_init()
client = Groq(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("MODEL_NAME", "gpt-4o-mini")

# ── DEMO SCENARIOS ─────────────────────────────────────────────────
DEMO_SCENARIOS = {
    "irrigation": {
        "type": "irrigation_decision",
        "crop": "wheat",
        "growth_stage": "flowering",
        "soil_moisture_pct": 22,
        "field_capacity_pct": 40,
        "wilting_point_pct": 18,
        "temperature_c": 36,
        "humidity_pct": 38,
        "wind_speed_kmh": 18,
        "rain_forecast_7d_mm": 3,
        "days_since_last_irrigation": 7,
        "field_area_ha": 3.5,
        "irrigation_system": "drip",
    },
    "pest": {
        "type": "pest_detection",
        "crop": "tomato",
        "growth_stage": "flowering",
        "symptoms_observed": "yellowing leaves with brown circular spots, 35% leaf area affected",
        "affected_area_pct": 35,
        "symptom_duration_days": 5,
        "temperature_c": 28,
        "humidity_pct": 78,
        "recent_rainfall_mm": 12,
        "neighboring_farm_affected": True,
        "previous_pesticide_used": "none",
        "organic_farming": False,
    },
    "yield": {
        "type": "yield_optimization",
        "crop": "wheat",
        "target_yield_ton_ha": 5.5,
        "soil_ph": 6.2,
        "soil_nitrogen_kg_ha": 95,
        "soil_phosphorus_kg_ha": 32,
        "soil_potassium_kg_ha": 180,
        "soil_organic_matter_pct": 1.9,
        "soil_type": "loamy",
        "avg_rainfall_mm_season": 480,
        "irrigation_available": True,
        "previous_crop": "legume",
        "budget_inr_per_ha": 18000,
    },
}

# ── AGENT PIPELINE DEFINITIONS ─────────────────────────────────────
SPECIALIZED_PIPELINE = [
    {
        "name": "🧠 PLANNER AGENT",
        "color": Fore.GREEN,
        "system": (
            "You are an Agricultural Strategy Planner. "
            "Decompose the farm problem into 3-4 clear subtasks. "
            "Be brief and structured. Output as bullet points."
        ),
    },
    {
        "name": "📊 DATA ANALYST AGENT",
        "color": Fore.CYAN,
        "system": (
            "You are an Agricultural Data Analyst. "
            "The planner has broken down the problem. "
            "Now interpret the sensor/field data and identify the top 3 critical findings. "
            "Be precise with numbers."
        ),
    },
    {
        "name": "⚙️  EXECUTOR AGENT",
        "color": Fore.YELLOW,
        "system": (
            "You are a Field Agronomist. "
            "Based on the data analysis, give ONE specific, quantified recommendation. "
            "Example: 'Irrigate 28mm using drip system within 12 hours.' "
            "No vague advice — exact numbers only."
        ),
    },
    {
        "name": "🔍 CRITIC AGENT",
        "color": Fore.MAGENTA,
        "system": (
            "You are an Agricultural Quality Controller. "
            "Review the recommendation. Is it factually correct? "
            "Does it match the input data? "
            "Output: APPROVED ✅ or REVISED ⚠️, then the final recommendation."
        ),
    },
]

GENERAL_PIPELINE = [
    {
        "name": "🤖 GENERAL AGENT",
        "color": Fore.WHITE,
        "system": (
            "You are a general-purpose farming assistant. "
            "Analyze this agricultural scenario and provide a complete recommendation. "
            "Cover: problem analysis, data interpretation, action recommendation, and any concerns."
        ),
    },
]


def banner(text: str, color=Fore.GREEN):
    w = 58
    print(f"\n{color}{'═'*w}")
    print(f"  {text}")
    print(f"{'═'*w}{Style.RESET_ALL}\n")


def run_pipeline(pipeline: list, scenario: dict, mode_name: str):
    """Run a multi-turn agent pipeline, passing context forward."""
    banner(f"RUNNING: {mode_name}", Fore.BLUE)

    scenario_str = json.dumps(scenario, indent=2)
    context = f"FARM SCENARIO:\n{scenario_str}"

    t_start = time.time()

    for step in pipeline:
        name  = step["name"]
        color = step["color"]
        sys_p = step["system"]

        print(f"{color}{'─'*58}")
        print(f"  {name}")
        print(f"{'─'*58}{Style.RESET_ALL}")

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": sys_p},
                {"role": "user",   "content": context},
            ],
            temperature=0,
            max_tokens=400,
        )

        output = response.choices[0].message.content.strip()
        print(f"{color}{output}{Style.RESET_ALL}\n")

        # Pass output forward as context
        context += f"\n\n[{name} output]:\n{output}"
        time.sleep(0.3)  # brief pause for readability

    total_time = round(time.time() - t_start, 1)
    print(f"{Fore.GREEN}⏱  Total time: {total_time}s   |   Model: {MODEL}{Style.RESET_ALL}\n")
    return total_time


def main():
    parser = argparse.ArgumentParser(description="SmartAgMAS Live Demo")
    parser.add_argument("--mode", choices=["specialized", "general", "both"],
                        default="both", help="Which system to demo")
    parser.add_argument("--scenario", choices=["irrigation", "pest", "yield"],
                        default="irrigation", help="Scenario type to use")
    args = parser.parse_args()

    scenario = DEMO_SCENARIOS[args.scenario]

    print(f"\n{Back.GREEN}{Fore.WHITE}  🌿 SmartAgMAS — Live Demo  {Style.RESET_ALL}")
    print(f"   Scenario type : {args.scenario.upper()}")
    print(f"   Crop          : {scenario.get('crop', 'N/A')}")
    print(f"   Model         : {MODEL}")

    if args.mode in ("specialized", "both"):
        t_a = run_pipeline(SPECIALIZED_PIPELINE, scenario, "System A — SPECIALIZED MAS (4 agents)")

    if args.mode in ("general", "both"):
        t_b = run_pipeline(GENERAL_PIPELINE, scenario, "System B — NON-SPECIALIZED (1 agent)")

    if args.mode == "both":
        banner("COMPARISON SUMMARY", Fore.CYAN)
        print(f"  {'System A (Specialized)':<30} {t_a}s — 4 agents, critic-validated")
        print(f"  {'System B (Non-Specialized)':<30} {t_b}s — 1 agent, no review\n")
        print(f"  ➡  Observe the difference in specificity, reasoning depth,")
        print(f"     and quality of the final recommendation.\n")


if __name__ == "__main__":
    main()
