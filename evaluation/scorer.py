"""
evaluation/scorer.py
LLM-as-Judge evaluation + rubric-based scoring.
"""

import os
import json
import re
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("OPENAI_API_KEY"))

# ── REFERENCE ANSWERS (ground truth for scoring) ──────────────────
# These are expert-validated "ideal" answers per scenario type.
# In a real study you'd have 1 reference per scenario; here we use
# type-level reference templates for automated scoring.

REFERENCE_TEMPLATES = {
    "irrigation_decision": (
        "Check soil moisture against field capacity and wilting point. "
        "If soil moisture < 60% of field capacity, irrigate. "
        "Irrigation amount = (field_capacity - current_moisture) × root_depth × area. "
        "Consider rainfall forecast before irrigating. State exact mm and timing."
    ),
    "pest_detection": (
        "Identify the most likely pest/disease from symptoms and environmental conditions. "
        "Recommend integrated pest management: start with least toxic option. "
        "Specify active ingredient, dosage per hectare, application method, and waiting period."
    ),
    "yield_optimization": (
        "Assess soil nutrient deficiencies against crop requirements. "
        "Recommend NPK application rates in kg/ha based on soil test and target yield. "
        "Consider soil pH correction if needed. Suggest crop rotation for nitrogen fixation."
    ),
}


def evaluate_output(
    output_text: str,
    scenario: dict,
    system_name: str = "unknown"
) -> dict:
    """
    Use LLM-as-Judge to score an agent output.
    Returns a dict of numeric scores.
    """
    scenario_type = scenario.get("type", "unknown")
    reference = REFERENCE_TEMPLATES.get(scenario_type, "Provide a complete, accurate recommendation.")

    prompt = f"""
You are an expert agricultural AI evaluator. Score the following system output strictly.

SCENARIO TYPE: {scenario_type}
INPUT DATA: {json.dumps(scenario, indent=2)}
REFERENCE APPROACH: {reference}
SYSTEM OUTPUT TO EVALUATE: {output_text[:2000]}

Score on these dimensions (return ONLY valid JSON, no other text):
{{
  "accuracy": <0-10, factual correctness and alignment with agronomic science>,
  "reasoning_clarity": <0-5, is the reasoning explained step by step>,
  "completeness": <0-5, are all required fields present with specific values>,
  "error_count": <integer, number of factually wrong or hallucinated claims>,
  "confidence_match": <0-5, does stated confidence match actual quality>,
  "overall_quality": <0-10, holistic expert judgment>
}}
"""

    try:
        response = client.chat.completions.create(
            model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown code fences if present
        raw = re.sub(r"```json|```", "", raw).strip()
        scores = json.loads(raw)
    except Exception as e:
        print(f"  ⚠️  Scorer error: {e}")
        scores = {
            "accuracy": 0, "reasoning_clarity": 0, "completeness": 0,
            "error_count": 99, "confidence_match": 0, "overall_quality": 0,
        }

    scores["system"] = system_name
    scores["scenario_type"] = scenario_type
    return scores


def print_score_table(scores_a: dict, scores_b: dict):
    """Pretty-print a side-by-side comparison of scores."""
    from colorama import Fore, Style, init
    init()

    metrics = ["accuracy", "reasoning_clarity", "completeness",
               "error_count", "confidence_match", "overall_quality"]

    print(f"\n{'─'*60}")
    print(f"{'METRIC':<25} {'SPECIALIZED':>12} {'NON-SPEC':>12}")
    print(f"{'─'*60}")

    for m in metrics:
        a_val = scores_a.get(m, "N/A")
        b_val = scores_b.get(m, "N/A")

        # Color: green if specialized wins, red if not (except error_count where lower is better)
        if m == "error_count":
            winner = Fore.GREEN if (isinstance(a_val, (int, float)) and isinstance(b_val, (int, float)) and a_val <= b_val) else Fore.RED
        else:
            winner = Fore.GREEN if (isinstance(a_val, (int, float)) and isinstance(b_val, (int, float)) and a_val >= b_val) else Fore.RED

        print(f"{m:<25} {winner}{str(a_val):>12}{Style.RESET_ALL} {str(b_val):>12}")

    print(f"{'─'*60}\n")
