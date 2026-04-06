"""
main.py
Full experiment runner — System A vs System B comparison.

Usage:
    python main.py                          # default: 10 scenarios per type
    python main.py --scenarios 5            # quick test: 5 per type
    python main.py --scenarios 30           # full experiment: 30 per type
    python main.py --type irrigation        # run one scenario type only
    python main.py --skip-eval              # skip LLM scoring (save API cost)
"""

import os
import sys
import time
import json
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from colorama import Fore, Style, init as colorama_init

# Load .env before any other local imports
from dotenv import load_dotenv
load_dotenv()

colorama_init()

from data.scenario_generator import generate_batch, GENERATORS
from agents.specialized_crew import run_specialized
from agents.nonspecialized_crew import run_nonspecialized
from evaluation.scorer import evaluate_output, print_score_table
from evaluation.metrics import compute_summary, plot_accuracy_comparison, save_summary_report


def check_api_key():
    key = os.getenv("OPENAI_API_KEY", "")
    if not key or key == "sk-your-key-here":
        print(f"\n{Fore.RED}❌ ERROR: OPENAI_API_KEY not set.{Style.RESET_ALL}")
        print("  1. Copy .env.example → .env")
        print("  2. Add your API key to .env")
        print("  3. Re-run this script\n")
        sys.exit(1)
    print(f"{Fore.GREEN}✅ API key found.{Style.RESET_ALL}")


def run_experiment(n_per_type: int = 10, type_filter: str = None, skip_eval: bool = False):
    """
    Main experiment loop.
    Runs each scenario through both systems, scores outputs, saves results.
    """
    Path("results").mkdir(exist_ok=True)

    # Generate scenarios
    if type_filter:
        scenarios = [GENERATORS[type_filter](seed=42 + i) for i in range(n_per_type)]
        for i, s in enumerate(scenarios):
            s["scenario_id"] = f"{type_filter}_{i+1:02d}"
    else:
        scenarios = generate_batch(n_per_type=n_per_type)

    print(f"\n{Fore.GREEN}🌿 SmartAgMAS Experiment{Style.RESET_ALL}")
    print(f"   Scenarios: {len(scenarios)}")
    print(f"   Systems:   Specialized MAS  vs  Non-Specialized")
    print(f"   Model:     {os.getenv('MODEL_NAME', 'gpt-4o-mini')}")
    print(f"   Scoring:   {'DISABLED (--skip-eval)' if skip_eval else 'LLM-as-Judge'}\n")

    all_rows = []

    for scenario in tqdm(scenarios, desc="Running scenarios"):
        sid   = scenario.get("scenario_id", "?")
        stype = scenario.get("type", "?")

        print(f"\n{'─'*55}")
        print(f"▶  Scenario {sid} ({stype})")
        print(f"{'─'*55}")

        row = {
            "scenario_id":   sid,
            "scenario_type": stype,
            "scenario_json": json.dumps(scenario),
        }

        # ── System A — Specialized ──────────────────────────────
        print(f"\n{Fore.GREEN}[System A] Specialized MAS...{Style.RESET_ALL}")
        t0 = time.time()
        try:
            result_a = run_specialized(scenario)
            output_a = result_a["raw_output"]
            row["output_specialized"] = output_a
            row["latency_specialized_s"] = round(time.time() - t0, 2)
            row["error_specialized"] = ""
        except Exception as e:
            print(f"  {Fore.RED}Error in System A: {e}{Style.RESET_ALL}")
            row["output_specialized"] = ""
            row["latency_specialized_s"] = -1
            row["error_specialized"] = str(e)
            output_a = ""

        # ── System B — Non-Specialized ──────────────────────────
        print(f"\n{Fore.YELLOW}[System B] Non-Specialized...{Style.RESET_ALL}")
        t0 = time.time()
        try:
            result_b = run_nonspecialized(scenario)
            output_b = result_b["raw_output"]
            row["output_nonspecialized"] = output_b
            row["latency_nonspecialized_s"] = round(time.time() - t0, 2)
            row["error_nonspecialized"] = ""
        except Exception as e:
            print(f"  {Fore.RED}Error in System B: {e}{Style.RESET_ALL}")
            row["output_nonspecialized"] = ""
            row["latency_nonspecialized_s"] = -1
            row["error_nonspecialized"] = str(e)
            output_b = ""

        # ── Evaluation ──────────────────────────────────────────
        if not skip_eval and output_a and output_b:
            print(f"\n{Fore.CYAN}[Scorer] Evaluating outputs...{Style.RESET_ALL}")
            scores_a = evaluate_output(output_a, scenario, system_name="specialized")
            scores_b = evaluate_output(output_b, scenario, system_name="nonspecialized")
            print_score_table(scores_a, scores_b)

            for k, v in scores_a.items():
                row[f"score_a_{k}"] = v
            for k, v in scores_b.items():
                row[f"score_b_{k}"] = v

        all_rows.append(row)
        time.sleep(10)

        # Save after every scenario (crash safety)
        pd.DataFrame(all_rows).to_csv("results/experiment_results.csv", index=False)

    # ── Final Analysis ──────────────────────────────────────────────
    df = pd.DataFrame(all_rows)
    df.to_csv("results/experiment_results.csv", index=False)
    print(f"\n{Fore.GREEN}✅ Raw results saved to results/experiment_results.csv{Style.RESET_ALL}")

    if not skip_eval and len(df) > 0:
        # Build a scoring dataframe in long format for metrics
        score_rows = []
        for _, r in df.iterrows():
            for sys_key, sys_name in [("a", "specialized"), ("b", "nonspecialized")]:
                score_row = {"system": sys_name, "scenario_type": r["scenario_type"]}
                for col in ["accuracy", "reasoning_clarity", "completeness",
                            "error_count", "confidence_match", "overall_quality"]:
                    val = r.get(f"score_{sys_key}_{col}")
                    if val is not None:
                        score_row[col] = val
                lat_col = f"latency_{sys_name}_s"
                score_row["latency_s"] = r.get(lat_col, 0)
                score_rows.append(score_row)

        scores_df = pd.DataFrame(score_rows)
        scores_df.to_csv("results/scores_long.csv", index=False)

        if "accuracy" in scores_df.columns and scores_df["accuracy"].notna().any():
            plot_accuracy_comparison(scores_df)
            save_summary_report(scores_df)
        else:
            print(f"{Fore.YELLOW}⚠ No scores to chart (all scenarios may have errored).{Style.RESET_ALL}")

    print(f"\n{Fore.GREEN}🎉 Experiment complete!{Style.RESET_ALL}")
    print("   Check the results/ folder for CSV, charts, and report.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmartAgMAS Experiment Runner")
    parser.add_argument("--scenarios", type=int, default=10,
                        help="Number of scenarios per type (default: 10)")
    parser.add_argument("--type", choices=["irrigation", "pest", "yield"],
                        default=None, help="Run only one scenario type")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip LLM scoring (faster, cheaper)")
    args = parser.parse_args()

    check_api_key()
    run_experiment(
        n_per_type=args.scenarios,
        type_filter=args.type,
        skip_eval=args.skip_eval,
    )
