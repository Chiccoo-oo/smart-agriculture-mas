"""
agents/specialized_crew.py
System A — Role-Specialized Multi-Agent Pipeline
Pipeline: Planner → Analyst → Executor → Critic
"""

import json
from crewai import Task, Crew, Process
from agents.agent_definitions import get_llm, make_planner, make_analyst, make_executor, make_critic


def run_specialized(scenario: dict) -> dict:
    """
    Run the 4-agent specialized pipeline on a scenario.
    Returns a dict with all intermediate outputs + final recommendation.
    """
    llm = get_llm()
    planner  = make_planner(llm)
    analyst  = make_analyst(llm)
    executor = make_executor(llm)
    critic   = make_critic(llm)

    scenario_str = json.dumps(scenario, indent=2)

    # ── TASK 1: PLANNING ──────────────────────────────────────────
    task_plan = Task(
        description=f"""
        Analyze this agricultural scenario and produce a structured task plan.

        SCENARIO DATA:
        {scenario_str}

        Output valid JSON with exactly these keys:
        {{
          "problem_summary": "one sentence",
          "key_factors": ["factor1", "factor2", ...],
          "analysis_approach": "what the data analyst should focus on",
          "decision_criteria": "what the executor should optimize for",
          "urgency": "low | medium | high"
        }}
        Output ONLY the JSON. No extra text.
        """,
        expected_output="JSON task manifest",
        agent=planner,
    )

    # ── TASK 2: DATA ANALYSIS ─────────────────────────────────────
    task_analyze = Task(
        description=f"""
        Using the planning manifest from the previous task, analyze the agricultural data below.

        SCENARIO DATA:
        {scenario_str}

        Output valid JSON with exactly these keys:
        {{
          "data_quality": "good | partial | poor",
          "key_findings": ["finding1", "finding2", ...],
          "risk_factors": ["risk1", "risk2"],
          "critical_values": {{"metric_name": value, ...}},
          "recommendations_basis": "summary of data points driving the decision"
        }}
        Output ONLY the JSON. No extra text.
        """,
        expected_output="JSON data analysis report",
        agent=analyst,
        context=[task_plan],
    )

    # ── TASK 3: EXECUTION / RECOMMENDATION ────────────────────────
    task_execute = Task(
        description="""
        Based on the data analysis report from the previous task,
        generate a specific, quantified agricultural recommendation.

        Output valid JSON with exactly these keys:
        {
          "primary_action": "specific action with exact quantities",
          "timing": "when to execute (e.g., 'Within 24 hours', 'At dawn tomorrow')",
          "secondary_actions": ["action1", "action2"],
          "rationale": "why this recommendation, citing specific data values",
          "confidence_level": 0-10,
          "expected_outcome": "what result to expect"
        }
        Output ONLY the JSON. No extra text.
        """,
        expected_output="JSON recommendation",
        agent=executor,
        context=[task_plan, task_analyze],
    )

    # ── TASK 4: CRITIC REVIEW ─────────────────────────────────────
    task_critique = Task(
        description="""
        Review the recommendation from the previous task. Check:
        1. Are all numerical values agronomically realistic?
        2. Does the recommendation match the input data?
        3. Are there any hallucinated facts or unsupported claims?
        4. Is the recommendation safe to follow?
        5. Is anything critical missing?

        Output valid JSON with exactly these keys:
        {
          "verdict": "APPROVED" or "REVISED",
          "issues_found": ["issue1", "issue2"] or [],
          "final_recommendation": "the approved or corrected primary action (string)",
          "quality_score": 0-10,
          "critic_notes": "brief explanation of verdict"
        }
        Output ONLY the JSON. No extra text.
        """,
        expected_output="JSON quality review",
        agent=critic,
        context=[task_plan, task_analyze, task_execute],
    )

    # ── RUN CREW ──────────────────────────────────────────────────
    crew = Crew(
        agents=[planner, analyst, executor, critic],
        tasks=[task_plan, task_analyze, task_execute, task_critique],
        process=Process.sequential,
        verbose=True,
    )

    raw_output = crew.kickoff()

    return {
        "system": "specialized",
        "scenario_type": scenario.get("type"),
        "raw_output": str(raw_output),
        "task_outputs": {
            "plan":     str(task_plan.output)     if task_plan.output     else "",
            "analysis": str(task_analyze.output)  if task_analyze.output  else "",
            "execute":  str(task_execute.output)  if task_execute.output  else "",
            "critique": str(task_critique.output) if task_critique.output else "",
        }
    }
