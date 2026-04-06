"""
agents/nonspecialized_crew.py
System B — Non-Specialized Single-Agent Baseline
One general agent handles planning, analysis, execution, and review.
"""

import json
from crewai import Task, Crew, Process
from agents.agent_definitions import get_llm, make_general_agent


def run_nonspecialized(scenario: dict) -> dict:
    """
    Run the single general agent on a scenario.
    Same input/output format as specialized for fair comparison.
    """
    llm = get_llm()
    agent = make_general_agent(llm)
    scenario_str = json.dumps(scenario, indent=2)

    task = Task(
        description=f"""
        You are a farming assistant. Analyze this agricultural scenario completely
        and provide a full recommendation.

        SCENARIO DATA:
        {scenario_str}

        You must handle ALL of the following yourself:
        - Understand the problem
        - Analyze the data
        - Generate a specific recommendation
        - Check your own recommendation for errors

        Output valid JSON with exactly these keys:
        {{
          "problem_summary": "one sentence",
          "key_findings": ["finding1", "finding2"],
          "primary_action": "specific action with exact quantities",
          "timing": "when to execute",
          "rationale": "your reasoning",
          "confidence_level": 0-10,
          "self_check": "any issues you noticed in your own recommendation"
        }}
        Output ONLY the JSON. No extra text.
        """,
        expected_output="JSON recommendation",
        agent=agent,
    )

    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    raw_output = crew.kickoff()

    return {
        "system": "nonspecialized",
        "scenario_type": scenario.get("type"),
        "raw_output": str(raw_output),
        "task_outputs": {
            "single_pass": str(task.output) if task.output else "",
        }
    }
