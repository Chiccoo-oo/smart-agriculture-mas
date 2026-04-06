"""
agents/agent_definitions.py
All agent configurations in one place.
Import from here so other modules stay clean.
"""

import os
from crewai import Agent
from crewai import LLM

from dotenv import load_dotenv

load_dotenv()

def get_llm():
    """Create and return the Groq LLM instance."""
    return LLM(
        model=f"groq/{os.getenv('MODEL_NAME', 'llama-3.1-8b-instant')}",
        temperature=float(os.getenv("TEMPERATURE", 0)),
        api_key=os.getenv("OPENAI_API_KEY"), 
        max_retries=5,
        timeout=60, # use GROQ_API_KEY, not OPENAI_API_KEY
    )

def make_planner(llm) -> Agent:
    return Agent(
        role="Agricultural Strategy Planner",
        goal=(
            "Decompose complex farm problems into clear, structured subtasks "
            "and define the optimal analysis strategy for the team."
        ),
        backstory=(
            "You are a senior agronomist with 25 years of experience managing "
            "large-scale farms across South Asia. You excel at breaking complex "
            "multi-factor agricultural problems into structured, actionable subtasks "
            "that domain specialists can solve efficiently. You always output structured JSON."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def make_analyst(llm) -> Agent:
    return Agent(
        role="Agricultural Data Analyst",
        goal=(
            "Process raw sensor readings, weather data, and crop databases to "
            "produce accurate, concise data summaries that drive decisions."
        ),
        backstory=(
            "You are an agricultural data scientist specializing in precision farming. "
            "You interpret IoT sensor outputs, weather API responses, and historical "
            "crop records. You identify patterns, anomalies, and risk signals. "
            "You always produce clean structured JSON reports."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def make_executor(llm) -> Agent:
    return Agent(
        role="Field Agronomist & Action Executor",
        goal=(
            "Generate specific, practical, quantified agricultural recommendations "
            "based on the data analyst's report."
        ),
        backstory=(
            "You are a certified field agronomist with deep expertise in irrigation "
            "scheduling, integrated pest management, and soil fertility. You translate "
            "data insights into precise, implementable farm actions — always with exact "
            "quantities (mm of water, kg/ha of fertilizer, days until next action). "
            "You never give vague advice."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def make_critic(llm) -> Agent:
    return Agent(
        role="Agricultural Decision Critic & Quality Controller",
        goal=(
            "Review recommendations for factual errors, hallucinations, "
            "and suboptimal advice before they reach the farmer."
        ),
        backstory=(
            "You are a rigorous agricultural peer reviewer with a background in both "
            "agronomy and AI safety. You check every recommendation against known "
            "agronomic science, flag hallucinated numbers or unsupported claims, "
            "and either approve or revise the recommendation. Your standard is: "
            "would a real farmer be harmed by following this advice?"
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def make_general_agent(llm) -> Agent:
    """System B — non-specialized baseline agent."""
    return Agent(
        role="General Farm Assistant",
        goal="Provide agricultural advice based on given farm data.",
        backstory=(
            "You are a general-purpose farming assistant with broad knowledge "
            "of agriculture. You handle all aspects of farm management advice."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
