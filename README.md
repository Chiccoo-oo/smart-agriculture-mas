# 🌿 SmartAgMAS — Multi-Agent LLM System for Smart Agriculture

> **Research Project:** Evaluating the Impact of Role Specialization in Multi-Agent LLM Systems for Smart Agriculture

## 📁 Project Structure

```
SmartAgMAS/
├── agents/
│   ├── specialized_crew.py      # System A — 4 specialized agents
│   ├── nonspecialized_crew.py   # System B — single general agent
│   └── agent_definitions.py    # All agent configs in one place
├── data/
│   ├── scenario_generator.py   # Synthetic agricultural data
│   └── sample_scenarios.json   # 10 pre-built test scenarios
├── evaluation/
│   ├── scorer.py               # LLM-as-Judge + rubric scoring
│   └── metrics.py              # Accuracy, latency, consistency
├── results/
│   └── (auto-generated CSVs and charts go here)
├── tests/
│   └── test_agents.py          # Unit tests
├── demo/
│   └── demo.py                 # Live demo script for presentation
├── main.py                     # Run full experiment
├── requirements.txt            # All dependencies
├── .env.example                # API key template
└── README.md
```

## ⚡ Quick Start (5 minutes)

### Step 1 — Clone / Download
```bash
# If using Git:
git clone https://github.com/YOUR_USERNAME/SmartAgMAS.git
cd SmartAgMAS

# If downloaded as ZIP:
cd D:\SmartAgMAS
```

### Step 2 — Create Virtual Environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Add Your API Key
```bash
# Copy the example file
copy .env.example .env        # Windows
cp .env.example .env          # Mac/Linux

# Open .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-...your-key-here...
```

### Step 5 — Run the Demo
```bash
python demo/demo.py --mode specialized
python demo/demo.py --mode general
```

### Step 6 — Run Full Experiment
```bash
python main.py --scenarios 30 --output results/
```

## 📊 Results
After running, check `results/` for:
- `experiment_results.csv` — raw scores
- `comparison_chart.png` — accuracy bar chart
- `summary_report.txt` — auto-generated summary

## 🔑 Getting an OpenAI API Key
1. Go to https://platform.openai.com/api-keys
2. Click "Create new secret key"
3. Paste it into your `.env` file

> **Tip:** Use `gpt-4o-mini` in `.env` to reduce cost during testing. Switch to `gpt-4o` for final experiment runs.

## 📝 Citation
If you use this code in your research, please cite:
```
[Your Name], "Evaluating the Impact of Role Specialization in 
Multi-Agent LLM Systems for Smart Agriculture", 2025-2026.
```
