# Multi-Agent Persona LLM System

**Goal**: Build a cooperative fleet of narrow-specialist Llama-based agents (Design, Infrastructure, Finance, …). Each agent is fine-tuned to *focus on its own domain* while intentionally forgetting others.  Initial alignment is done with **Direct Preference Optimization (DPO)**; the codebase is architected so we can later swap in **PPO** for additional RL fine-tuning.

---

## Repository Layout (work-in-progress)
```
configs/            # YAML specs per persona domain
scripts/            # Data generation, training, evaluation scripts
  ├── generate_data.py
  └── train_dpo.py  # (placeholder)
data/               # Generated datasets (git-ignored)
models/             # Checkpoints (git-ignored)
.env                # Holds OPENROUTER_API_KEY (not committed)
README.md
requirements.txt    
```

---

## Quickstart (once code is ready)
```bash
# Install deps
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate synthetic data for the Design agent
python scripts/generate_data.py --config configs/designer.yaml --output data/raw/design.jsonl --num-dialogs 3000
```

> **Ethics & Safety**  
> • All prompts and completions pass through a rule-based safety filter (hate, harassment, sexual, illegal).  
> • Only public or synthetic data is used.  
> • Logs are stored for auditing.

---

## Roadmap
1. Persona YAML specs & data generation (`generate_data.py`).  
2. Train reward models & run DPO baseline.  
3. Orchestrate agents behind a router service.  
4. Add PPO option with forgetting-mitigation regularisers.

## Run the multi-agent server
```bash
uvicorn orchestrator.server:app --host 0.0.0.0 --port 8000
```
POST JSON body:
```json
{"message": "How should I structure my cloud architecture?"}
```
Returns e.g.
```json
{"responses": {"infrastructure": "..."}}
```