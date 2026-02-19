"""FastAPI server exposing /chat endpoint for multi-agent system."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from orchestrator.agent import LLMAgent
from orchestrator.router import Router
from orchestrator.safety import passes_safety

# ---------------------------------------------------------------------------
# Configuration (paths hard-coded for demo; could be env vars)
# ---------------------------------------------------------------------------
AGENT_CONFIGS = {
    "designer": (Path("configs/designer.yaml"), Path("models/designer-dpo")),
    "finance": (Path("configs/finance.yaml"), Path("models/finance-dpo")),
    "infrastructure": (Path("configs/infrastructure.yaml"), Path("models/infrastructure-dpo")),
}

# ---------------------------------------------------------------------------
# Load agents
# ---------------------------------------------------------------------------
import yaml

agents: Dict[str, LLMAgent] = {}
for name, (cfg_path, model_dir) in AGENT_CONFIGS.items():
    if not model_dir.exists():
        print(f"[warn] Model path {model_dir} not found; {name} agent disabled.")
        continue
    with open(cfg_path, "r", encoding="utf-8") as f:
        persona_cfg = yaml.safe_load(f)
    agents[name] = LLMAgent(name, model_dir, persona_cfg)

if not agents:
    raise RuntimeError("No agents available. Train models before starting server.")

router = Router(agents)

# ---------------------------------------------------------------------------
# API schema
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    responses: Dict[str, str]  # agent_name -> completion

app = FastAPI(title="Multi-Agent Llama System")

# ---------------------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message")

    if not passes_safety(user_msg):
        raise HTTPException(status_code=400, detail="Unsafe input detected.")

    selected_agents = router.route(user_msg)
    outputs: Dict[str, str] = {}
    for agent in selected_agents:
        reply = agent.generate(user_msg)
        outputs[agent.name] = reply

    return ChatResponse(responses=outputs)