"""Task router that delegates user queries to the most relevant agent(s)."""
from __future__ import annotations

import re
from typing import Dict, List

from orchestrator.agent import LLMAgent


class Router:
    """Keyword-based routing. Could be replaced by LLM in future."""

    def __init__(self, agents: Dict[str, LLMAgent]):
        self.agents = agents
        # Build keyword→agent lookup from their allowed domains
        self.keyword_map: Dict[str, str] = {}
        for name, agent in agents.items():
            for kw in agent.allowed:
                self.keyword_map[kw.replace("_", " ")]= name

    # ------------------------------------------------------------------
    def route(self, user_message: str) -> List[LLMAgent]:
        """Return list of agents relevant to message (at least one)."""
        user_low = user_message.lower()
        hits = [name for kw, name in self.keyword_map.items() if re.search(r"\b" + re.escape(kw) + r"\b", user_low)]
        if hits:
            return [self.agents[name] for name in set(hits)]
        # default: return all? Or meta agent. We'll return first agent (failover)
        return [next(iter(self.agents.values()))]