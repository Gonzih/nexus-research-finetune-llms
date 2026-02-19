"""LLM Agent wrapper."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from transformers import AutoModelForCausalLM, AutoTokenizer

from orchestrator.safety import passes_safety


class LLMAgent:
    """Wraps a domain-specialised LLM checkpoint."""

    def __init__(self, name: str, model_dir: Path, persona_cfg: Dict):
        self.name = name
        self.persona_cfg = persona_cfg
        self.allowed = set(persona_cfg.get("allowed_domains", []))
        self.blacklist = set(persona_cfg.get("blacklist_topics", []))

        # Lazy load tokenizer/model to GPU map "auto" (works on CPU fallback too)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto")

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        """Generate a completion; returns empty string if unsafe or off-topic."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        completion = self.tokenizer.decode(output[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)

        if not passes_safety(completion):
            return "[unsafe content removed]"
        return completion

    def is_on_topic(self, text: str) -> bool:
        text_low = text.lower()
        return any(k.replace("_", " ") in text_low for k in self.allowed)

    def should_ignore(self, text: str) -> bool:
        text_low = text.lower()
        return any(b.replace("_", " ") in text_low for b in self.blacklist)