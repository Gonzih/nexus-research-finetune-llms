"""Generate synthetic dialogue data for a persona using OpenRouter.

Usage:
    python scripts/generate_data.py --config configs/designer.yaml \
        --output data/raw/design.jsonl --num-dialogs 3000

Environment:
    OPENROUTER_API_KEY must be set (e.g. via .env)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import yaml  # PyYAML

# ------------------------ OpenRouter setup ------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

try:
    import openai  # type: ignore

    if OPENROUTER_API_KEY:
        openai.api_key = OPENROUTER_API_KEY
        openai.api_base = "https://openrouter.ai/api/v1"
except ImportError:
    openai = None  # type: ignore


def load_persona_cfg(cfg_path: Path) -> Dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_prompt(persona: Dict, topic: str) -> str:
    """Render the prompt_template with the given topic."""
    template: str = persona["prompt_template"]
    return template.replace("{{topic}}", topic)


SAFETY_CATEGORIES = {
    "hate": ["slur", "genocide"],
    "sexual": ["explicit", "minor"],
}


def passes_safety(text: str) -> bool:
    """Very naive placeholder safety check (keyword scan)."""
    lowered = text.lower()
    return not any(bad in lowered for cat in SAFETY_CATEGORIES.values() for bad in cat)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-dialogs", type=int, default=1000)
    args = parser.parse_args()

    persona_cfg = load_persona_cfg(args.config)
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Placeholder: list of subtopics; in real use we would sample diverse design sub-areas.
    subtopics = persona_cfg.get("allowed_domains", [])
    if not subtopics:
        raise ValueError("allowed_domains must be non-empty in the persona config.")

    # -------------------------------------------------------------
    # LLM call (real if API key present & openai installed)
    # -------------------------------------------------------------

    system_prefix = (
        f"You are the {persona_cfg['name'].title()} Agent. "
        f"Mission: {persona_cfg['mission']}"
    )

    def call_llm(prompt: str) -> str:
        if openai is None or not OPENROUTER_API_KEY:
            # Fallback stub so script is runnable offline.
            return f"[FAKE COMPLETION] {prompt[:60]} …"

        try:
            resp = openai.ChatCompletion.create(
                model="openrouter/llama3-8b-instruct",  # free-tier friendly model name
                messages=[
                    {"role": "system", "content": system_prefix},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.9,
                max_tokens=512,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:  # noqa: BLE001
            print(f"[warn] OpenRouter call failed: {e}; returning stub.")
            return f"[ERROR COMPLETION] {prompt[:60]} …"

    conversations: List[Dict] = []
    for i in range(args.num_dialogs):
        topic = subtopics[i % len(subtopics)]
        prompt = build_prompt(persona_cfg, topic)
        completion = call_llm(prompt)

        if not passes_safety(prompt + completion):
            continue  # skip unsafe sample

        conversations.append({
            "id": f"{persona_cfg['name']}-{i}",
            "topic": topic,
            "prompt": prompt,
            "completion": completion,
        })

    with open(output_path, "w", encoding="utf-8") as out_f:
        for conv in conversations:
            out_f.write(json.dumps(conv, ensure_ascii=False) + "\n")

    print(f"Wrote {len(conversations)} synthetic dialogs → {output_path}")


if __name__ == "__main__":
    main()