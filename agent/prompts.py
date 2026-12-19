"""Load versioned system prompts from the project prompt configuration."""

from pathlib import Path

import yaml


PROMPT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "prompts.yml"
_PROMPT_CONFIG = yaml.safe_load(PROMPT_CONFIG_PATH.read_text(encoding="utf-8"))

if not isinstance(_PROMPT_CONFIG, dict):
    raise ValueError(f"Invalid prompt configuration: {PROMPT_CONFIG_PATH}")

_SYSTEM_PROMPTS = _PROMPT_CONFIG.get("system_prompts")
if not isinstance(_SYSTEM_PROMPTS, dict):
    raise ValueError(f"Missing system_prompts in {PROMPT_CONFIG_PATH}")


def _read_prompt(name: str) -> tuple[str, str]:
    entry = _SYSTEM_PROMPTS.get(name)
    if not isinstance(entry, dict):
        raise ValueError(f"Missing system prompt '{name}' in {PROMPT_CONFIG_PATH}")

    version = entry.get("version")
    content = entry.get("content")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"Missing version for system prompt '{name}'")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"Missing content for system prompt '{name}'")

    return content.strip(), version


CUSTOMER_RESPONSE_SYSTEM_PROMPT, CUSTOMER_RESPONSE_PROMPT_VERSION = _read_prompt(
    "customer_response"
)
TOOL_PLANNER_SYSTEM_PROMPT, TOOL_PLANNER_PROMPT_VERSION = _read_prompt(
    "tool_planner"
)
