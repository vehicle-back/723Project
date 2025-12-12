from __future__ import annotations
import random
from typing import List, Dict, Any
from llm_client import call_gpt
from eoh_codegen import thought_to_code_llm, describe_td_schema, extract_pure_code

###############################################################
# ---- Helper: format parent individuals for prompts ----
###############################################################

def _format_indivs(parents: List[Dict[str, str]]) -> str:
    blocks = []
    for i, p in enumerate(parents, start=1):
        blocks.append(f"[P{i}] {p['algorithm']}")
    return "\n".join(blocks)


###############################################################
# ---- Operators: E1 / E2 / M1 / M2 / M3 ----
###############################################################

def E1_new(td_example: Dict[str, Any], model="gpt-4.1-mini") -> Dict[str, str]:
    """Create a new heuristic (full exploration)."""
    schema = ", ".join(sorted(td_example.keys()))
    prompt = f"""
        Create a NEW heuristic rule (1 sentence) for routing.
        td keys: {schema}.
        Do NOT reference known algorithms (2-opt, tabu, etc).
        Only output the heuristic sentence.
    """
    thought = call_gpt(prompt, model=model, temp=0.9).strip()
    # Use keyword for `model` to match thought_to_code_llm signature
    code = thought_to_code_llm(thought, td_example, model=model)
    return {"algorithm": thought, "code": code}


def E2_backbone(parents: List[Dict[str, str]], td_example: Dict[str, Any], model="gpt-4.1-mini") -> Dict[str, str]:
    """Extract backbone from multiple parents → new heuristic."""
    parent_txt = _format_indivs(parents)
    prompt = f"""
        Given the following parent heuristics:

        {parent_txt}

        Step1: Identify their COMMON BACKBONE idea (brief).
        Step2: Create a NEW heuristic sentence inspired by the backbone.

        Output ONLY Step2 (a single sentence).
    """
    thought = call_gpt(prompt, model=model, temp=0.6).strip()
    code = thought_to_code_llm(thought, td_example, model=model)
    return {"algorithm": thought, "code": code}

def M1_structural(
    parent: Dict[str, str],
    td_example: Dict[str, Any],
    model: str = "gpt-4.1-mini",
) -> Dict[str, str]:
    """
    M1: Structural mutation — change the decision structure of the heuristic.
    This typically alters which features are used or how they are combined.

    Args:
        parent:     {"algorithm": str, "code": str}
        td_example: dict for td schema
        model:      LLM model name

    Returns:
        A new individual: {"algorithm": thought, "code": python_code}
    """
    algo = parent.get("algorithm", "").strip()
    code = parent.get("code", "").strip()

    # VERY IMPORTANT:
    # Avoid putting triple-backticks inside triple-quoted Python strings.
    # If necessary, break the backticks into `"```"`.
    # This avoids GPT eating the rest of the file.

    prompt = (
        "You are mutating a routing heuristic.\n\n"
        "Here is the existing heuristic:\n"
        f"\"\"\"{algo}\"\"\"\n\n"
        "Here is the existing implementation:\n"
        "```\n"
        f"{code}\n"
        "```\n\n"
        "Task:\n"
        "- Mutate the heuristic by CHANGING ITS DECISION STRUCTURE.\n"
        "- You may change which features are used (distance, demand, time windows,\n"
        "  capacity, slack time, remaining horizon, etc.).\n"
        "- You may change how these features are combined (min, max, weighted sum,\n"
        "  normalization, ratios, penalties, etc.).\n"
        "- The new heuristic must still be a SINGLE English sentence.\n"
        "- It must be **meaningfully** different from the parent.\n\n"
        "Output ONLY the new heuristic sentence. No explanation.\n"
    )

    # Generate new heuristic thought
    thought = call_gpt(prompt, model=model, temp=0.7).strip()

    # Convert thought → code
    new_code = thought_to_code_llm(thought, td_example, model=model)

    return {"algorithm": thought, "code": new_code}

def M2_param(
    parent: Dict[str, str],
    td_example: Dict[str, Any],
    model: str = "gpt-4.1-mini",
) -> Dict[str, str]:
    """
    M2: Parameter mutation — adjust weights / thresholds / priorities
    without changing the fundamental decision structure.

    Args:
        parent:     {"algorithm": str, "code": str}
        td_example: td schema for codegen
        model:      LLM model name

    Returns:
        {"algorithm": new_thought, "code": new_code}
    """

    algo = parent.get("algorithm", "").strip()
    code = parent.get("code", "").strip()

    prompt = (
        "You will MUTATE a routing heuristic by adjusting ONLY its PARAMETERS,\n"
        "not its structural logic.\n\n"
        "Original heuristic:\n"
        f"\"\"\"{algo}\"\"\"\n\n"
        "Original implementation:\n"
        "```\n"
        f"{code}\n"
        "```\n\n"
        "Task:\n"
        "- Modify numeric relationships (e.g., weights, ratios, priorities).\n"
        "- Keep the overall decision structure the SAME.\n"
        "- Keep it as ONE sentence.\n"
        "- It must be subtly but meaningfully different.\n\n"
        "Output ONLY the new heuristic sentence."
    )

    # Generate mutated heuristic (param-level)
    thought = call_gpt(prompt, model=model, temp=0.45).strip()

    # Convert thought → code
    new_code = thought_to_code_llm(thought, td_example, model=model)

    return {"algorithm": thought, "code": new_code}

def M2_param(
    parent: Dict[str, str],
    td_example: Dict[str, Any],
    model: str = "gpt-4.1-mini",
) -> Dict[str, str]:
    """
    M2: Parameter mutation — adjust weights / thresholds / priorities
    without changing the fundamental decision structure.

    Args:
        parent:     {"algorithm": str, "code": str}
        td_example: td schema for codegen
        model:      LLM model name

    Returns:
        {"algorithm": new_thought, "code": new_code}
    """

    algo = parent.get("algorithm", "").strip()
    code = parent.get("code", "").strip()

    prompt = (
        "You will MUTATE a routing heuristic by adjusting ONLY its PARAMETERS,\n"
        "not its structural logic.\n\n"
        "Original heuristic:\n"
        f"\"\"\"{algo}\"\"\"\n\n"
        "Original implementation:\n"
        "```\n"
        f"{code}\n"
        "```\n\n"
        "Task:\n"
        "- Modify numeric relationships (e.g., weights, ratios, priorities).\n"
        "- Keep the overall decision structure the SAME.\n"
        "- Keep it as ONE sentence.\n"
        "- It must be subtly but meaningfully different.\n\n"
        "Output ONLY the new heuristic sentence."
    )

    # Generate mutated heuristic (param-level)
    thought = call_gpt(prompt, model=model, temp=0.45).strip()

    # Convert thought → code
    new_code = thought_to_code_llm(thought, td_example, model)

    return {"algorithm": thought, "code": new_code}


# ============================================================
#   M3 — Micro-mutation (small perturbation, noise-like changes)
# ============================================================
def M3_micro(
    parent: Dict[str, str],
    td_example: Dict[str, Any],
    model="gpt-4.1-mini"
):
    """
    M3: Micro mutation — tiny conceptual tweaks,
    e.g., softening a condition, slightly shifting attention,
    adding a mild bias term, etc.
    """
    algo = parent["algorithm"]

    prompt = (
        "Perform a MICRO-MUTATION on the following heuristic.\n"
        "This means a **very small, subtle change** that still affects behavior.\n\n"
        "Original heuristic:\n"
        f"\"\"\"{algo}\"\"\"\n\n"
        "Requirements:\n"
        "- The modification must be SMALL.\n"
        "- Still ONE sentence.\n"
        "- Should meaningfully alter behavior but keep the same logic family.\n"
        "Output ONLY the new heuristic sentence."
    )

    thought = call_gpt(prompt, model=model, temp=0.3).strip()
    new_code = thought_to_code_llm(thought, td_example, model=model)

    return {"algorithm": thought, "code": new_code}
