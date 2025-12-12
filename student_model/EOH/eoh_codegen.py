from llm_client import call_gpt
from typing import Dict, Any, List

# llm_codegen.py
import traceback

import re

def extract_pure_code(raw: str) -> str:
    """Extract pure Python code from an LLM output that may contain markdown fences."""
    text = raw.strip()

    # Case 1: triple backticks ```python ... ```
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # Case 2: any triple backticks ``` ... ```
    m = re.search(r"```(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()

    # Case 3: remove stray backticks
    text = text.strip("`").strip()

    return text

# ============================================================
#  Part 1 : Automatically describe td structure for the LLM
# ============================================================
def describe_td_schema(td: Dict[str, Any]) -> str:
    """
    Convert the TensorDict-derived Python dict into a human-readable description
    to guide the LLM when generating heuristic code.
    """
    lines: List[str] = []
    lines.append("The input `td` is a Python dict of numpy arrays.")
    lines.append("Each key describes part of the routing state.\n")

    lines.append("Available keys with shapes:")
    for k, v in td.items():
        shape = getattr(v, "shape", None)
        dtype = getattr(v, "dtype", None)
        lines.append(f"- td['{k}']: shape={shape}, dtype={dtype}")

    keys = set(td.keys())

    lines.append("\nSemantic notes:")

    # Common routing fields
    if "locs" in keys:
        lines.append("- td['locs']: [B, N, 2], coordinates for depot + customers.")
    if "current_loc" in keys:
        lines.append("- td['current_loc']: [B, 2], current vehicle location.")
    if "distances" in keys:
        lines.append("- td['distances']: [B, N], distance to each node.")
    if "durations" in keys:
        lines.append("- td['durations']: [B, N], travel times to each node.")

    # CVRP
    if "demand" in keys:
        lines.append("- td['demand']: [B, N], demand for depot + customers.")


    if "vehicle_capacity" in keys:
        lines.append("- td['vehicle_capacity']: [B,1], capacity of vehicle.")
    if "used_capacity" in keys:
        lines.append("- td['used_capacity']: [B,1], current load.")

    # CVRPTW
    if "time_windows" in keys:
        lines.append("- td['time_windows']: [B, N, 2], TW start/end for each node.")
    if "current_time" in keys:
        lines.append("- td['current_time']: [B,1], current simulation time.")

    # Forbidden keys
    forbidden_detected = []
    for f in ["action_mask", "visited", "done", "terminated"]:
        if f in keys:
            forbidden_detected.append(f)

    if forbidden_detected:
        lines.append("\nForbidden keys (heuristics MUST NOT use these):")
        for f in forbidden_detected:
            lines.append(f"- td['{f}']")

    return "\n".join(lines)



# ============================================================
#  Part 2 : Prompt template for thought -> code
# ============================================================
TRANSLATION_PROMPT = """
You are an expert in Combinatorial Optimization heuristics.

You must write a Python function:

    def score(td):

Rules:
- td is a Python dict of numpy arrays.
- You MUST use ONLY numpy (no torch).
- The output MUST be a numpy array of shape [B, N].
- Do NOT modify td in-place.
- Do NOT use recursion.
- Do NOT add comments or explanation — only executable code.
- Forbidden keys (must not be referenced at all): {forbidden_keys}

The structure of td is:
{td_schema}

Heuristic idea (in natural language):
\"\"\"{thought}\"\"\"

Now output ONLY valid Python code defining:

def score(td):
    ...
"""

# ============================================================
#  Part 4 : Main entry — from thought -> executable code
# ============================================================
def thought_to_code_llm(
    thought: str,
    td: Dict[str, Any],
    forbidden_keys: List[str] | None = None,
    model: str = "gpt-4.1-mini",
) -> str:
    """
    Convert a natural-language heuristic description into executable Python code.

    Args:
        thought:         Natural-language heuristic idea.
        td:              Python dict of numpy arrays (evaluator.td).
        forbidden_keys:  Keys that the heuristic MUST NOT use
                         (e.g. environment-internal fields).
        model:           Model name for the LLM.

    Returns:
        code: Python source code string defining score(td).
    """
    # Build td schema description for the prompt
    td_schema = describe_td_schema(td)

    # Default forbidden keys: typical environment-internal fields
    if forbidden_keys is None:
        forbidden_keys = ["action_mask", "done", "terminated", "visited"]

    prompt = TRANSLATION_PROMPT.format(
        thought=thought,
        td_schema=td_schema,
        forbidden_keys=", ".join(forbidden_keys),
    )

    raw = call_gpt(prompt, model=model)

    code = extract_pure_code(raw)


    # Optional: light sanity check (you can also remove this if you want it ultra-minimal)
    try:
        local_vars: Dict[str, Any] = {}
        exec(code, {}, local_vars)
        if "score" not in local_vars:
            print("Warning: generated code does not define score(td).")
    except Exception as e:
        print("Warning: generated code failed to exec:", e)

    return code

