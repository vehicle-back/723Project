import torch
from torch import Tensor
import torch
from entmax import entmax15
import traceback
from typing import List, Dict, Any
import numpy as np
import math
@torch.no_grad()
def masked_topk_accuracy(
    teacher_logits: Tensor,
    heuristic_logits: Tensor,
    action_mask: Tensor,
    k: int = 3,
) -> Tensor:
    """
    Compute Top-K accuracy after applying action_mask.

    For each sample:
      - Restrict to feasible actions (mask == 1).
      - Teacher: take top-K actions among feasible actions.
      - Heuristic: take argmax among feasible actions.
      - A sample is correct if the chosen action is within teacher's top-K.

    If a sample has no feasible actions, it is skipped.

    Args:
        teacher_logits: [B, N] tensor of teacher logits.
        heuristic_logits: [B, N] tensor of heuristic logits.
        action_mask: [B, N] bool or {0,1} tensor, 1 = feasible.
        k: Top-K threshold.

    Returns:
        accuracy: scalar tensor in [0, 1].
    """
    # Ensure mask is boolean
    mask = action_mask.bool()
    B, N = teacher_logits.shape

    correct = 0
    valid = 0

    for b in range(B):
        feasible = mask[b]  # [N]
        num_feasible = feasible.sum().item()
        if num_feasible == 0:
            # No feasible actions, skip this sample
            continue

        # Restrict logits to feasible actions only
        t_logits_feas = teacher_logits[b, feasible]     # [F]
        h_logits_feas = heuristic_logits[b, feasible]   # [F]

        # Effective K cannot exceed number of feasible actions
        k_eff = min(k, t_logits_feas.size(0))

        # Teacher top-k (local indices in feasible subset)
        topk_local_idx = torch.topk(t_logits_feas, k=k_eff, dim=-1).indices  # [k_eff]

        # Heuristic chosen action among feasible ones (local index)
        chosen_local = torch.argmax(h_logits_feas, dim=-1)  # scalar

        # Check if chosen action is in teacher's top-k set
        if (topk_local_idx == chosen_local).any():
            correct += 1

        valid += 1

    if valid == 0:
        # No valid samples, return 0.0 to avoid NaN
        return torch.tensor(0.0, device=teacher_logits.device)

    acc = correct / valid
    return torch.tensor(acc, dtype=torch.float32, device=teacher_logits.device)




@torch.no_grad()
def masked_kl_divergence(
    teacher_logits: torch.Tensor,
    heuristic_logits: torch.Tensor,
    action_mask: torch.Tensor,
    prob_fn: str = "softmax",  # "softmax" or "entmax15"
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute mean KL divergence over feasible actions only:
        KL(P_teacher || P_heuristic)

    prob_fn:
        - "softmax"   → use torch.softmax
        - "entmax15"  → use entmax15 from entmax package

    Notes:
        - When using entmax15, distributions may contain zeros → eps avoids NaN.
        - Samples with no feasible actions are skipped.
    """
    B, N = teacher_logits.shape
    mask = action_mask.bool()

    if prob_fn == "softmax":
        def prob(x): return torch.softmax(x, dim=-1)
    elif prob_fn == "entmax15":
        def prob(x): return entmax15(x, dim=-1)
    else:
        raise ValueError(f"Unknown prob_fn: {prob_fn}")

    kl_list = []

    for b in range(B):
        feas = mask[b]
        if feas.sum() == 0:
            continue

        t = teacher_logits[b, feas]
        h = heuristic_logits[b, feas]

        p_t = prob(t)
        p_h = prob(h)

        # KL(P_t || P_h)
        kl = (p_t * (torch.log(p_t + eps) - torch.log(p_h + eps))).sum()
        kl_list.append(kl)

    if len(kl_list) == 0:
        return torch.tensor(0.0, device=teacher_logits.device)

    return torch.stack(kl_list).mean()

class HeuristicEvaluator:
    def __init__(self, td_np, mask_np, teacher_logits_np, topk=3, prob_fn="entmax15"):
        self.td = td_np
        self.mask = mask_np
        self.teacher = teacher_logits_np
        self.topk = topk
        self.prob_fn = prob_fn

    def evaluate(self, code: str) -> float:
        global torch
        global np
        global math
        # prepare environment
        global_env = {
            "__builtins__": __builtins__,
            "np": np,
            "numpy": np,
            "math": math,
            "torch": torch,
        }
        
        local_env = {}   # keep this EMPTY

        # ------------------------
        # 1. Compile code
        # ------------------------
        try:
            exec(code, global_env, local_env)

            # score_fn = local_vars["score"]
            score_fn = local_env.get("score", global_env.get("score"))
        except Exception as e:
            print(123, e)
            return 1e9

        try:
            pred = score_fn(self.td)    # expected [B, N]
        except Exception as e:
            print(456, e)
            return 1e9

        import torch
        teacher_t = torch.tensor(self.teacher)
        pred_t = torch.tensor(pred)
        mask_t = torch.tensor(self.mask)

        topk_acc = masked_topk_accuracy(
            teacher_t, pred_t, mask_t, k=self.topk
        )
        #kl = masked_kl_divergence(
        #    teacher_t, pred_t, mask_t, prob_fn=self.prob_fn
        #)

        # Example objective: KL + (1 - topk_acc)
        obj = 1.0 - topk_acc.item() #kl.item() + (1.0 - topk_acc.item())
        return float(obj)
    
# ============================================================
#  Main Evaluator
# ============================================================
class EOH_Evaluator_debug:
    """
    Full evaluator for EOH (teacher-alignment-only version).

    Features:
    - Static validation (E1)
    - Runtime error capture (E2)
    - Numerical validity checks
    - KL + top-k scoring
    - Unified objective:
          obj = KL + (1 - topk)
      valid → small number
      invalid → 1e9

    This evaluator returns both:
      - score (float)
      - error_report (string, for LLM repair loop)
    """

    def __init__(self, td: Dict[str, Any], teacher_logits: np.ndarray,
                 mask: np.ndarray, topk=3):
        self.td = td
        self.teacher = teacher_logits
        self.mask = mask
        self.topk = topk

        self.N = teacher_logits.shape[1]
        self.error_report = ""

    # ---------------------------------------------------------
    #  E1: Static validation
    # ---------------------------------------------------------
    def static_check(self, code: str):
        if "def score" not in code:
            return False, "No function `score` defined."

        if "import torch" in code or "torch." in code:
            return False, "Torch is forbidden. Only numpy allowed."

        return True, ""

    # ---------------------------------------------------------
    #  Run code and catch errors (E2)
    # ---------------------------------------------------------
    def run_code(self, code: str):
        try:
            local_vars = {}
            exec(code, {}, local_vars)

            if "score" not in local_vars:
                return None, "score(td) not found after exec."

            fn = local_vars["score"]

            pred = fn(self.td)
            return pred, ""

        except Exception:
            return None, traceback.format_exc()

    # ---------------------------------------------------------
    #  Numerical consistency checking
    # ---------------------------------------------------------
    def check_pred(self, pred: Any):
        if not isinstance(pred, np.ndarray):
            return False, "score(td) did not return numpy array."

        if pred.shape != self.teacher.shape:
            return False, f"Wrong shape: expected {self.teacher.shape}, got {pred.shape}"

        if np.isnan(pred).any() or np.isinf(pred).any():
            return False, "NaN or Inf in logits."

        return True, ""

    # ---------------------------------------------------------
    #  Final scoring function (方案 A)
    # ---------------------------------------------------------
    def score(self, code: str):
        """
        Evaluate the heuristic code and return:
            (score: float, error_report: str)
        """

        # ---------- E1: static check ----------
        ok, reason = self.static_check(code)
        if not ok:
            self.error_report = f"[STATIC ERROR] {reason}"
            return 1e9, self.error_report

        # ---------- run code ----------
        pred, err = self.run_code(code)
        if pred is None:
            self.error_report = f"[RUNTIME ERROR]\n{err}"
            return 1e9, self.error_report

        # ---------- numerical check ----------
        ok, reason = self.check_pred(pred)
        if not ok:
            self.error_report = f"[NUMERIC ERROR] {reason}"
            return 1e9, self.error_report

        # ---------- compute metrics ----------
        # Convert numpy arrays to torch tensors for metric functions
        teacher_t = torch.tensor(self.teacher)
        pred_t = torch.tensor(pred)
        mask_t = torch.tensor(self.mask)

        kl = masked_kl_divergence(teacher_t, pred_t, mask_t)
        topk = masked_topk_accuracy(teacher_t, pred_t, mask_t, k=self.topk)

        # Unified objective: KL + (1 - topk)
        obj = kl.item() + (1.0 - topk.item())

        self.error_report = ""
        return float(obj), ""

    # ---------------------------------------------------------
    #  Public interface used by evolutionary loops
    # ---------------------------------------------------------
    def evaluate(self, code: str) -> float:
        """
        Compatibility wrapper so this evaluator can be used
        wherever a `.evaluate(code) -> float` API is expected
        (e.g., `evolve_llm`, `EOH` in eoh_main.py).
        """
        score, _ = self.score(code)
        return score
