import os
import sys
import torch
import json
from dataloader import generate_teacher_step_pairs   # from your dataloader.py
from rl4co.envs import get_env
from rl4co.models.zoo.aminterpret import AttentionModelInterpret
from rl4co.models.zoo.aminterpret.decoder import AttentionModelDecoderInterpret
from tensordict import TensorDict
import numpy as np

"""
This script generates TD–mask–logits dataset from a trained Teacher model.
These pairs will be used by EoH (Evolution of Heuristics) to approximate 
the NCO’s internal decision rules.

It is fully compatible with the structure in train_d.py and dataloader.py.
"""

# =============================================================
# Generate TD–mask–logits dataset
# =============================================================
@torch.no_grad()
def build_dataset(model, env, rollout_batch, num_rollouts, device="cuda"):
    """
    Returns:
        TensorDict with keys:
            "td"     : TensorDict[K, ...]
            "mask"   : Tensor[K, N]
            "logits" : Tensor[K, N]
    """

    print(f"[Info] Generating TD–mask–logits using teacher...")
    pairs = generate_teacher_step_pairs(
        teacher=model,
        env=env,
        rollout_batch=rollout_batch,
        num_rollouts=num_rollouts,
        device=device,
        decode_type="greedy",
    )
    print(f"[Info] Total alive steps collected: {pairs.batch_size[0]}")
    return pairs


@torch.no_grad()
def get_student_logits(
    student,
    td: TensorDict,
    device: str = "cuda",
    batch_size: int | None = None,
):
    """
    Run the student model on a (possibly large) TensorDict and
    return logits and action masks.

    Args:
        student:   Trained StudentModel.
        td:        TensorDict with at least 'action_mask', shape [K, ...].
        device:    Device used to run the model ("cuda" or "cpu").
        batch_size:If None, run in a single forward pass.
                   If int, split td into mini-batches of this size.

    Returns:
        logits:      Tensor[K, N] – per-sample, per-node logits.
        action_mask: Tensor[K, N] – corresponding action mask.
    """
    student = student.to(device).eval()
    K = td.batch_size[0]

    # No batching: single forward pass
    if batch_size is None or batch_size >= K:
        td_device = td.to(device)
        logits, action_mask, _ = student(td_device)
        return logits, action_mask

    # Batched inference
    logits_list = []
    mask_list = []

    for start in range(0, K, batch_size):
        end = min(start + batch_size, K)
        td_batch = td[start:end].to(device)

        batch_logits, action_mask, cache = student(td_batch.clone())
        # Detach and move to CPU to avoid storing everything on GPU
        logits_list.append(batch_logits.detach().cpu())
        # mask_list.append(batch_mask.detach().cpu())

    logits = torch.cat(logits_list, dim=0)
    # action_mask = torch.cat(mask_list, dim=0)

    return logits #, action_mask


# =============================================================
# Save as npz (optional for EoH)
# =============================================================
def save_teacher_dataset_npz(out_path, pairs):
    td = pairs["td"]
    mask = pairs["mask"].numpy()
    logits = pairs["logits"].numpy()

    # Convert TensorDict → python dict → numpy arrays
    td_np = {k: td[k].numpy() for k in td.keys()}

    print(f"[Info] Saving dataset to {out_path}")
    import numpy as np
    np.savez_compressed(out_path, td=td_np, mask=mask, logits=logits)

def save_student_dataset_npz(out_path, pairs, student_logits):
    td = pairs["td"]
    mask = pairs["mask"].numpy()
    logits = student_logits.cpu().numpy()

    # Convert TensorDict → python dict → numpy arrays
    td_np = {k: td[k].numpy() for k in td.keys()}

    print(f"[Info] Saving dataset to {out_path}")
    import numpy as np
    np.savez_compressed(out_path, td=td_np, mask=mask, logits=logits)


def prepare_eoh_batch(pairs: TensorDict):
    """
    Convert the teacher dataset TensorDict into numpy arrays for EoH.

    Args:
        pairs: TensorDict with keys:
            - 'logits': [B, N]
            - 'mask': [B, N]
            - 'td'   : TensorDict with various fields

    Returns:
        td_np: dict of numpy arrays (for LLM / heuristic)
        mask_np: [B, N] boolean numpy array (feasible actions)
        logits_np: [B, N] float numpy array (teacher logits)
    """
    # 1) Teacher logits and mask
    logits = pairs["logits"]          # [B, N]
    mask = pairs["mask"]              # [B, N] bool

    # Ensure everything is on CPU
    if logits.device != torch.device("cpu"):
        logits = logits.cpu()
    if mask.device != torch.device("cpu"):
        mask = mask.cpu()

    logits_np = logits.numpy().astype(np.float32)
    mask_np = mask.numpy().astype(bool)

    # 2) Inner TensorDict (state)
    td = pairs["td"]                  # TensorDict(batch_size = B, ...)

    td_np = {}
    for key in td.keys():
        t = td[key]
        if t.device != torch.device("cpu"):
            t = t.cpu()
        td_np[key] = t.numpy()

    # For consistency, we can also store a canonical action_mask
    # (you already have both 'mask' and td['action_mask'])
    td_np["action_mask"] = mask_np

    return td_np, mask_np, logits_np
