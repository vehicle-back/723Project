# ============================
#      dataloader.py
# ============================

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from tensordict import TensorDict

def extract_step_pairs_tensor(buffer):
    """
    Final version: Extract all alive steps from the teacher interpretation buffer
    and return a TensorDict containing:
        td:     TensorDict[K, ...]     (flattened alive states)
        mask:   Tensor[K, N]           (corresponding masks)
        logits: Tensor[K, N]           (teacher logits)
    """

    def unify_done_shape(td):
        d = td["done"]

        # Case 1: scalar (shape [])
        if d.dim() == 0:
            # Expand to [B]
            B = td.batch_size[0]
            d_new = d.reshape(1).expand(B)
            td["done"] = d_new
            return td

        # Case 2: [B]
        if d.dim() == 1:
            td["done"] = d
            return td

        # Case 3: [B,1]
        if d.dim() == 2 and d.shape[1] == 1:
            td["done"] = d.squeeze(-1)
            return td

        # Case 4: unexpected
        raise RuntimeError(f"Unexpected done shape: {d.shape}")

    # ============
    # 1. Pre-processing: remove action/reward fields and normalize the shape of `done`
    # ============
    def clean_td(td):
        td = td.clone()

        # Remove unnecessary keys
        for k in ["action", "reward"]:
            if k in td.keys():
                td.pop(k)

        # unify done
        td = unify_done_shape(td)

        return td

    td_list = [clean_td(b["td"]) for b in buffer]
    mask_list = [b["mask"] for b in buffer]
    logits_list = [b["logits"] for b in buffer]

    # ============
    # 2. Stack mask/logits/done across all steps
    # ============
    mask_all = torch.stack(mask_list, dim=0)      # [T, B, N]
    logits_all = torch.stack(logits_list, dim=0)  # [T, B, N]

    done_all = torch.stack([td["done"] for td in td_list], dim=0)  # [T, B]
    alive_all = ~done_all                                           # [T, B]

    # Flatten alive mask from [T,B] to [T*B]
    alive_flat = alive_all.flatten()
    if alive_flat.sum() == 0:
        return TensorDict(
            {
                "td": TensorDict({}, batch_size=[0]),
                "mask": torch.zeros((0,)),
                "logits": torch.zeros((0,))
            },
            batch_size=[0]
        )

    # ============
    # 3. Stack TensorDicts, flatten time dimension, then filter alive samples
    # ============
    td_all = torch.stack(td_list, dim=0).flatten(0, 1)   # TensorDict [T*B, ...]
    mask_flat = mask_all.flatten(0, 1)                   # [T*B, N]
    logits_flat = logits_all.flatten(0, 1)               # [T*B, N]

    td_alive = td_all[alive_flat]                        # TensorDict[K, ...]
    mask_alive = mask_flat[alive_flat]                   # [K, N]
    logits_alive = logits_flat[alive_flat]               # [K, N]

    # ============
    # 4. Move to CPU and wrap into a single TensorDict (optimal dataset format)
    # ============
    td_alive = td_alive.cpu()
    mask_alive = mask_alive.cpu()
    logits_alive = logits_alive.cpu()

    out = TensorDict(
        {
            "td": td_alive,         # TensorDict of alive states
            "mask": mask_alive,     # [K, N]
            "logits": logits_alive  # [K, N]
        },
        batch_size=[td_alive.batch_size[0]]
    )

    return out

@torch.no_grad()
def generate_teacher_step_pairs(
    teacher,
    env,
    rollout_batch,
    num_rollouts,
    device="cuda",
    decode_type="greedy",
):  
    
    buffer_list = []
    for r in range(num_rollouts):
        env.set_seed(torch.randint(0, 10**9, (1,)).item())
        td_init = env.generator(batch_size=rollout_batch).to(device)
        td_state = env.reset(td_init)

        # Run model on this mini-batch
        with torch.no_grad():
            # Replace this with your actual model call, e.g.:
            # out = model(td_batch, env=env)
            _ = teacher(td_state.clone(), phase="test", decode_type=decode_type, return_actions=True)
            buffer = teacher.policy.decoder.interpretation_buffer
        buffer_list.extend(buffer)
    pair = extract_step_pairs_tensor(buffer_list)
    return pair
