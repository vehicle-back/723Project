import os
import sys
import json
from typing import List

import torch

# ============================================================
# 1. Add project_root (parent directory) to sys.path
# ============================================================
# current_dir  = .../rl4co/EOH
# project_root = .../rl4co
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root not in sys.path:
    sys.path.append(project_root)

# Now we can import modules that live in project_root
from student_model import StudentModel
from gating_net import GatingNet

# RL4CO imports
from rl4co.envs import get_env
from rl4co.models.zoo.aminterpret import AttentionModelInterpret
from rl4co.models.zoo.aminterpret.decoder import AttentionModelDecoderInterpret


# ============================================================
# 2. Config loader: read config_used.json from a given run_dir
# ============================================================
def load_config_from_run_dir(run_dir: str):
    """
    Load config_used.json from a student distillation run directory, e.g.:

        run_dir = "/home/probing/rl4co/student_model/student_logs_d/2025-12-05_05-04-44"

    This directory must contain:
        - config_used.json
        - checkpoint_best.pt / checkpoint_last.pt
    """
    config_path = os.path.join(run_dir, "config_used.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"config_used.json not found in {run_dir}")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    return cfg


# ============================================================
# 3. Teacher loader
# ============================================================
def load_teacher(ckpt_path: str, device: str = "cuda"):
    """
    Load the teacher (AttentionModelInterpret) model from a checkpoint,
    and replace the decoder with AttentionModelDecoderInterpret, following
    the same logic as in train_d.py.
    """
    teacher = AttentionModelInterpret.load_from_checkpoint(
        ckpt_path,
        load_baseline=False,
    ).to(device)

    old_dec = teacher.policy.decoder
    new_dec = AttentionModelDecoderInterpret(
        embed_dim=old_dec.embed_dim,
        num_heads=old_dec.num_heads,
        env_name=teacher.env,
    )
    new_dec.load_state_dict(old_dec.state_dict())
    teacher.policy.decoder = new_dec.to(device)

    teacher.eval()
    return teacher


# ============================================================
# 4. Environment builder
# ============================================================
def load_env(env_name: str, num_loc: int, seed: int = 4321):
    """
    Build RL4CO environment with the same generator params as in training.
    """
    env = get_env(env_name, generator_params={"num_loc": num_loc})
    env.set_seed(seed)
    torch.manual_seed(seed)
    return env


# ============================================================
# 5. Student models builder
# ============================================================
def load_students(
    env_name: str,
    num_students: int,
    embed_dim: int,
    num_heads: int,
    num_encoder_layers: int = 2,
    sparse_attention: bool = True,
    device: str = "cuda",
) -> List[StudentModel]:
    """
    Create a list of StudentModel instances with the given hyperparameters.
    """
    students = []
    for _ in range(num_students):
        s = StudentModel(
            env_name=env_name,
            num_heads=num_heads,
            embed_dim=embed_dim,
            num_encoder_layers=num_encoder_layers,
            sparse_attention=sparse_attention,
        ).to(device)
        students.append(s)
    return students


# ============================================================
# 6. Gating model builder
# ============================================================
def load_gating(
    env_name: str,
    num_students: int,
    embed_dim: int = 32,
    num_heads: int = 2,
    device: str = "cuda",
):
    """
    Create the gating network corresponding to the student ensemble.
    """
    gating = GatingNet(
        env_name=env_name,
        embed_dim=embed_dim,
        num_students=num_students,
        num_heads=num_heads,
    ).to(device)
    return gating


# ============================================================
# 7. Load student & gating weights from a given checkpoint
# ============================================================
def load_students_from_ckpt(
    ckpt_path: str,
    students: List[StudentModel],
    gating=None,
    device: str = "cuda",
):
    """
    Restore student and gating parameters from an explicit checkpoint path.

    Args:
        ckpt_path: Full path to the distillation checkpoint
                   (e.g. .../student_logs_d/2025-12-05_05-04-44/checkpoint_best.pt)
        students:  List of StudentModel instances already created
        gating:    GatingNet instance (or None)
        device:    "cuda" or "cpu"

    Returns:
        (students, gating) with loaded weights
    """
    if ckpt_path is None:
        raise ValueError("[load_students_from_ckpt] ckpt_path is None, but it is required.")

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"[load_students_from_ckpt] Checkpoint not found: {ckpt_path}")

    print(f"[load_students_from_ckpt] Loading student checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    sd_list = ckpt.get("student_state_dict", None)
    if sd_list is None:
        raise KeyError("[load_students_from_ckpt] 'student_state_dict' not found in checkpoint.")

    if len(sd_list) != len(students):
        raise ValueError(
            f"Checkpoint has {len(sd_list)} students, "
            f"but you instantiated {len(students)}."
        )

    # Load student weights
    for s, sd in zip(students, sd_list):
        s.load_state_dict(sd)
    print("[load_students_from_ckpt] Loaded student weights.")

    # Load gating weights if available
    if gating is not None:
        g_sd = ckpt.get("gating_state_dict", None)
        if g_sd is not None:
            gating.load_state_dict(g_sd)
            print("[load_students_from_ckpt] Loaded gating weights.")

    return students, gating


# ============================================================
# 8. High-level loader: teacher + students + gating + env
#    using ONLY run_dir/config_used.json
# ============================================================
def load_all_from_run_dir(
    run_dir: str,
    device: str = "cuda",
    load_gating_model: bool = True,
):
    """
    High-level API to load everything from a student distillation run directory.

    The directory must look like:
        run_dir/
          ├── config_used.json
          ├── checkpoint_best.pt (or checkpoint_last.pt)
          └── ...

    config_used.json is exactly the one saved by train_d.py, containing fields like:
        - checkpoint_path        (teacher checkpoint, absolute path)
        - env_name
        - num_loc
        - seed
        - num_students
        - student_embed_dim
        - student_head
        - student_encoding_layers
        - student_sparse_attention
        - gated_embed_dim
        - gated_head
        ...                       :contentReference[oaicite:1]{index=1}

    Args:
        run_dir: Path to the specific student_logs_d run directory.
        device:  "cuda" or "cpu"
        load_gating_model: Whether to build a gating model.

    Returns:
        teacher  : AttentionModelInterpret
        students : list[StudentModel]
        gating   : GatingNet or None
        env      : RL4CO environment
        cfg      : configuration dict loaded from config_used.json
    """
    # 1) Load config_used.json
    cfg = load_config_from_run_dir(run_dir)

    # 2) Teacher ckpt path from config
    teacher_ckpt = cfg["checkpoint_path"]

    env_name = cfg.get("env_name", "cvrptw")
    num_loc = cfg.get("num_loc", 100)
    seed = cfg.get("seed", 4321)

    # 3) Load teacher
    teacher = load_teacher(teacher_ckpt, device=device)

    # 4) Build environment
    env = load_env(env_name, num_loc=num_loc, seed=seed)

    # 5) Build students
    num_students = cfg.get("num_students", 3)
    student_embed_dim = cfg.get("student_embed_dim", 128)
    student_heads = cfg.get("student_head", 2)
    student_layers = cfg.get("student_encoding_layers", 2)
    sparse_att = cfg.get("student_sparse_attention", True)

    students = load_students(
        env_name=env_name,
        num_students=num_students,
        embed_dim=student_embed_dim,
        num_heads=student_heads,
        num_encoder_layers=student_layers,
        sparse_attention=sparse_att,
        device=device,
    )

    # 6) Build gating (optional)
    if load_gating_model:
        gated_embed_dim = cfg.get("gated_embed_dim", 32)
        gated_heads = cfg.get("gated_head", 2)
        gating = load_gating(
            env_name=env_name,
            num_students=num_students,
            embed_dim=gated_embed_dim,
            num_heads=gated_heads,
            device=device,
        )
    else:
        gating = None

    # 7) Student checkpoint: always use checkpoint_best.pt in this run_dir
    student_ckpt_path = os.path.join(run_dir, "checkpoint_best.pt")
    if not os.path.isfile(student_ckpt_path):
        # fallback to checkpoint_last.pt
        fallback = os.path.join(run_dir, "checkpoint_last.pt")
        if os.path.isfile(fallback):
            student_ckpt_path = fallback
        else:
            raise FileNotFoundError(
                f"No checkpoint_best.pt or checkpoint_last.pt found in {run_dir}"
            )

    students, gating = load_students_from_ckpt(
        student_ckpt_path,
        students,
        gating=gating,
        device=device,
    )

    return teacher, students, gating, env, cfg




