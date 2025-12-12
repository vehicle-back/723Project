import torch
import os
import torch.nn.functional as F
import json
import argparse

from datetime import datetime
from dataloader import generate_teacher_step_pairs
from rl4co.envs import get_env
from rl4co.models.zoo.aminterpret import AttentionModelInterpret
from rl4co.models.zoo.aminterpret.decoder import AttentionModelDecoderInterpret
from student_model import StudentModel
from entmax import entmax15, sparsemax

from gating_net import GatingNet   

def ensemble_loss(
    student_logits_list,
    teacher_logits,
    action_mask,
    weights=None,
    temperature: float = 1.0,
    lambda_kd: float = 1.0,
    lambda_div: float = 1.0,
):
    """
    Two-term loss for an ensemble of students:
      1) KL between teacher distribution and ensemble-average student distribution.
      2) Diversity term: Frobenius norm of cross-covariance between pairwise student logits.
    """
    num_students = len(student_logits_list)
    assert num_students >= 1, "Need at least one student for ensemble_loss"

    # 1) Knowledge distillation: teacher distribution vs ensemble distribution
    LARGE_NEG = -1e9
    t = temperature

    teacher_logits_masked = teacher_logits.masked_fill(action_mask, LARGE_NEG)
    teacher_log_p = F.log_softmax(teacher_logits_masked / t, dim=-1)
    teacher_p = teacher_log_p.exp().detach()
    
    student_probs = []
    for s_logits in student_logits_list:
        s_logits_masked = s_logits.masked_fill(action_mask, LARGE_NEG)
        log_p_s = entmax15(s_logits_masked / t, dim=-1)
        student_probs.append(log_p_s)

    student_probs = torch.stack(student_probs, dim=0)  # [S, B, N]

    if weights is None:
        ensemble_p = student_probs.mean(0)

    else:
        # dynamic gating: weights = [B, S]
        if weights.dim() == 2:
            # make shape [S, B, 1]
            w = weights.transpose(0, 1).unsqueeze(-1)
        else:
            # static weights: [S]
            w = weights.view(-1, 1, 1)

        ensemble_p = (w * student_probs).sum(0)
    ensemble_log_p = torch.log(ensemble_p + 1e-9)

    loss_kd = (teacher_p * (teacher_log_p - ensemble_log_p)).sum(dim=-1).mean() * (t ** 2)
    '''
    #    2) Diversity: penalize Frobenius norm of cross-covariance between
    #    student logits of different students.
    # We mask invalid actions, flatten logits to [B, D], then compute cross-covariance.
    emb_flat = []
    for s_logits in student_logits_list:
        logits_valid = s_logits.masked_fill(action_mask, 0.0)
        emb_flat.append(logits_valid.reshape(logits_valid.size(0), -1))  # [B, D']

    div_acc = teacher_logits.new_tensor(0.0)
    pair_count = 0
    for i in range(num_students):
        for j in range(i + 1, num_students):
            Ei = emb_flat[i]  # [B, D']
            Ej = emb_flat[j]  # [B, D']
            # Cross-covariance / overlap matrix
            G = (Ei.T @ Ej) / max(Ei.size(0), 1)  # [D', D']
            div_acc = div_acc + (G ** 2).sum()   # ||G||_F^2
            pair_count += 1

    loss_div = div_acc / max(pair_count, 1)
    '''
    #Cosine similarity might be a better diversity metric
    # 2) Diversity loss: cosine similarity
    # ------------------------------------------
    emb_flat = []
    for s_logits in student_logits_list:
        # mask invalid actions → 0 logits there
        logits_valid = s_logits.masked_fill(action_mask, 0.0)
        emb_flat.append(logits_valid.reshape(logits_valid.size(0), -1))  # [B, D]

    div_acc = teacher_logits.new_tensor(0.0)
    pair_count = 0

    for i in range(num_students):
        for j in range(i + 1, num_students):

            Ei = emb_flat[i]     # [B, D]
            Ej = emb_flat[j]     # [B, D]

            # ---- Center along batch ----
            Ei_centered = Ei - Ei.mean(dim=0, keepdim=True)
            Ej_centered = Ej - Ej.mean(dim=0, keepdim=True)

            # ---- Normalize (for cosine similarity) ----
            Ei_norm = Ei_centered / (Ei_centered.norm(dim=1, keepdim=True) + 1e-9)
            Ej_norm = Ej_centered / (Ej_centered.norm(dim=1, keepdim=True) + 1e-9)

            # ---- Cosine similarity per sample ----
            cos_sim = (Ei_norm * Ej_norm).sum(dim=1).mean()  # scalar

            # cosine similarity minimized when 2 vecs are orthogonal (0)
            div_acc += cos_sim.pow(2)   

            pair_count += 1

    loss_div = div_acc / max(pair_count, 1)


    total_loss = lambda_kd * loss_kd + lambda_div * loss_div

    # Vector summaries of the distributions (mean over batch dimension)
    teacher_p_vec = teacher_p.mean(dim=0)              # [N]
    ensemble_p_vec = ensemble_p.mean(dim=0)            # [N]
    student_p_vec = student_probs.mean(dim=1)  # [N]

    return total_loss, loss_kd, loss_div, teacher_p_vec, ensemble_p_vec, student_p_vec

def load_config(config_path: str) -> dict:
    ext = os.path.splitext(config_path)[1].lower()
    with open(config_path, "r") as f:
        if ext in [".yml", ".yaml"]:
            try:
                import yaml
            except ImportError as e:
                raise ImportError(
                    "YAML config provided but PyYAML is not installed. "
                    "Install it with `pip install pyyaml` or use JSON instead."
                ) from e
            return yaml.safe_load(f)
        else:
            return json.load(f)


@torch.no_grad()
def evaluate_ensemble(
    students,
    buffer,
    gating,                 # ★ NEW
    batch_size,
    device,
    temperature=1.0,
    lambda_kd=1.0,
    lambda_div=1.0,
):
    K = buffer.batch_size[0]
    indices = torch.arange(K)

    total_loss = 0.0
    total_kd = 0.0
    total_div = 0.0
    num_batches = 0

    sum_teacher_vec = None
    sum_ensemble_vec = None
    sum_student_vec = None

    sum_gating_weights = None


    for start in range(0, K, batch_size):
        idx = indices[start:start+batch_size]

        td_batch = buffer["td"][idx].to(device)
        mask_batch = buffer["mask"][idx].to(device)
        teacher_logits = buffer["logits"][idx].to(device)

        # ---- dynamic gating ----
        gating_weights = gating(td_batch.clone())              # [B,S]

        gw_cpu = gating_weights.detach().cpu()

        if sum_gating_weights is None:
            sum_gating_weights = gw_cpu.sum(dim=0)     # [S]
        else:
            sum_gating_weights += gw_cpu.sum(dim=0)

        student_logits_list = []
        for s in students:
            logits, _, _ = s(td_batch.clone())
            student_logits_list.append(logits)

        loss, l_kd, l_div, t_vec, e_vec, s_vec = ensemble_loss(
            student_logits_list,
            teacher_logits,
            mask_batch,
            weights=gating_weights,                     # ★ NEW
            temperature=temperature,
            lambda_kd=lambda_kd,
            lambda_div=lambda_div,
        )

        total_loss += loss.item()
        total_kd += l_kd.item()
        total_div += l_div.item()

        # accumulate summary vectors
        t_vec_cpu = t_vec.cpu()
        e_vec_cpu = e_vec.cpu()
        s_vec_cpu = s_vec.cpu()

        if sum_teacher_vec is None:
            sum_teacher_vec = t_vec_cpu.clone()
            sum_ensemble_vec = e_vec_cpu.clone()
            sum_student_vec = s_vec_cpu.clone()
        else:
            sum_teacher_vec += t_vec_cpu
            sum_ensemble_vec += e_vec_cpu
            sum_student_vec += s_vec_cpu

        num_batches += 1

    denom = max(1, num_batches)
    avg_gating_weights = (sum_gating_weights / num_batches).tolist()

    return (
        total_loss/denom,
        total_kd/denom,
        total_div/denom,
        (sum_teacher_vec/denom).tolist(),
        (sum_ensemble_vec/denom).tolist(),
        (sum_student_vec/denom).tolist(),
        avg_gating_weights
    )


def train_student(
    teacher,
    students,
    env,
    gating,                        # ★ NEW: gating network
    total_iters=3,
    rollout_batch=256,
    num_rollouts=1,
    train_batch=128,
    lr=1e-4,
    decode_type="greedy",
    device="cuda",
    val_num_rollouts=1,
    val_batch=128,
    temperature=1.0,
    save_root="./student_logs_d",
    save_interval=1,
    lambda_kd: float = 1.0,
    lambda_div: float = 1.0,
    cfg=None,
):
    # ------------------------------------------------------------------
    # Create run directory (before any use of run_dir)
    # ------------------------------------------------------------------
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(save_root, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Save training config used for this run
    # ------------------------------------------------------------------
    if cfg is not None:
        config_path = os.path.join(run_dir, "config_used.json")

        to_save = dict(cfg)
        to_save.update(
            dict(
                device=str(device),
                total_iters=total_iters,
                rollout_batch=rollout_batch,
                num_rollouts=num_rollouts,
                train_batch=train_batch,
                val_num_rollouts=val_num_rollouts,
                val_batch=val_batch,
                lr=lr,
                temperature=temperature,
                lambda_kd=lambda_kd,
                lambda_div=lambda_div,
                save_root=save_root,
                save_interval=save_interval,
            )
        )

        with open(config_path, "w") as f:
            json.dump(to_save, f, indent=2)

        print(f"[Init] Saved training config to: {config_path}")

    teacher.to(device)
    teacher.eval()
    for s in students:
        s.to(device)
        s.train()

    gating.to(device)    # ★ NEW
    gating.train()

    if val_batch is None:
        val_batch = train_batch

    # ------------------------------------------------------------------
    # Replace ensemble_logits with gating parameters
    # ------------------------------------------------------------------
    all_params = [p for s in students for p in s.parameters()]
    all_params += list(gating.parameters())   # ★ NE

    optimizer = torch.optim.Adam(all_params, lr=lr)

    # ------------------------------------------------------------------
    # Create run directory
    # ------------------------------------------------------------------
    log_path = os.path.join(run_dir, "train_log.csv")

    with open(log_path, "w") as f:
        f.write(
            "iter,train_loss,val_loss,"
            "train_kd,train_div,val_kd,val_div,"
            "train_teacher_p_vec,train_ensemble_p_vec,train_student_p_vec,"
            "val_teacher_p_vec,val_ensemble_p_vec,val_student_p_vec,"
            "ensemble_weights,"
            "lambda_kd,lambda_div\n"
        )

    print(f"[Init] Logs and checkpoints will be saved to: {run_dir}")

    # ------------------------------------------------------------------
    # Build validation buffer
    # ------------------------------------------------------------------
    print("[Init] Building validation buffer...")
    with torch.no_grad():
        val_buffer = generate_teacher_step_pairs(
            teacher=teacher,
            env=env,
            rollout_batch=rollout_batch,
            num_rollouts=val_num_rollouts,
            decode_type=decode_type,
            device=device,
        )
    # val_buffer = val_buffer.to("cpu")
    K_val = val_buffer.batch_size[0]
    print(f"[Init] Validation buffer size: {K_val} samples")

    best_val = float("inf")

    # ================================================================
    # Training iterations
    # ================================================================
    for it in range(1, total_iters + 1):

        buffer = generate_teacher_step_pairs(
            teacher=teacher,
            env=env,
            rollout_batch=rollout_batch,
            num_rollouts=num_rollouts,
            decode_type=decode_type,
            device=device,
        )

        # buffer = buffer.to("cpu")

        K = buffer.batch_size[0]
        print(f"[Iter {it}] Collected {K} samples from teacher.")
        perm = torch.randperm(K)

        total_train_total = total_train_kd = total_train_div = 0.0
        first_train_teacher_vec = None
        first_train_ensemble_vec = None
        first_train_student_vec = None
        num_batches = 0

        # ================================================================
        # Step 3: Mini-batch gradient update (TRAINING)
        # ================================================================
        for start in range(0, K, train_batch):
            idx = perm[start:start + train_batch]

            td_batch = buffer["td"][idx].to(device)
            mask_batch = buffer["mask"][idx].to(device)
            teacher_logits = buffer["logits"][idx].to(device)

            # -------- Students Forward --------
            student_logits_list = []
            for s in students:
                logits, _, _ = s(td_batch.clone())
                student_logits_list.append(logits)

            # -------- Gating Forward (Dynamic ensemble) --------
            gating_weights = gating(td_batch.clone())        # ★ NEW: shape [B, S]

            loss, l_kd, l_div, t_vec, e_vec, s_vec = ensemble_loss(
                student_logits_list,
                teacher_logits,
                mask_batch,
                weights=gating_weights,              # ★ NEW
                temperature=temperature,
                lambda_kd=lambda_kd,
                lambda_div=lambda_div,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if num_batches == 0:
                first_train_teacher_vec = t_vec.cpu().tolist()
                first_train_ensemble_vec = e_vec.cpu().tolist()
                first_train_student_vec = s_vec.cpu().tolist()

            total_train_total += loss.item()
            total_train_kd += l_kd.item()
            total_train_div += l_div.item()
            num_batches += 1

        avg_train_loss = total_train_total / num_batches
        avg_train_kd = total_train_kd / num_batches
        avg_train_div = total_train_div / num_batches

        # ================================================================
        # Step 4: Validation
        # ================================================================
        # with torch.no_grad():
        #    val_gating_weights = gating(val_buffer["td"].to(device))   # ★ NEW

        (
            val_loss,
            val_kd,
            val_div,
            val_teacher_vec,
            val_ensemble_vec,
            val_student_vec,
            ensemble_weights_list
        ) = evaluate_ensemble(
            students=students,
            buffer=val_buffer,
            gating = gating,
            batch_size=val_batch,
            device=device,
            temperature=temperature,
            lambda_kd=lambda_kd,
            lambda_div=lambda_div,
            # weights=val_gating_weights,              # ★ NEW
        )

        # For logging: average gating weights per student
        # ensemble_weights_list = val_gating_weights.mean(0).cpu().tolist()   # ★ NEW

        print(
            f"[Iter {it}] train_loss={avg_train_loss:.4f} "
            f"(kd={avg_train_kd:.4f}, div={avg_train_div:.4f}) | "
            f"val_loss={val_loss:.4f} "
            f"(kd={val_kd:.4f}, div={val_div:.4f})"
        )

        # ================================================================
        # Step 5: Logging
        # ================================================================
        with open(log_path, "a") as f:
            f.write(
                f"{it},"
                f"{avg_train_loss:.6f},{val_loss:.6f},"
                f"{avg_train_kd:.6f},{avg_train_div:.6f},"
                f"{val_kd:.6f},{val_div:.6f},"
                f"\"{json.dumps(first_train_teacher_vec)}\","
                f"\"{json.dumps(first_train_ensemble_vec)}\","
                f"\"{json.dumps(first_train_student_vec)}\","
                f"\"{json.dumps(val_teacher_vec)}\","
                f"\"{json.dumps(val_ensemble_vec)}\","
                f"\"{json.dumps(val_student_vec)}\","
                f"\"{json.dumps(ensemble_weights_list)}\","
                f"\"{lambda_kd}\",\"{lambda_div}\"\n"
            )

        # ================================================================
        # Step 6: Checkpoint saving
        # ================================================================
        ckpt = {
            "iter": it,
            "student_state_dict": [s.state_dict() for s in students],
            "gating_state_dict": gating.state_dict(),    # ★ NEW
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
        }

        ckpt_path = os.path.join(run_dir, f"checkpoint_iter_{it}.pt")
        torch.save(ckpt, ckpt_path)
        print(f"[Iter {it}] Saved checkpoint to {ckpt_path}")


        if it % save_interval == 0:
            last_path = os.path.join(run_dir, "checkpoint_last.pt")
            torch.save(ckpt, last_path)
            print(f"[Iter {it}] Saved last checkpoint to {last_path}")

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(run_dir, "checkpoint_best.pt")
            torch.save(ckpt, best_path)
            print(f"[Iter {it}] New best val loss={best_val:.4f}, saved {best_path}")

def parse_args():
    parser = argparse.ArgumentParser(description="Train student model by distillation")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        default="cvrptw.yaml",
        help="Path to config file (JSON or YAML)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device in config (e.g., cuda or cpu); if None, use config/device",
    )

    return parser.parse_args()

if __name__ == "__main__":

    # ---- Load teacher checkpoint ----
    # checkpoint_path = "/home/probing/rl4co/logs/train/runs/cvrptw100/am-cvrptw100/2025-11-20_01-57-37/checkpoints/epoch_188.ckpt"

    args = parse_args()
    cfg = load_config(args.config)
    # basic config
    checkpoint_path = cfg["checkpoint_path"]
    env_name = cfg.get("env_name", "cvrptw")
    num_loc = cfg.get("num_loc", 100)
    seed = cfg.get("seed", 4321)

    # student & training hyperparameters
    student_embed_dim = cfg.get("student_embed_dim", 128)
    sparse_attention = cfg.get("student_sparse_attention", True)
    num_students = cfg.get("num_students", 3)
    student_head = cfg.get("student_head", 2)

    # Gated Model
    gated_embed_dim = cfg.get("gated_embed_dim", 32)
    gated_head = cfg.get("gated_head", 2)

    student_encoding_layers =  cfg.get("student_encoding_layers", 2)
    total_iters = cfg.get("total_iters", 3)
    rollout_batch = cfg.get("rollout_batch", 256)
    num_rollouts = cfg.get("num_rollouts", 10)
    train_batch = cfg.get("train_batch", 128)
    lr = cfg.get("lr", 1e-4)
    decode_type = cfg.get("decode_type", "greedy")

    # validation / logging
    val_num_rollouts = cfg.get("val_num_rollouts", 5)
    val_batch = cfg.get("val_batch", train_batch)
    temperature = cfg.get("temperature", 1.0)
    lambda_kd = cfg.get("lambda_kd", 1.0)
    lambda_div = cfg.get("lambda_div", 1.0)
    save_root = cfg.get("save_root", "./student_logs")
    save_interval = cfg.get("save_interval", 1)

    # device: CLI > config > default cuda
    device_str = args.device or cfg.get("device", "cuda")
    if device_str == "cuda" and not torch.cuda.is_available():
        print("[Warning] CUDA not available, fallback to CPU")
        device_str = "cpu"
    device = torch.device(device_str)

    # load checkpoint
    # checkpoint = torch.load(checkpoint_path)

    teacher_model = AttentionModelInterpret.load_from_checkpoint(checkpoint_path, load_baseline=False)
    policy, env = teacher_model.policy, teacher_model.env
    policy = policy.to(device)
    teacher_model = teacher_model.to(device)

    old_dec = teacher_model.policy.decoder  #

    # print(type(old_dec))
    # print(old_dec)


    new_dec = AttentionModelDecoderInterpret(
        embed_dim=old_dec.embed_dim,
        num_heads=old_dec.num_heads,
        env_name=teacher_model.env,  
    )

    # Intitialize the new decoder with the weight in the original decoder
    new_dec.load_state_dict(old_dec.state_dict())

    # replace the decoder
    teacher_model.policy.decoder = new_dec.to(device)

    # Build env/generator with the same parameters as training
    env = get_env(env_name, generator_params={"num_loc": num_loc})
    env.set_seed(seed)
    torch.manual_seed(seed)

    # build ensemble of student models
    students = [
        StudentModel(env_name=env_name, 
                     num_heads = student_head, 
                     embed_dim=student_embed_dim, 
                     num_encoder_layers = student_encoding_layers,
                     sparse_attention=sparse_attention)
        for _ in range(num_students)
    ]

    gating = GatingNet(
        env_name=env_name,
        embed_dim=gated_embed_dim,
        num_students=num_students,
        num_heads=gated_head,
    ).to(device)

    # start training
    train_student(
        teacher=teacher_model,
        students=students,
        env=env,
        gating=gating,
        total_iters=total_iters,
        rollout_batch=rollout_batch,
        num_rollouts=num_rollouts,
        train_batch=train_batch,
        lr=lr,
        decode_type=decode_type,
        device=device,
        val_num_rollouts=val_num_rollouts,
        val_batch=val_batch,
        temperature=temperature,
        save_root=save_root,
        save_interval=save_interval,
        lambda_kd=lambda_kd,
        lambda_div=lambda_div,
        cfg = cfg
    )
