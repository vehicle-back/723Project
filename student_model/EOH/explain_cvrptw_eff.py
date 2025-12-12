import os
import torch
import numpy as np
from multiprocessing import Pool
from load_student_model import load_all_from_run_dir
from generate_td_mask_logits import *
from eoh_evaluator import *


# =====================================================
# Helper: run EOH for one student (for parallel use)
# =====================================================
def run_student_eoh(args):
    from eoh_main_eff import EOH
    student_id, student_logits, td_np, mask_np = args

    evaluator = HeuristicEvaluator(
        td_np=td_np,
        mask_np=mask_np,
        teacher_logits_np=student_logits,
        topk=3,
        prob_fn="entmax15"
    )

    student_path = os.path.abspath(f"student_{student_id}_heu_eff")
    student_eoh = EOH(evaluator, pop_size=20, log=True, path=student_path)

    # eoh = EOH(evaluator, pop_size=20, log=True, path=f"student_{student_id}_heu")
    best = student_eoh.run(generations=30)

    return student_id, best


def main():
    # ==============================
    # Load teacher, students, env
    # ==============================
    run_dir = "/home/probing/rl4co/student_model/student_logs_d/2025-12-05_05-04-44"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    teacher, students, gating, env, cfg = load_all_from_run_dir(
        run_dir=run_dir,
        device=device,
        load_gating_model=True,
    )

    # ==============================
    # Build evaluation dataset
    # ==============================
    pairs = build_dataset(
        model=teacher,
        env=env,
        rollout_batch=50,
        num_rollouts=1,
        device=device
    )

    td = pairs["td"]
    td_np, mask_np, logits_np = prepare_eoh_batch(pairs)

    # Fix demand (prepend depot demand 0)
    if "demand" in td_np.keys():
        demand = td_np["demand"]  # [B,100]
        B = demand.shape[0]
        depot_demand = np.zeros((B, 1), dtype=demand.dtype)
        td_np["demand"] = np.concatenate([depot_demand, demand], axis=1)  # [B,101]

    # ==============================
    # Get logits for each student
    # ==============================
    student_logits_list = []
    for student in students:
        logits = get_student_logits(student, td.clone().to(device), batch_size=256)
        student_logits_list.append(logits)

    # ==============================
    # Run teacher EOH (optional)
    # ==============================
    teacher_eval = HeuristicEvaluator(
        td_np=td_np,
        mask_np=mask_np,
        teacher_logits_np=logits_np,
        topk=3,
        prob_fn="entmax15"
    )
    # eoh_teacher = EOH(teacher_eval, pop_size=2, log=True, path="teacher_heu")
    # best_teacher = eoh_teacher.run(generations=2)

    # =====================================================
    # Run student EOH in parallel
    # =====================================================
    args_list = [
        (i, student_logits_list[i], td_np, mask_np)
        for i in range(len(students))
    ]

    print("Starting parallel student EOH search...")

    with Pool(processes=min(len(students), 8)) as pool:  # up to 8 parallel workers
        results = pool.map(run_student_eoh, args_list)

    print("Parallel student EOH finished.")
    print(results)


if __name__ == "__main__":
    main()
