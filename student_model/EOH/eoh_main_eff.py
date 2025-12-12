###############################################################
#  EOH_main.py — Full Evolutionary Loop for EoH
#
#  Works with:
#      - eoh_operator.py    (E1/E2/M1/M2/M3)
#      - eoh_codegen.py     (thought_to_code_llm)
#      - eoh_evaluator.py   (Evaluator abstraction)
#
#  This file handles:
#      1. Population initialization
#      2. Evolution cycles
#      3. Fitness evaluation
#      4. Selection
#      5. Logging & final best output
###############################################################

from __future__ import annotations

import random
import numpy as np
import os
import json
from typing import List, Dict, Any
from eoh_codegen import thought_to_code_llm
from cvrptw_prompts_init import SIMPLE_INIT_THOUGHTS
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from eoh_operator import (
    E1_new,
    E2_backbone,
    M1_structural,
    M2_param,
    M3_micro,
)
from eoh_evaluator import HeuristicEvaluator


###############################################################
# Utility: Operator dictionary
###############################################################
OPERATOR_SET = {
    "E1": E1_new,
    "E2": E2_backbone,
    "M1": M1_structural,
    "M2": M2_param,
    "M3": M3_micro,
}

def simple_init_heuristic(td, idx, model="gpt-4.1-mini"):
    thought = SIMPLE_INIT_THOUGHTS[idx % len(SIMPLE_INIT_THOUGHTS)]
    code = thought_to_code_llm(thought, td, model=model)

    return {
        "algorithm": thought,
        "code": code,
        "score": None,   # evaluator will fill it
    }

###############################################################
#   EOH — Main Evolution Manager
###############################################################
class EOH:
    def __init__(
        self,
        evaluator: HeuristicEvaluator,
        pop_size: int = 6,
        operators: List[str] = None,
        model: str = "gpt-4.1-mini",
        log: bool = True,
        path: str = None
    ):
        """
        evaluator: Evaluator(td, teacher_logits) with .evaluate(code)
        pop_size: number of individuals in the population
        operators: which E/M ops are allowed
        model: LLM model name
        log: control stdout logging
        """
        self.evaluator = evaluator
        self.pop_size = pop_size
        self.model = model
        self.log = log
        self.path = path

        if operators is None:
            operators = ["E1", "E2", "M1", "M2", "M3"]

        self.operators = operators
        self.population: List[Dict[str, Any]] = []  # list of dicts

    

    ############################################################
    # Generation 0 — initialize via E1
    ############################################################
    def initialize_population(self):
        if self.log:
            print("\n=== Initializing Population (E1) ===")

        td_ex = self.evaluator.td

        for _ in range(self.pop_size):
            indiv = E1_new(td_ex, model=self.model)
            indiv["score"] = self.evaluator.evaluate(indiv["code"])
            self.population.append(indiv)

        self.population.sort(key=lambda x: x["score"])

        if self.log:
            best = self.population[0]
            print("Generation 0 best:", best["score"])
            print("Heuristic:", best["algorithm"])

    def initialize_population_(self):
        if self.log:
            print("\n=== Initializing Population (Init Simple Heuristics) ===")

        td_ex = self.evaluator.td

        for i in range(self.pop_size):
            indiv = simple_init_heuristic(td_ex, idx=i, model=self.model)

            indiv["score"] = self.evaluator.evaluate(indiv["code"])
            self.population.append(indiv)

        self.population.sort(key=lambda x: x["score"])

        if self.log:
            best = self.population[0]
            print("Generation 0 best:", best["score"])
            print("Heuristic:", best["algorithm"])


    ############################################################
    # One evolution cycle
    ############################################################


    def evolve_one_generation(self, gen_id: int, max_workers=16):
        if self.log:
            print(f"\n=== Generation {gen_id} ===")

        td_ex = self.evaluator.td

        # -----------------------------
        # Helper: run one operator call
        # -----------------------------
        def run_one_op(_):
            op_name = random.choice(self.operators)
            op_fn = OPERATOR_SET[op_name]

            if self.log:
                print(" - Using operator:", op_name)

            # Call operator → this calls ChatGPT
            if op_name == "E1":
                ind = op_fn(td_ex, model=self.model)
            elif op_name == "E2":
                parents = random.sample(self.population, k=min(3, len(self.population)))
                ind = op_fn(parents, td_ex, model=self.model)
            elif op_name.startswith("M"):
                parent = random.choice(self.population)
                ind = op_fn(parent, td_ex, model=self.model)
            else:
                raise ValueError(f"Unknown operator {op_name}")

            # Print heuristic text
            print(ind["algorithm"])

            # Evaluate fitness (local, fast)
            ind["score"] = self.evaluator.evaluate(ind["code"])
            print(ind["score"])

            return ind

        # ------------------------------------------------------
        # Run pop_size operators in parallel using thread pool
        # ------------------------------------------------------
        new_inds = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(run_one_op, _) for _ in range(self.pop_size)]

            for f in as_completed(futures):
                new_inds.append(f.result())

        # ------------------------------------------------------
        # Selection: keep best pop_size
        # ------------------------------------------------------
        combined = self.population + new_inds
        combined.sort(key=lambda x: x["score"])
        self.population = combined[: self.pop_size]

        best = self.population[0]
        if self.log:
            print("\nBest so far:")
            print("  Score:", best["score"])
            print("  Heuristic:", best["algorithm"])

        return best

    ############################################################
    # Run full evolution
    ############################################################
    def run(self, generations: int = 10):
        self.initialize_population()

        best = None
        for g in range(1, generations + 1):
            gen_best = self.evolve_one_generation(g)

            # Update the global best and save it if there is an improvement
            if (best is None) or (gen_best["score"] < best["score"]):
                best = gen_best
                # Persist the current best individual (e.g., as JSON / pickle / txt)
                # Implement _save_best(self, best_individual, generation) elsewhere.
                self._save_best(best, g)

        if self.log:
            print("\n===================================")
            print("        FINAL BEST INDIVIDUAL")
            print("===================================\n")
            print("Score:", best["score"])
            print("Heuristic:", best["algorithm"])
            print("\nFinal generated code:\n", best["code"])

        return best
    

    def _save_best(self, best: dict, generation: int) -> None:
        """
        Save the current best individual to disk.

        This function will:
        1) Create a directory for logging if it does not exist.
        2) Save a JSON file with metadata (score, generation, algorithm).
        3) Save the generated Python code into a separate .py file.

        Args:
            best: A dictionary representing the best individual so far.
                Expected keys: "score", "algorithm", "code".
            generation: The generation index when this best individual is found.
        """
        # ------------------------------------------------------------
        # Decide where to save:
        #   - If the class defines self.save_dir, use that.
        #   - Otherwise, default to "./eoh_logs".
        # ------------------------------------------------------------
        # If no custom path was provided, fall back to a default folder
        # in the current working directory.
        save_dir = self.path if self.path is not None else "./eoh_logs"
        os.makedirs(save_dir, exist_ok=True)

        # ------------------------------------------------------------
        # 1) Save meta information as JSON
        # ------------------------------------------------------------
        meta = {
            "generation": generation,
            "score": best.get("score", None),
            "algorithm": best.get("algorithm", ""),
        }

        meta_path = os.path.join(save_dir, "best_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        # ------------------------------------------------------------
        # 2) Save the generated Python code for the heuristic
        # ------------------------------------------------------------
        code_str = best.get("code", "")
        code_path = os.path.join(save_dir, "best_heuristic.py")
        with open(code_path, "w", encoding="utf-8") as f:
            f.write(code_str)

        # (Optional) simple log message
        if getattr(self, "log", False):
            print(f"[INFO] Saved best individual at generation {generation} to '{save_dir}'.")
