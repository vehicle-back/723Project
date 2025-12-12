# eoh_llm.py
import random
from typing import List
from eoh_codegen import thought_to_code_llm
from llm_client import call_gpt

def mutate_thought(thought: str):
    prompt = f"""
Improve the following routing heuristic:

"{thought}"

Produce a slightly modified heuristic idea. 
Do not output code. Only output the heuristic in natural language.
"""
    return call_gpt(prompt)


def crossover_thought(t1: str, t2: str):
    prompt = f"""
Combine these two heuristic ideas into one:

1. "{t1}"
2. "{t2}"

Output one improved heuristic idea (not code).
"""
    return call_gpt(prompt)


def evolve_llm(
    evaluator,
    initial_thoughts: List[str],
    td,
    generations=10,
    pop_size=6,
    mutation_rate=0.5,
    crossover_rate=0.5,
):

    # initialize population
    population = initial_thoughts[:pop_size]

    history = []

    for gen in range(generations):
        print(f"\n=== Generation {gen} ===")

        scored_population = []

        # ---------------------------------------------------------
        # Evaluate population
        # ---------------------------------------------------------
        for thought in population:
            code = thought_to_code_llm(thought, td)
            score = evaluator.evaluate(code)
            scored_population.append((score, thought, code))
            print(f"{thought} → score = {score}")

        # sort by score (lower = better)
        scored_population.sort(key=lambda x: x[0])
        best_score, best_thought, best_code = scored_population[0]
        history.append((gen, best_score, best_thought))

        print(f"BEST at gen {gen}: score={best_score} | thought={best_thought}")

        # ---------------------------------------------------------
        # Selection for next generation (top-k selection)
        # ---------------------------------------------------------
        parents = [x[1] for x in scored_population[: pop_size // 2]]

        new_population = parents.copy()

        # ---------------------------------------------------------
        # Create children by crossover + mutation
        # ---------------------------------------------------------
        while len(new_population) < pop_size:
            t1, t2 = random.sample(parents, 2)
            child = t1

            # crossover
            if random.random() < crossover_rate:
                child = crossover_thought(t1, t2)

            # mutation
            if random.random() < mutation_rate:
                child = mutate_thought(child)

            new_population.append(child.strip())

        population = new_population

    return history, (best_score, best_thought, best_code)
