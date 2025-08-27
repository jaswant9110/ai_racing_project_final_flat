from utils import evaluate_model, rule_based_agent
from config import ALGORITHMS, SEEDS
import numpy as np
import json

results = {}

for algo in ALGORITHMS:
    rewards = []
    for seed in SEEDS:
        print(f"Evaluating {algo} with seed {seed}")
        mean_r, _ = evaluate_model(algo, seed)
        rewards.append(mean_r)
    avg = np.mean(rewards)
    std = np.std(rewards)
    results[algo] = (avg, std)

print("Evaluating Rule-Based Agent")
avg_rb, std_rb = rule_based_agent()
results["Rule-Based"] = (avg_rb, std_rb)

with open("results.json", "w") as f:
    json.dump(results, f)

print("Final Results:", results)
