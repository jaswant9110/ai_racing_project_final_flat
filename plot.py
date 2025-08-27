from utils import plot_results
import json

with open("results.json", "r") as f:
    results = json.load(f)

plot_results(results)
