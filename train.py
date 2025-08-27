import os
from utils import train_model
from config import ALGORITHMS, SEEDS

os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

for algo in ALGORITHMS:
    for seed in SEEDS:
        print(f"Training {algo} with seed {seed}")
        train_model(algo, seed)
