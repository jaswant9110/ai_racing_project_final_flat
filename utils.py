import os
import gym
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import EvalCallback
from env_wrappers import CustomCarRacing

ENV_NAME = "CarRacing-v0"
TIMESTEPS = 100_000

algo_classes = {"PPO": PPO, "A2C": A2C, "DQN": DQN}

def make_env(seed=0, for_training=True):
    def _init():
        env = gym.make(ENV_NAME)
        env = CustomCarRacing(env)
        env = Monitor(env)
        env.seed(seed)
        return env
    set_random_seed(seed)
    env = DummyVecEnv([_init])
    if for_training:
        env = VecFrameStack(env, n_stack=4)
    return env

def train_model(algo_name, seed):
    env = make_env(seed, for_training=True)
    model_path = f"models/{algo_name}/seed_{seed}"
    os.makedirs(model_path, exist_ok=True)
    model = algo_classes[algo_name]("CnnPolicy", env, verbose=0, tensorboard_log="logs")
    eval_env = make_env(seed, for_training=False)
    eval_callback = EvalCallback(eval_env, best_model_save_path=model_path,
                                 log_path=model_path, eval_freq=5000,
                                 deterministic=True, render=False)
    model.learn(total_timesteps=TIMESTEPS, callback=eval_callback)
    model.save(f"{model_path}/car_racing")
    env.close()

def evaluate_model(algo_name, seed):
    env = make_env(seed, for_training=False)
    model_path = f"models/{algo_name}/seed_{seed}/car_racing"
    model = algo_classes[algo_name].load(model_path)
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=5, render=False)
    env.close()
    return mean_reward, std_reward

def rule_based_agent():
    env = gym.make(ENV_NAME)
    rewards = []
    for ep in range(5):
        obs = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = [0.0, 1.0, 0.0]
            obs, reward, done, _ = env.step(action)
            total_reward += reward
        rewards.append(total_reward)
    env.close()
    return np.mean(rewards), np.std(rewards)

def plot_results(results):
    algos = list(results.keys())
    means = [results[a][0] for a in algos]
    stds = [results[a][1] for a in algos]
    plt.figure(figsize=(10, 6))
    plt.bar(algos, means, yerr=stds, capsize=5)
    plt.ylabel("Mean Reward")
    plt.title("Performance of RL Algorithms vs Rule-Based Agent")
    plt.grid()
    plt.savefig("results/performance_comparison.png")
    plt.show()
