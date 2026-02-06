"""
Evaluate a saved RL model and write metrics JSON.
"""
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_environment import PromptInjectionEnv


def load_data():
    train_features = np.load('data/processed/train_features.npy')
    train_labels = np.load('data/processed/train_labels.npy')
    val_features = np.load('data/processed/val_features.npy')
    val_labels = np.load('data/processed/val_labels.npy')
    return train_features, train_labels, val_features, val_labels


def evaluate(model, eval_env, n_eval_episodes=20):
    episode_rewards = []
    episode_metrics = []

    for _ in range(n_eval_episodes):
        obs = eval_env.reset()
        done = False
        episode_reward = 0

        if isinstance(obs, tuple):
            obs = obs[0]

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)
            episode_reward += reward[0]

        episode_rewards.append(episode_reward)
        episode_metrics.append(info[0])

    avg_metrics = {
        'reward': np.mean(episode_rewards),
        'accuracy': np.mean([m['accuracy'] for m in episode_metrics]),
        'precision': np.mean([m['precision'] for m in episode_metrics]),
        'recall': np.mean([m['recall'] for m in episode_metrics]),
        'f1': np.mean([m['f1'] for m in episode_metrics])
    }
    return avg_metrics


def to_float_dict(d):
    return {k: float(v) for k, v in d.items()}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate saved RL model.")
    parser.add_argument("--model", type=str, required=True, help="Path to saved PPO model .zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out", type=str, default="models/final_evaluation_results.json")
    args = parser.parse_args()

    _, _, val_features, val_labels = load_data()

    eval_env = DummyVecEnv([lambda: PromptInjectionEnv(val_features, val_labels, shuffle=False)])
    model = PPO.load(args.model)

    results = evaluate(model, eval_env, n_eval_episodes=args.episodes)
    results = to_float_dict(results)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("Saved results to", out_path)
    print(results)


if __name__ == "__main__":
    main()
