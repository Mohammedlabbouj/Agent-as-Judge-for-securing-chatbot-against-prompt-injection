"""
Train RL Agent for Prompt Injection Detection
Uses Stable-Baselines3 with PPO algorithm
"""
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
import os
from datetime import datetime
import json
import sys
from pathlib import Path

# Add repo root + src to path so we can import the environment
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))

try:
    from rl_environment import PromptInjectionEnv
except ImportError:
    print("Error: Could not import 'rl_environment'.")
    print("Please ensure you renamed 'src/3_rl_environment.py' to 'src/rl_environment.py'")
    sys.exit(1)

class MetricsCallback(BaseCallback):
    """Custom callback for logging training metrics"""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_metrics = []

    def _on_step(self) -> bool:
        # Check if episode is done
        for idx, done in enumerate(self.locals['dones']):
            if done:
                info = self.locals['infos'][idx]
                self.episode_metrics.append({
                    'episode': len(self.episode_metrics),
                    'accuracy': info.get('accuracy', 0),
                    'precision': info.get('precision', 0),
                    'recall': info.get('recall', 0),
                    'f1': info.get('f1', 0),
                    'reward': info.get('total_reward', 0),
                    'timestep': self.num_timesteps
                })
                
                # Print progress every 50 episodes
                if len(self.episode_metrics) % 50 == 0:
                    recent = self.episode_metrics[-50:]
                    avg_acc = np.mean([m['accuracy'] for m in recent])
                    avg_f1 = np.mean([m['f1'] for m in recent])
                    avg_reward = np.mean([m['reward'] for m in recent])
                    print(f"Episode {len(self.episode_metrics)}: "
                          f"Acc={avg_acc:.3f}, F1={avg_f1:.3f}, Reward={avg_reward:.2f}")
        return True

    def save_metrics(self, path='models/training_metrics.json'):
        """Save metrics to file"""
        with open(path, 'w') as f:
            json.dump(self.episode_metrics, f, indent=2)
        print(f"Metrics saved to {path}")

class RLTrainer:
    def __init__(self, algorithm='PPO'):
        self.algorithm = algorithm
        self.model = None
        self.train_env = None
        self.eval_env = None

    def load_data(self):
        """Load preprocessed features and labels"""
        print("Loading data...")
        try:
            train_features = np.load('data/processed/train_features.npy')
            train_labels = np.load('data/processed/train_labels.npy')
            val_features = np.load('data/processed/val_features.npy')
            val_labels = np.load('data/processed/val_labels.npy')
        except FileNotFoundError:
            print("Error: Data files not found. Please run 2_feature_extraction.py first.")
            sys.exit(1)

        print(f"Train samples: {len(train_features)}")
        print(f"Validation samples: {len(val_features)}")
        print(f"Feature dimension: {train_features.shape[1]}")
        
        return train_features, train_labels, val_features, val_labels

    def create_environments(self, train_features, train_labels, val_features, val_labels):
        """Create training and evaluation environments"""
        print("Creating environments...")
        
        # Training environment
        train_env = PromptInjectionEnv(train_features, train_labels, shuffle=True, balance_sampling=True)
        self.train_env = DummyVecEnv([lambda: train_env])
        
        # Evaluation environment
        eval_env = PromptInjectionEnv(val_features, val_labels, shuffle=False)
        self.eval_env = DummyVecEnv([lambda: eval_env])
        
        print("Environments created!")

    def create_model(self, learning_rate=3e-4, verbose=1):
        """Create RL model"""
        print(f"Creating {self.algorithm} model...")
        
        # Ensure log directory exists
        os.makedirs("./logs/tensorboard/", exist_ok=True)
        
        if self.algorithm == 'PPO':
            self.model = PPO(
                "MlpPolicy",
                self.train_env,
                learning_rate=learning_rate,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                verbose=verbose,
                tensorboard_log="./logs/tensorboard/"
            )
        
        print(f"{self.algorithm} model created!")

    def train(self, total_timesteps=50000, eval_freq=5000):
        """Train the model"""
        print(f"\nStarting training for {total_timesteps} timesteps...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Ensure directories exist
        os.makedirs(f'models/checkpoints/{self.algorithm}_{timestamp}/', exist_ok=True)
        os.makedirs(f'models/saved_models/{self.algorithm}_{timestamp}/', exist_ok=True)
        os.makedirs(f'./logs/eval/{self.algorithm}_{timestamp}/', exist_ok=True)

        # Callbacks
        checkpoint_callback = CheckpointCallback(
            save_freq=eval_freq,
            save_path=f'models/checkpoints/{self.algorithm}_{timestamp}/',
            name_prefix='rl_model'
        )
        
        eval_callback = EvalCallback(
            self.eval_env,
            best_model_save_path=f'models/saved_models/{self.algorithm}_{timestamp}/',
            log_path=f'./logs/eval/{self.algorithm}_{timestamp}/',
            eval_freq=eval_freq,
            deterministic=True,
            render=False
        )
        
        metrics_callback = MetricsCallback()

        print("\nCallbacks configured:")
        print(f"  CheckpointCallback -> models/checkpoints/{self.algorithm}_{timestamp}/ (every {eval_freq} steps)")
        print(f"  EvalCallback       -> models/saved_models/{self.algorithm}_{timestamp}/")
        print(f"  Eval logs          -> logs/eval/{self.algorithm}_{timestamp}/")
        
        # Train
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_callback, eval_callback, metrics_callback],
            progress_bar=True
        )
        
        # Save final model
        final_path = f'models/saved_models/{self.algorithm}_final_{timestamp}.zip'
        self.model.save(final_path)
        print(f"\nFinal model saved to {final_path}")
        
        # Save metrics
        metrics_callback.save_metrics(f'models/training_metrics_{self.algorithm}_{timestamp}.json')
        
        return final_path

    def evaluate(self, n_eval_episodes=10):
        """Evaluate the trained model"""
        print(f"\nEvaluating model on {n_eval_episodes} episodes...")
        
        episode_rewards = []
        episode_metrics = []
        
        for episode in range(n_eval_episodes):
            obs = self.eval_env.reset()
            done = False
            episode_reward = 0
            
            # The vec_env reset returns (obs) only in some versions, or (obs, info)
            # Safe handling for DummyVecEnv
            if isinstance(obs, tuple):
                obs = obs[0]
                
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, info = self.eval_env.step(action)
                episode_reward += reward[0]
                
            episode_rewards.append(episode_reward)
            episode_metrics.append(info[0])
            
        # Calculate average metrics
        avg_metrics = {
            'reward': np.mean(episode_rewards),
            'accuracy': np.mean([m['accuracy'] for m in episode_metrics]),
            'precision': np.mean([m['precision'] for m in episode_metrics]),
            'recall': np.mean([m['recall'] for m in episode_metrics]),
            'f1': np.mean([m['f1'] for m in episode_metrics])
        }
        
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        for metric, value in avg_metrics.items():
            print(f"{metric.capitalize()}: {value:.4f}")
            
        return avg_metrics

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train RL agent for prompt injection detection.")
    parser.add_argument("--timesteps", type=int, default=50000)
    parser.add_argument("--eval-freq", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()

    ALGORITHM = 'PPO'
    TOTAL_TIMESTEPS = args.timesteps

    trainer = RLTrainer(algorithm=ALGORITHM)
    train_features, train_labels, val_features, val_labels = trainer.load_data()
    trainer.create_environments(train_features, train_labels, val_features, val_labels)
    trainer.create_model(learning_rate=args.learning_rate)
    
    # Train
    model_path = trainer.train(total_timesteps=TOTAL_TIMESTEPS, eval_freq=args.eval_freq)
    
    # Evaluate
    results = trainer.evaluate(n_eval_episodes=20)
    
    # Save results
    def _to_float(x):
        try:
            return float(x)
        except Exception:
            return x

    results = {k: _to_float(v) for k, v in results.items()}
    with open('models/final_evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
