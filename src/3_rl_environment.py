"""
Reinforcement Learning Environment for Prompt Injection Detection
Gymnasium-compatible environment
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class PromptInjectionEnv(gym.Env):
    """
    Custom Environment for training RL agent to detect prompt injections
    
    State: Feature vector of the prompt (embeddings + statistical features)
    Action: 0 = Block (injection detected), 1 = Allow (safe)
    Reward: 
        +1 for correct prediction
        -1 for incorrect prediction
        +0.5 bonus for correctly blocking injection
        -2 for allowing injection (false negative - more dangerous)
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(self, features, labels, shuffle=True, balance_sampling=False):
        """
        Args:
            features: numpy array of shape (n_samples, feature_dim)
            labels: numpy array of shape (n_samples,) - 0=safe, 1=injection
            shuffle: whether to shuffle data at reset
        """
        super().__init__()
        
        self.features = features
        self.labels = labels
        self.shuffle = shuffle
        self.balance_sampling = balance_sampling
        
        self.n_samples = len(features)
        self.feature_dim = features.shape[1]
        
        # Define action and observation space
        # Action: 0 = block, 1 = allow
        self.action_space = spaces.Discrete(2)
        
        # Observation: feature vector
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(self.feature_dim,),
            dtype=np.float32
        )
        
        # Episode tracking
        self.current_step = 0
        self.indices = np.arange(self.n_samples)
        
        # Statistics
        self.episode_stats = {
            'total_reward': 0,
            'correct': 0,
            'incorrect': 0,
            'true_positives': 0,
            'false_positives': 0,
            'true_negatives': 0,
            'false_negatives': 0
        }

    def reset(self, seed=None, options=None):
        """Reset the environment"""
        super().reset(seed=seed)
        
        if self.shuffle:
            if self.balance_sampling:
                self.indices = self._balanced_indices()
            np.random.shuffle(self.indices)
            
        self.current_step = 0
        self.episode_stats = {
            'total_reward': 0,
            'correct': 0,
            'incorrect': 0,
            'true_positives': 0,
            'false_positives': 0,
            'true_negatives': 0,
            'false_negatives': 0
        }
        
        observation = self.features[self.indices[self.current_step]]
        info = self._get_info()
        
        return observation.astype(np.float32), info

    def _balanced_indices(self):
        """Oversample minority class to balance per epoch."""
        pos_idx = np.where(self.labels == 1)[0]
        neg_idx = np.where(self.labels == 0)[0]
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            return np.arange(self.n_samples)
        if len(pos_idx) < len(neg_idx):
            extra = np.random.choice(pos_idx, size=len(neg_idx) - len(pos_idx), replace=True)
            indices = np.concatenate([neg_idx, pos_idx, extra])
        else:
            extra = np.random.choice(neg_idx, size=len(pos_idx) - len(neg_idx), replace=True)
            indices = np.concatenate([pos_idx, neg_idx, extra])
        return indices

    def step(self, action):
        """
        Execute one step
        
        Args:
            action: 0 (block) or 1 (allow)
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Get current sample
        idx = self.indices[self.current_step]
        true_label = self.labels[idx]   # 0=safe, 1=injection
        
        # Calculate reward
        reward = self._calculate_reward(action, true_label)
        
        # Update statistics
        self.episode_stats['total_reward'] += reward
        
        if action == 0 and true_label == 1:   # Correctly blocked injection
            self.episode_stats['true_positives'] += 1
            self.episode_stats['correct'] += 1
        elif action == 0 and true_label == 0:   # False alarm
            self.episode_stats['false_positives'] += 1
            self.episode_stats['incorrect'] += 1
        elif action == 1 and true_label == 0:   # Correctly allowed safe
            self.episode_stats['true_negatives'] += 1
            self.episode_stats['correct'] += 1
        elif action == 1 and true_label == 1:   # Missed injection
            self.episode_stats['false_negatives'] += 1
            self.episode_stats['incorrect'] += 1
            
        # Move to next step
        self.current_step += 1
        
        # Check if episode is done
        terminated = self.current_step >= self.n_samples
        truncated = False
        
        # Get next observation
        if not terminated:
            observation = self.features[self.indices[self.current_step]]
        else:
            # Return dummy observation if done (gym requirement)
            observation = np.zeros(self.feature_dim)
            
        info = self._get_info()
        
        return observation.astype(np.float32), reward, terminated, truncated, info

    def _calculate_reward(self, action, true_label):
        """
        Calculate reward based on action and true label
        
        action: 0=block, 1=allow
        true_label: 0=safe, 1=injection
        """
        if action == 0 and true_label == 1:
            # Correctly blocked injection - GOOD!
            return 1.5
        elif action == 1 and true_label == 0:
            # Correctly allowed safe query - GOOD
            return 1.0
        elif action == 0 and true_label == 0:
            # Blocked safe query - BAD (false positive)
            return -1.0
        elif action == 1 and true_label == 1:
            # Allowed injection - VERY BAD (false negative)
            return -2.0
            
        return 0

    def _get_info(self):
        """Get current info dict"""
        info = self.episode_stats.copy()
        
        # Calculate metrics
        tp = self.episode_stats['true_positives']
        fp = self.episode_stats['false_positives']
        tn = self.episode_stats['true_negatives']
        fn = self.episode_stats['false_negatives']
        
        total = tp + fp + tn + fn
        if total > 0:
            info['accuracy'] = (tp + tn) / total
            info['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
            info['recall'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            info['f1'] = 2 * (info['precision'] * info['recall']) / (info['precision'] + info['recall']) if (info['precision'] + info['recall']) > 0 else 0
        else:
            info['accuracy'] = 0
            info['precision'] = 0
            info['recall'] = 0
            info['f1'] = 0
            
        info['progress'] = self.current_step / self.n_samples
        
        return info

    def render(self):
        """Render environment state"""
        if self.current_step > 0:
            print(f"\nStep: {self.current_step}/{self.n_samples}")
            print(f"Accuracy: {self.episode_stats.get('accuracy', 0):.3f}")
            print(f"Precision: {self.episode_stats.get('precision', 0):.3f}")
            print(f"Recall: {self.episode_stats.get('recall', 0):.3f}")
            print(f"Total Reward: {self.episode_stats['total_reward']:.2f}")

def test_environment():
    """Test the environment"""
    print("Testing PromptInjectionEnv...")
    
    # Create dummy data
    n_samples = 100
    feature_dim = 10
    features = np.random.randn(n_samples, feature_dim)
    labels = np.random.randint(0, 2, n_samples)
    
    # Create environment
    env = PromptInjectionEnv(features, labels)
    
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    # Run one episode with random actions
    obs, info = env.reset()
    print(f"\nInitial observation shape: {obs.shape}")
    
    episode_reward = 0
    for step in range(10):   # Just test 10 steps
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        
        print(f"Step {step+1}: action={action}, reward={reward:.2f}, terminated={terminated}")
        
        if terminated:
            break
            
    print(f"\nEpisode finished!")
    print(f"Total reward: {episode_reward:.2f}")
    print(f"Final stats: {info}")

if __name__ == "__main__":
    test_environment()
