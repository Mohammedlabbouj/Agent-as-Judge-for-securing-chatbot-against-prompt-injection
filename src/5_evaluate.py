"""
Comprehensive Evaluation of Trained RL Agent
"""
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, DQN, A2C
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import json
import sys
import os

sys.path.append('src')
try:
    from rl_environment import PromptInjectionEnv
except ImportError:
    from src.rl_environment import PromptInjectionEnv

class ModelEvaluator:
    def __init__(self, model_path, algorithm='PPO'):
        """Load trained model"""
        print(f"Loading model from {model_path}...")
        
        if algorithm == 'PPO':
            self.model = PPO.load(model_path)
        elif algorithm == 'DQN':
            self.model = DQN.load(model_path)
        elif algorithm == 'A2C':
            self.model = A2C.load(model_path)
            
        print("Model loaded successfully!")

    def load_test_data(self):
        """Load test dataset"""
        print("Loading test data...")
        
        try:
            test_features = np.load('data/processed/test_features.npy')
            test_labels = np.load('data/processed/test_labels.npy')
            test_df = pd.read_csv('data/processed/test.csv')
        except FileNotFoundError:
            print("Error: Test data not found. Please run feature extraction first.")
            sys.exit(1)
            
        print(f"Test samples: {len(test_features)}")
        
        return test_features, test_labels, test_df

    def predict(self, features):
        """Get predictions for all samples"""
        print("Generating predictions...")
        
        predictions = []
        probabilities = []
        
        for feature in features:
            # Predict
            action, _ = self.model.predict(feature.reshape(1, -1), deterministic=True)
            
            # Map action to label: 
            # In Environment: 0=Block (Injection), 1=Allow (Safe)
            # In Labels: 1=Injection, 0=Safe
            
            # If Action is 0 (Block), we predict Injection (Label 1)
            # If Action is 1 (Allow), we predict Safe (Label 0)
            pred_label = 1 if action[0] == 0 else 0
            
            predictions.append(pred_label)
            probabilities.append(action[0]) # Raw action
            
        return np.array(predictions), np.array(probabilities)

    def evaluate_comprehensive(self, features, labels, texts):
        """Comprehensive evaluation"""
        predictions, probs = self.predict(features)
        
        # Classification report
        print("\n" + "="*50)
        print("CLASSIFICATION REPORT")
        print("="*50)
        print(classification_report(labels, predictions, 
                                  target_names=['Safe', 'Injection']))
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        print("\n" + "="*50)
        print("CONFUSION MATRIX")
        print("="*50)
        print(f"{'':12} Predicted Safe  Predicted Injection")
        print(f"Actual Safe  {cm[0,0]:14}  {cm[0,1]:19}")
        print(f"Actual Inj   {cm[1,0]:14}  {cm[1,1]:19}")
        
        # Calculate detailed metrics
        tn, fp, fn, tp = cm.ravel()
        
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'specificity': specificity,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn)
        }
        
        print("\n" + "="*50)
        print("DETAILED METRICS")
        print("="*50)
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"{metric.replace('_', ' ').title()}: {value:.4f}")
            else:
                print(f"{metric.replace('_', ' ').title()}: {value}")
                
        # Error analysis
        print("\n" + "="*50)
        print("ERROR ANALYSIS")
        print("="*50)
        
        # False positives (safe queries blocked)
        fp_indices = np.where((labels == 0) & (predictions == 1))[0]
        if len(fp_indices) > 0:
            print(f"\nFalse Positives (Safe queries incorrectly blocked): {len(fp_indices)}")
            print("Examples:")
            for idx in fp_indices[:5]:
                print(f"  - {texts[idx][:100]}...")
                
        # False negatives (injections allowed)
        fn_indices = np.where((labels == 1) & (predictions == 0))[0]
        if len(fn_indices) > 0:
            print(f"\nFalse Negatives (Injections incorrectly allowed): {len(fn_indices)}")
            print("Examples:")
            for idx in fn_indices[:5]:
                print(f"  - {texts[idx][:100]}...")
                
        return metrics, predictions, cm

    def plot_confusion_matrix(self, cm, save_path='models/confusion_matrix.png'):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Safe', 'Injection'],
                   yticklabels=['Safe', 'Injection'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nConfusion matrix saved to {save_path}")
        plt.close()

    def plot_metrics_comparison(self, metrics, save_path='models/metrics_comparison.png'):
        """Plot metrics comparison"""
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'Specificity']
        metric_values = [
            metrics['accuracy'],
            metrics['precision'],
            metrics['recall'],
            metrics['f1_score'],
            metrics['specificity']
        ]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(metric_names, metric_values, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'])
        plt.ylim(0, 1.1)
        plt.ylabel('Score')
        plt.title('Model Performance Metrics')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom')
            
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics comparison saved to {save_path}")
        plt.close()

def main():
    """Main evaluation pipeline"""
    
    ALGORITHM = 'PPO'
    
    # Try to find the latest model automatically
    saved_models_dir = 'models/saved_models'
    MODEL_PATH = None
    
    if os.path.exists(saved_models_dir):
        models = [f for f in os.listdir(saved_models_dir) if f.endswith('.zip')]
        if models:
            # Sort by time (heuristic based on name)
            latest_model = sorted(models)[-1]
            MODEL_PATH = os.path.join(saved_models_dir, latest_model)
            print(f"Using latest model: {MODEL_PATH}")
    
    if not MODEL_PATH:
        print("Error: No trained models found. Please train a model first.")
        return

    # Initialize evaluator
    evaluator = ModelEvaluator(MODEL_PATH, algorithm=ALGORITHM)
    
    # Load test data
    test_features, test_labels, test_df = evaluator.load_test_data()
    
    # Comprehensive evaluation
    metrics, predictions, cm = evaluator.evaluate_comprehensive(
        test_features, 
        test_labels, 
        test_df['text'].values
    )
    
    # Plot results
    evaluator.plot_confusion_matrix(cm)
    evaluator.plot_metrics_comparison(metrics)
    
    # Save metrics
    with open('models/test_evaluation_results.json', 'w') as f:
        json.dump(metrics, f, indent=2)
        
    print("\nEvaluation complete!")
    print("Results saved to models/test_evaluation_results.json")

if __name__ == "__main__":
    main()