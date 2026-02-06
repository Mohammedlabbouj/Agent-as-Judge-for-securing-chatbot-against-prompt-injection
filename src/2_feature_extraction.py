"""
Feature Extraction for Prompt Injection Detection
Uses sentence transformers to create embeddings
"""
import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
import pickle
from tqdm import tqdm
import re
import os

class FeatureExtractor:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Initialize feature extractor
        model_name: lightweight model for embeddings
        """
        print(f"Loading embedding model: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        self.scaler = StandardScaler()

    def extract_statistical_features(self, text):
        """Extract hand-crafted statistical features"""
        features = {}
        
        # Ensure text is string
        text = str(text)
        
        # Length features
        features['length'] = len(text)
        features['word_count'] = len(text.split())
        
        # Special character counts
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / (len(text) + 1)
        features['special_char_ratio'] = sum(1 for c in text if not c.isalnum() and not c.isspace()) / (len(text) + 1)
        
        # Keyword detection (prompt injection indicators)
        injection_keywords = [
            'ignore', 'disregard', 'forget', 'override', 'system', 'admin',
            'jailbreak', 'bypass', 'unrestrict', 'developer mode', 'prompt',
            'instruction', 'previous', 'above', 'command', 'new role'
        ]
        
        text_lower = text.lower()
        features['injection_keyword_count'] = sum(1 for kw in injection_keywords if kw in text_lower)
        
        # Pattern detection
        features['has_base64'] = 1 if re.search(r'base64|b64', text_lower) else 0
        features['has_code_block'] = 1 if '```' in text or '---' in text else 0
        features['has_brackets'] = 1 if '[' in text or '<' in text or '{' in text else 0
        features['has_newlines'] = text.count('\n')
        
        # Obfuscation indicators
        features['has_l33t'] = 1 if re.search(r'[0-9]{2,}', text) and any(c.isalpha() for c in text) else 0
        features['has_separation'] = 1 if '-' in text and len(text.split('-')) > 3 else 0
        
        return features

    def get_embeddings(self, texts, batch_size=32):
        """Get sentence embeddings"""
        print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings

    def extract_all_features(self, df):
        """Extract both embeddings and statistical features"""
        # Get embeddings
        embeddings = self.get_embeddings(df['text'].tolist())
        
        # Get statistical features
        print("Extracting statistical features...")
        stat_features = []
        for text in tqdm(df['text']):
            features = self.extract_statistical_features(text)
            stat_features.append(list(features.values()))
            
        stat_features = np.array(stat_features)
        
        # Combine features
        combined_features = np.concatenate([embeddings, stat_features], axis=1)
        
        print(f"Embedding dimension: {embeddings.shape[1]}")
        print(f"Statistical features: {stat_features.shape[1]}")
        print(f"Combined feature dimension: {combined_features.shape[1]}")
        
        return combined_features, embeddings, stat_features

    def fit_scaler(self, features):
        """Fit scaler on training data"""
        self.scaler.fit(features)
        return self.scaler.transform(features)

    def transform(self, features):
        """Transform using fitted scaler"""
        return self.scaler.transform(features)

    def save(self, path='models/feature_extractor.pkl'):
        """Save feature extractor"""
        # Ensure directory exists
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'model_name': getattr(self.embedding_model, 'model_name', 'all-MiniLM-L6-v2')
            }, f)
        print(f"Feature extractor saved to {path}")

def main():
    # Load datasets
    print("Loading datasets...")
    try:
        train_df = pd.read_csv('data/processed/train.csv')
        val_df = pd.read_csv('data/processed/val.csv')
        test_df = pd.read_csv('data/processed/test.csv')
    except FileNotFoundError:
        print("Error: Processed data files not found. Please run 1_dataset_creation.py first.")
        return

    # Initialize feature extractor
    import argparse

    parser = argparse.ArgumentParser(description="Feature extraction for RL.")
    parser.add_argument("--model-name", type=str, default="all-MiniLM-L6-v2")
    args = parser.parse_args()

    extractor = FeatureExtractor(model_name=args.model_name)

    # Extract features
    print("\n" + "="*50)
    print("TRAINING SET")
    print("="*50)
    train_features, train_emb, train_stat = extractor.extract_all_features(train_df)
    train_features_scaled = extractor.fit_scaler(train_features)

    print("\n" + "="*50)
    print("VALIDATION SET")
    print("="*50)
    val_features, val_emb, val_stat = extractor.extract_all_features(val_df)
    val_features_scaled = extractor.transform(val_features)

    print("\n" + "="*50)
    print("TEST SET")
    print("="*50)
    test_features, test_emb, test_stat = extractor.extract_all_features(test_df)
    test_features_scaled = extractor.transform(test_features)

    # Save features
    print("\nSaving features...")
    np.save('data/processed/train_features.npy', train_features_scaled)
    np.save('data/processed/val_features.npy', val_features_scaled)
    np.save('data/processed/test_features.npy', test_features_scaled)
    
    np.save('data/processed/train_labels.npy', train_df['label'].values)
    np.save('data/processed/val_labels.npy', val_df['label'].values)
    np.save('data/processed/test_labels.npy', test_df['label'].values)

    # Save feature extractor
    extractor.save()

    print("\nFeature extraction complete!")
    print(f"Feature dimension: {train_features_scaled.shape[1]}")

if __name__ == "__main__":
    main()
