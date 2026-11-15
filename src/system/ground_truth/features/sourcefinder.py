import pandas as pd
import numpy as np
from github_utils import read_report_file, get_github_events_by_actor, get_github_events_by_repo, get_features_from_ids
# from ground_truth.model_integration import run_ground_truth_pipeline
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2, SelectKBest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef
import re
import json
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import torch
from transformers import AutoTokenizer, AutoModel
from torch.optim import AdamW
import hashlib

import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import random
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
import functools


class TextPreprocessor:
    """Handles text preprocessing for repository names."""
    
    def __init__(self):
        # Download required NLTK data
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
        except Exception as e:
            print(f"Warning: Failed to download NLTK data: {e}")
        
        # Initialize stemmer and stopwords
        self.stemmer = PorterStemmer()
        try:
            self.stopwords = set(stopwords.words('english'))
        except:
            # Fallback list if NLTK stopwords not available
            self.stopwords = {
                'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
                'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
                'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
                'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
                'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
                'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
                'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 'after',
                'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
                'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
                'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
                'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
                'just', 'don', 'should', 'now'
            }
    
    def preprocess_text(self, text):
        """
        Apply comprehensive text preprocessing.
        
        Args:
            text: Input text to preprocess
            
        Returns:
            List of preprocessed tokens
        """
        if not text:
            return []
        
        # Character-level preprocessing
        text = self._character_level_preprocessing(text)
        
        # Word-level preprocessing
        tokens = self._word_level_preprocessing(text)
        
        # Entity-level preprocessing
        # tokens = self._entity_level_preprocessing(tokens)
        
        return tokens
    
    def _character_level_preprocessing(self, text):
        """Apply character-level preprocessing."""
        # Remove all special characters and punctuation, keep only letters and numbers
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove non-ASCII characters
        text = re.sub(r'[^\x00-\x7F]', ' ', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _word_level_preprocessing(self, text):
        """Apply word-level preprocessing."""
        # Tokenize on whitespace
        tokens = text.split()
        
        # Remove stopwords
        tokens = [token for token in tokens if token not in self.stopwords]
        
        # Apply Porter stemming
        tokens = [self.stemmer.stem(token) for token in tokens]
        
        return tokens
    
    def _entity_level_preprocessing(self, tokens):
        """Apply entity-level preprocessing."""
        filtered_tokens = []
        
        for token in tokens:
            # Remove URLs (contain 'http' or 'www')
            if 'http' in token or 'www' in token:
                continue
            
            # Remove emails (contain '@')
            if '@' in token:
                continue
            
            # Remove purely numeric tokens
            if token.isdigit():
                continue
            
            # Keep token if it passes all filters
            filtered_tokens.append(token)
        
        return filtered_tokens



def get_nlp_features(config, repo_names, class_obj, y=None, train_idx=None, test_idx=None):
    """
    Get NLP features for the given dataset and class object using Bag-of-Words approach.
    
    Args:
        config: Configuration dictionary
        repo_names: List of repository names
        class_obj: Class object to process ('repo', 'actor', 'commit')
        y: Series of true/false labels for each repo_name (for chi2 feature selection)
        train_idx: Indices of training samples (used for chi2 feature selection to prevent data leakage)
        test_idx: Indices of test samples
    
    Returns:
        DataFrame with NLP features
    """
    # cached_nlp_features = get_cached_dataset(config, dataset_id, f"{class_obj}_nlp")
    # if cached_nlp_features is not None:
    #     return cached_nlp_features
    
    # report, report_data = get_report_data(config, dataset_id)
    # repo_names = report_data.get('repo_name', [])
        
    preprocessor = TextPreprocessor()
    preprocessed_texts = []
    valid_repo_names = []
    valid_labels = []


    print(f"Processing {len(repo_names)} repository names for NLP features")
    
    for repo_name in repo_names:
        
        # Find the corresponding label if y is provided
        label = None
        if y is not None:
            repo_idx = repo_names.index(repo_name)
            label = y.iloc[repo_idx] if hasattr(y, 'iloc') else y[repo_idx]
        
        # Preprocess the repository name
        tokens = preprocessor.preprocess_text(repo_name)
        text = ' '.join(tokens) if tokens else ''
        
        if text:  # Only include non-empty preprocessed texts
            preprocessed_texts.append(text)
            valid_repo_names.append(repo_name)
            if y is not None:
                valid_labels.append(1 if label else 0)  # Convert to binary
        else:
            print(f"Skipping empty preprocessed text for repo: {repo_name}")
    
    if not preprocessed_texts:
        print("No valid preprocessed texts found")
        empty_df = pd.DataFrame(columns=['repo_name'])
        write_cached_dataset(config, dataset_id, f"{class_obj}_nlp", empty_df)
        return empty_df
    
    print(f"Successfully preprocessed {len(preprocessed_texts)} repository names")
    
    # Use CountVectorizer for Bag-of-Words (similar to milestone3)
    vectorizer = CountVectorizer(
        binary=True,  # Binary presence/absence
        lowercase=False,  # Already preprocessed
        token_pattern=r'\b\w+\b',  # Simple word tokenization
        min_df=1,  # Minimum document frequency (relaxed for repo names)
        max_df=0.95  # Maximum document frequency
    )
    
    # Fit and transform texts
    try:
        train_texts = [preprocessed_texts[i] for i in train_idx]
        vectorizer.fit(train_texts)
        X = vectorizer.transform(preprocessed_texts)
        feature_names = vectorizer.get_feature_names_out()
        
        print(f"Extracted {len(feature_names)} unique features from repository names")
        
        # Apply chi2 feature selection if labels are available
        if y is not None and len(valid_labels) > 0 and train_idx is not None:
            print(f"  Initial vocabulary size: {len(vectorizer.vocabulary_)}")
            
            # Set the number of features to select (can be adjusted)
            n_features = min(100, len(feature_names))  # Select top 100 features or all if less
            
            if len(feature_names) > n_features:
                # Only use training data for chi2 feature selection to prevent data leakage
                X_train = X[train_idx]
                y_train = [valid_labels[i] for i in train_idx]
                
                selector = SelectKBest(chi2, k=n_features)
                selector.fit(X_train, y_train)
                
                # Apply selection to all data
                X_selected = selector.transform(X)
                
                # Get selected feature names
                selected_indices = selector.get_support(indices=True)
                selected_feature_names = [feature_names[i] for i in selected_indices]
                
                print(f"  Selected {len(selected_feature_names)} features using chi2 (train set only)")
                X = X_selected
                feature_names = selected_feature_names
            else:
                print(f"  Using all {len(feature_names)} features (less than {n_features})")
        elif y is not None and len(valid_labels) > 0 and train_idx is None:
            print("  Warning: Labels provided but no train_idx specified - skipping chi2 selection to prevent data leakage")
        
        # Convert to dense array for DataFrame creation
        X_dense = X.toarray()
        
        # Create DataFrame with repo_id, repo names and features
        nlp_data = {
            'repo_name': valid_repo_names
        }
        
        # Add each feature as a column
        for i, feature_name in enumerate(feature_names):
            nlp_data[f'repo_bow_{feature_name}'] = X_dense[:, i]
        
        nlp_df = pd.DataFrame(nlp_data)
        
        # Add some basic statistics about the repository names
        nlp_df['repo_name_length'] = nlp_df['repo_name'].str.len()
        nlp_df['repo_has_numbers'] = nlp_df['repo_name'].str.contains(r'\d').astype(int)
        nlp_df['repo_has_uppercase'] = nlp_df['repo_name'].str.contains(r'[A-Z]').astype(int)
        nlp_df['repo_num_words'] = nlp_df['repo_name'].apply(lambda x: len(x.split('/')))
        
        print(f"Created NLP feature matrix with shape: {nlp_df.shape}")
        
    except Exception as e:
        print(f"Error in feature extraction: {e}")
        # Return basic features only
        nlp_df = pd.DataFrame({
            'repo_name': valid_repo_names,
            'repo_name_length': [len(name) for name in valid_repo_names],
            'repo_has_numbers': [int(bool(re.search(r'\d', name))) for name in valid_repo_names],
            'repo_has_uppercase': [int(bool(re.search(r'[A-Z]', name))) for name in valid_repo_names],
            'repo_num_words': [len(name.split('/')) for name in valid_repo_names]
        })
    
    # Cache the results
    # write_cached_dataset(config, dataset_id, f"{class_obj}_nlp", nlp_df)
    
    return nlp_df



