import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import logging
from typing import Tuple, Dict, Any
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def prepare_ground_truth_data(
    malicious_df: pd.DataFrame,
    benign_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Prepare ground truth data for model training and evaluation.
    
    Args:
        malicious_df: DataFrame containing malicious samples
        benign_df: DataFrame containing benign samples
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    # Add labels
    malicious_df['label'] = 1
    benign_df['label'] = 0
    
    # Combine and shuffle
    combined_df = pd.concat([malicious_df, benign_df], ignore_index=True)
    combined_df = combined_df.sample(frac=1, random_state=random_state)
    
    # Split features and labels
    X = combined_df.drop('label', axis=1)
    y = combined_df['label']
    
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

def train_ground_truth_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_params: Dict[str, Any] = None
) -> Any:
    """
    Train a model on ground truth data.
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_params: Model parameters
    
    Returns:
        Trained model
    """
    from sklearn.ensemble import RandomForestClassifier
    
    if model_params is None:
        model_params = {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 42
        }
    
    model = RandomForestClassifier(**model_params)
    model.fit(X_train, y_train)
    
    return model

def evaluate_ground_truth_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Evaluate model performance on ground truth data.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
    
    Returns:
        Dictionary of evaluation metrics
    """
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'classification_report': classification_report(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    return metrics

def save_model_and_metrics(
    model: Any,
    metrics: Dict[str, float],
    output_dir: Path
) -> None:
    """
    Save trained model and evaluation metrics.
    
    Args:
        model: Trained model
        metrics: Evaluation metrics
        output_dir: Directory to save the model and metrics
    """
    model_dir = output_dir / 'model'
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    joblib.dump(model, model_dir / 'ground_truth_model.joblib')
    
    # Save metrics
    with open(model_dir / 'ground_truth_metrics.txt', 'w') as f:
        f.write("Ground Truth Model Evaluation Metrics\n")
        f.write("===================================\n\n")
        f.write(metrics['classification_report'])
        f.write(f"\nROC AUC Score: {metrics['roc_auc']:.4f}")
    
    logger.info(f"Saved model and metrics to {model_dir}")

def run_ground_truth_pipeline(
    malicious_df: pd.DataFrame,
    benign_df: pd.DataFrame,
    output_dir: Path,
    model_params: Dict[str, Any] = None
) -> None:
    """
    Run the complete ground truth model pipeline.
    
    Args:
        malicious_df: DataFrame containing malicious samples
        benign_df: DataFrame containing benign samples
        output_dir: Directory to save outputs
        model_params: Model parameters
    """
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_ground_truth_data(malicious_df, benign_df)
    
    # Train model
    model = train_ground_truth_model(X_train, y_train, model_params)
    
    # Evaluate model
    metrics = evaluate_ground_truth_model(model, X_test, y_test)
    
    # Save results
    save_model_and_metrics(model, metrics, output_dir)
    
    logger.info("Completed ground truth model pipeline") 