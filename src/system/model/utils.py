import psutil
import logging
import multiprocessing
import numpy as np
from sklearn.metrics import f1_score

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def log_memory_usage():
    """Log current memory usage."""
    process = psutil.Process()
    memory_info = process.memory_info()
    memory_gb = memory_info.rss / (1024**3)
    logger.info(f"Current memory usage: {memory_gb:.2f} GB")

def get_optimal_workers():
    """Return fixed worker configuration of 5 processes with 3 threads each."""
    outer_workers = 24  # Number of processes for GridSearchCV
    inner_workers = 4  # Number of threads per process for model training
    
    logger.info(f"Using fixed worker configuration: {outer_workers} processes with {inner_workers} threads each")
    return outer_workers, inner_workers

def reduction_recall_auc_score(estimator, X, y_true):
    """
    Custom scoring function that calculates the AUC of the data reduction vs. recall curve.
    
    Parameters:
    -----------
    estimator : estimator object
        The model to evaluate
    X : array-like
        The input features
    y_true : array-like
        True binary labels
        
    Returns:
    --------
    float
        AUC of the data reduction vs. recall curve
    """
    y_pred_proba = estimator.predict_proba(X)[:, 1]
    
    # Generate thresholds
    thresholds = np.linspace(0, 1, 100)
    
    # Calculate recall and data reduction for each threshold
    recalls = []
    reductions = []
    orig_size = len(y_true)
    
    for t in thresholds:
        y_pred = (y_pred_proba >= t).astype(int)
        num_pos = np.sum(y_pred)
        rec = np.sum((y_pred == 1) & (y_true == 1)) / np.sum(y_true == 1)
        reduction = (1 - num_pos / orig_size) * 100
        
        recalls.append(rec)
        reductions.append(reduction)
    
    # Calculate AUC using trapezoidal rule
    auc = np.trapz(recalls, reductions)
    
    return auc 

def average_f1_score(y_true, y_pred_proba, thresholds=None):
    """
    Calculate the average F1 score across multiple thresholds.
    
    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_pred_proba : array-like
        Predicted probabilities for the positive class
    thresholds : array-like, optional
        Thresholds to use for calculating F1 scores. If None, uses 100 evenly spaced thresholds.
        
    Returns:
    --------
    float
        Average F1 score across all thresholds
    """
    if thresholds is None:
        thresholds = np.linspace(0, 1, 100)
    
    f1_scores = []
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        f1_scores.append(f1)
    
    return np.mean(f1_scores)