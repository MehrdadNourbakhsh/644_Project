import os
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import wandb
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.metrics import classification_report, precision_recall_curve, average_precision_score, confusion_matrix, roc_curve, auc, f1_score, matthews_corrcoef
from itertools import product
from .utils import logger, log_memory_usage, get_optimal_workers, reduction_recall_auc_score, average_f1_score
from tqdm import tqdm
import multiprocessing

# Set environment variable to prevent wandb from using multiprocessing
os.environ["WANDB_START_METHOD"] = "thread"

group_id = datetime.now().strftime("%Y%m%d_%H%M%S")

def get_model(output_dir, dataset_name):
    model_dir = output_dir / 'model' / (dataset_name if dataset_name else 'default')
    # if not exist, throw an error
    # else, return the random forest
    model_path = model_dir / 'rf_best_model.joblib'
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)
    return model


def train_and_evaluate_model(X, y, output_dir, dataset_name=None, train_idx=None, test_idx=None, cols_to_drop=[]):
    """
    Train and evaluate multiple models with different preprocessing steps using wandb tracking.
    Each hyperparameter combination gets its own run for better tracking and comparison.
    
    Args:
        X: Features
        y: Labels
        output_dir: Directory to save model outputs
        dataset_name: Name of the dataset (e.g. 'free', 'premium', 'random', 'long_tail')
    """
    logger.info("Starting model training and evaluation")
    log_memory_usage()
    
    # Create model subdirectory based on dataset name

    model_dir = output_dir / 'model' / (dataset_name if dataset_name else 'default')
    model_dir.mkdir(parents=True, exist_ok=True)
    
    X_dropped_cols = X[cols_to_drop]
    X = X.drop(columns=cols_to_drop)

    outer_workers, inner_workers = get_optimal_workers()
    
    # Define base configuration
    base_config = {
        "test_size": 0.3,
        "random_state": 42,
        "cv_folds": 5,
        # "n_jobs": 1,  # Set to 1 to avoid nested parallelism
        "inner_workers": inner_workers,
        "dataset_name": dataset_name
    }

    # Split data
    if train_idx is not None and test_idx is not None:
        logger.info("Using provided train/test indices for data splitting")
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    else:
        logger.info("Splitting data into train and test sets randomly")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
    logger.info(f"Training set shape: {X_train.shape}")
    logger.info(f"Test set shape: {X_test.shape}")

    # Define preprocessing pipelines with memory optimization
    logger.info("Setting up preprocessing pipelines")
    preprocessing_pipelines = {
        'none': Pipeline([('identity', FunctionTransformer())]),
        # 'standard': Pipeline([('scaler', StandardScaler())]),
        # 'pca': Pipeline([
        #     ('scaler', StandardScaler()),
        #     ('pca', PCA(n_components=min(100, X.shape[1])))
        # ])
    }

    # Define models and their parameter grids
    logger.info("Setting up model configurations")
    models = {
        'rf': {
            'pipeline': Pipeline([
                ('preprocessing', preprocessing_pipelines['none']),
                ('model', RandomForestClassifier(
                    random_state=42,
                    # n_jobs=1,  # Set to 1 to avoid parallel processing
                    verbose=0  # Disable verbose output
                ))
            ]),
            'param_grid': {
                'preprocessing': list(preprocessing_pipelines.keys()),
                'model__n_estimators': [100],
                'model__max_depth': [50],
                'model__min_samples_split': [10],
                'model__min_samples_leaf': [10],
                'model__class_weight': ["balanced"]
            }
        },
        # 'lr': {
        #     'pipeline': Pipeline([
        #         ('preprocessing', preprocessing_pipelines['none']),
        #         ('model', LogisticRegression(
        #             random_state=42,
        #             n_jobs=1  # Set to 1 to avoid nested parallelism
        #         ))
        #     ]),
        #     'param_grid': {
        #         'preprocessing': list(preprocessing_pipelines.keys()),
        #         'model__C': [0.1, 1.0, 10.0],
        #         'model__solver': ['liblinear', 'saga'],
        #         'model__class_weight': ["balanced"],
        #         'model__max_iter': [500]
        #     }
        # }
    }

    # Initialize wandb with a longer timeout
    wandb.init(
        project="github-malicious-detection",
        name=f"{dataset_name}_model_training_{group_id}" if dataset_name else f"model_training_{group_id}",
        group=group_id,
        config=base_config,
        settings=wandb.Settings(start_method="thread", _service_wait=60)
    )

    best_models = {}
    metrics_dict = {}
    for model_name, model_config in models.items():
        logger.info(f"\nTraining {model_name}...")
        log_memory_usage()
        
        # Create parameter grid for grid search
        search_params = [{
            'preprocessing': [preprocessing_pipelines[prep] for prep in model_config['param_grid']['preprocessing']],
            **{k: v for k, v in model_config['param_grid'].items() if k != 'preprocessing'}
        }]

        # Manual cross-validation with parallel processing
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        
        best_score = -np.inf
        best_params = None
        best_estimator = None
        
        # Create all parameter combinations
        param_combinations = []
        for params in search_params:
            for prep in params['preprocessing']:
                model_param_grid = {k.replace('model__', ''): v for k, v in params.items() if k.startswith('model__')}
                param_names = list(model_param_grid.keys())
                param_values = list(model_param_grid.values())
                
                for values in product(*param_values):
                    model_params = dict(zip(param_names, values))
                    param_combinations.append((prep, model_params))

        logger.info(f"Testing {len(param_combinations)} parameter combinations")
        
        # Process parameter combinations in parallel
        # with multiprocessing.Pool(processes=outer_workers) as pool:
        for i, (prep, model_params) in enumerate(tqdm(param_combinations, desc=f"Parameter combinations for {model_name}")):
            # Create a meaningful run name based on parameters
            prep_name = prep.__class__.__name__
            param_str = "_".join([f"{k}={v}" for k, v in model_params.items()])
            run_name = f"{model_name}_{prep_name}_{param_str}"
            
            # Log dataset info
            wandb.log({
                "dataset": {
                    "n_samples": int(len(X)),
                    "n_features": int(X.shape[1]),
                    "class_balance": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
                    "memory_usage_gb": float(X.memory_usage(deep=True).sum() / (1024**3))
                }
            })
            
            cv_scores = []
            
            # Create pipeline with qparameters
            current_model = model_config['pipeline'].named_steps['model']
            current_model.set_params(**model_params)
            pipeline = Pipeline([
                ('preprocessing', prep),
                ('model', current_model)
            ])
            
            # Perform cross-validation
            for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
                X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                # Fit and predict
                pipeline.fit(X_fold_train, y_fold_train)
                y_pred_proba = pipeline.predict_proba(X_fold_val)[:, 1]
                score = average_f1_score(y_fold_val, y_pred_proba)
                cv_scores.append(score)
                
                # Log fold results
                wandb.log({
                    "fold": fold,
                    "fold_score": score,
                    "fold_train_size": len(X_fold_train),
                    "fold_val_size": len(X_fold_val)
                })
            
            # Calculate mean CV score
            mean_cv_score = np.mean(cv_scores)
            std_cv_score = np.std(cv_scores)
            
            # Log CV results
            wandb.log({
                "mean_cv_score": mean_cv_score,
                "std_cv_score": std_cv_score
            })
            
            # Update best parameters if better score found
            if mean_cv_score > best_score:
                best_score = mean_cv_score
                best_params = (prep, model_params)
                best_estimator = pipeline
                
                # Log best model metrics
                wandb.log({
                    "best_model": True,
                    "best_score": best_score
                })
    
        logger.info(f"Best parameters for {model_name}: {best_params}")
        logger.info(f"Best CV score for {model_name}: {best_score:.4f}")

        # Train final model with best parameters
        best_models[model_name] = best_estimator.fit(X_train, y_train)

        # Get predictions
        logger.info(f"Generating predictions for {model_name}")
        y_pred = best_models[model_name].predict(X_test)
        y_scores = np.atleast_1d(best_models[model_name].predict_proba(X_test)[:, 1])

        # Calculate metrics
        logger.info(f"Calculating metrics for {model_name}")
        
        # Calculate precision-recall curve and precision at specific recall levels
        precision, recall, _ = precision_recall_curve(y_test, y_scores)
        
        # Calculate precision at specific recall levels
        def precision_at_recall(precision_vals, recall_vals, target_recall):
            """Calculate precision at a specific recall level."""
            # Find the index where recall is closest to target_recall
            # We need recall >= target_recall to ensure we meet the minimum recall requirement
            valid_indices = np.where(recall_vals >= target_recall)[0]
            if len(valid_indices) == 0:
                return 0.0  # No point meets the required recall
            # Take the first valid index (highest precision at or above target recall)
            idx = valid_indices[0]
            return precision_vals[idx]
        
        # Calculate recall at specific precision levels
        def recall_at_precision(precision_vals, recall_vals, target_precision):
            """Calculate recall at a specific precision level."""
            # Find the index where precision is closest to target_precision
            # We need precision >= target_precision to ensure we meet the minimum precision requirement
            valid_indices = np.where(precision_vals >= target_precision)[0]
            if len(valid_indices) == 0:
                return 0.0  # No point meets the required precision
            # Take the first valid index (highest recall at or above target precision)
            # because precision-recall curve is ordered from high recall to low recall
            idx = valid_indices[0]
            return recall_vals[idx]
        
        # Calculate recall at comprehensive precision levels
        precision_levels = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 99, 99.9, 99.99]
        recall_at_precision_metrics = {}
        
        for precision_level in precision_levels:
            precision_decimal = precision_level / 100.0
            recall_value = recall_at_precision(precision, recall, precision_decimal)
            if precision_level in [99.9, 99.99]:
                # Handle decimal cases for naming
                key_name = f"recall_at_{str(precision_level).replace('.', '')}_precision"
            else:
                key_name = f"recall_at_{int(precision_level)}_precision"
            recall_at_precision_metrics[key_name] = float(recall_value)
        
        # Add classification report metrics
        class_report = classification_report(y_test, y_pred, output_dict=True)
        metrics_dict[model_name] = {
            'classification_report': class_report,
            # 'roc_auc': float(roc_auc_score(y_test, y_scores)),
            'avg_f1': float(average_f1_score(y_test, y_scores)),
            'f1': float(f1_score(y_test, y_pred)),
            'mcc': float(matthews_corrcoef(y_test, y_pred)),
            'reduction_recall_auc': float(reduction_recall_auc_score(best_models[model_name], X_test, y_test)),
            **recall_at_precision_metrics
        }

        # Log metrics to wandb
        if isinstance(class_report, dict):
            for class_label, class_metrics in class_report.items():
                if isinstance(class_metrics, dict):
                    for metric_name, value in class_metrics.items():
                        wandb.log({f"classification_report/{class_label}/{metric_name}": float(value)})
                else:
                    wandb.log({f"classification_report/{class_label}": float(class_metrics)})
        else:
            logger.warning(f"Classification report is not a dictionary: {type(class_report)}")

        # Calculate ROC curve and metrics
        fpr, tpr, _ = roc_curve(y_test, y_scores)
        roc_auc = auc(fpr, tpr)
        wandb.log({"roc_auc": float(roc_auc)})

        # Calculate precision-recall curve and metrics
        avg_f1 = average_f1_score(y_test, y_scores)
        wandb.log({"avg_f1": float(avg_f1)})
        
        # Log recall at precision metrics to wandb
        wandb.log(recall_at_precision_metrics)

        # Calculate F1 score
        wandb.log({"f1": float(f1_score(y_test, y_pred))})

        # Calculate Matthews Correlation Coefficient
        wandb.log({"mcc": float(matthews_corrcoef(y_test, y_pred))})

        # Calculate reduction-recall AUC
        reduction_auc = reduction_recall_auc_score(best_models[model_name], X_test, y_test)
        wandb.log({"reduction_recall_auc": float(reduction_auc)})

        # Feature Importance (if applicable)
        if hasattr(best_models[model_name].named_steps['model'], 'feature_importances_'):
            logger.info(f"Calculating feature importances for {model_name}")
            importances = best_models[model_name].named_steps['model'].feature_importances_
            feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': importances
            }).sort_values('importance', ascending=False)

            # Log feature importance plot
            wandb.log({
                "feature_importance": wandb.plot.bar(
                    wandb.Table(
                        data=feature_importance.head(15).values.tolist(),
                        columns=["feature", "importance"]
                    ),
                    "feature",
                    "importance",
                    title=f"{model_name} Top 15 Feature Importances"
                )
            })

            # Save feature importances to CSV
            logger.info(f"Saving feature importances for {model_name}")
            feature_importance.to_csv(model_dir / f'{model_name}_feature_importances.csv')
            wandb.save(str(model_dir / f'{model_name}_feature_importances.csv'))

        # Save model
        model_path = model_dir / f'{model_name}_best_model.joblib'
        joblib.dump(best_models[model_name], model_path)
        wandb.save(str(model_path))
        logger.info(f"Saved {model_name} model to {model_path}")

        # Save predictions to file (both train and test)
        preds_train = X_train.copy()
        preds_train["malicious"] = y_train
        preds_train["y_pred"] = best_models[model_name].predict(X_train)
        preds_train["y_prob"] = best_models[model_name].predict_proba(X_train)[:, 1]
        preds_train["split"] = "train"
        preds_train["repo_name"] = X_dropped_cols.loc[X_train.index]["repo_name"]

        preds_test = X_test.copy()
        preds_test["malicious"] = y_test
        preds_test["y_pred"] = y_pred
        preds_test["y_prob"] = y_scores
        preds_test["split"] = "test"
        preds_test["repo_name"] = X_dropped_cols.loc[X_test.index]["repo_name"]

        preds_df = pd.concat([preds_train, preds_test], ignore_index=True)
        preds_file = model_dir / f'preds_{dataset_name if dataset_name else "default"}.json'
        preds_df.to_json(preds_file, orient="records", lines=True)
        


    # Save metrics and dataset composition to JSON
    metrics_file = model_dir / 'model_metrics.json'
    metrics_data = {
        **metrics_dict,
        'dataset': {
            "train": {
                "num_samples": int(len(X_train)),
                "num_malicious": int(y_train.sum()),
                "num_benign": int(len(y_train) - y_train.sum())
            },
            "test": {
                "num_samples": int(len(X_test)),
                "num_malicious": int(y_test.sum()),
                "num_benign": int(len(y_test) - y_test.sum())
            },
        }
    }
    with open(metrics_file, 'w') as f:
        json.dump(metrics_data, f, indent=2)
    logger.info(f"Saved metrics and dataset composition to {metrics_file}")


    # Finish wandb run
    wandb.finish()

    return best_models 