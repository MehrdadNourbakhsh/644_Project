"""
Utility functions for transformer model caching and management.
"""

import torch
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
import json
from model.models.ContrastiveModel import ContrastiveModel
from model.models.ClassificationModel import ClassificationModel
from model.models.MultiModalModel import MultiModalModel
from model.models.MultiModalModelFileContents import MultiModalModelFileContents
from model.models.MultiModalContrastiveClassifier import MultiModalContrastiveClassifier

def get_tokenizer(model, model_name='answerdotai/ModernBERT-base'):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Register as special (atomic) tokens so they each get a single id + embedding
    # specials = {"additional_special_tokens": ["[USER]", "[REPO]"]}
    # num_added = tokenizer.add_special_tokens(specials)

    # # Resize model embeddings if we added anything
    # if num_added > 0:
    #     # Handle different model types
    #     if isinstance(model, MultiModalModel):
    #         # For MultiModalModel, resize the nlp_encoder embeddings
    #         if hasattr(model, 'nlp_encoder'):
    #             model.nlp_encoder.resize_token_embeddings(len(tokenizer))
    #         elif hasattr(model, 'nlp') and hasattr(model.nlp, 'base_model'):
    #             model.nlp.base_model.resize_token_embeddings(len(tokenizer))
    #     elif hasattr(model, 'base_model'):
    #         # Handle wrapped models (ContrastiveModel/ClassificationModel)
    #         model.base_model.resize_token_embeddings(len(tokenizer))
    #     else:
    #         # Handle base models directly
    #         model.resize_token_embeddings(len(tokenizer))
    return tokenizer


def write_cached_transformer_model(config, cache_key, class_obj, model, stat_scaler_params=None, model_name=None, file_max_length=None):
    """
    Write fine-tuned transformer model to cache.
    Saves model with metadata.
    
    Args:
        config: Configuration dictionary
        cache_key: Unique cache key for this model
        class_obj: Class object to process ('repo', 'actor', 'commit')
        model: Fine-tuned ContrastiveModel, ClassificationModel, MultiModalModel, or base encoder model to cache
        stat_scaler_params: Optional dictionary with 'mean' and 'std' for statistical feature scaling
        model_name: Optional name of the transformer model used (e.g., 'microsoft/codebert-base')
        file_max_length: Optional max length for file content tokenization
    """
    output_dir = Path(config.get('output_dir', '.'))
    cache_dir = output_dir / 'transformer_model_cache' / class_obj / cache_key
    
    if not cache_dir.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model state dict
    model_file = cache_dir / 'contrastive_model.pt'
    torch.save(model, model_file)
        
    # Save metadata about the model architecture
    if isinstance(model, ContrastiveModel):
        metadata = {
            'embedding_dim': model.projection_head[0].in_features,  # Input dim of first linear layer
            'projection_dim': model.projection_head[-1].out_features,  # Output dim of last linear layer
            'model_type': 'ContrastiveModel',
            'base_model_class': type(model.base_model).__name__
        }
        if model_name is not None:
            metadata['model_name'] = model_name
    elif isinstance(model, ClassificationModel):
        metadata = {
            'embedding_dim': model.projection_head[0].in_features,  # Input dim of first linear layer
            'projection_dim': model.projection_head[-1].out_features,  # Output dim of last linear layer
            'num_classes': model.classifier.out_features,  # Number of output classes
            'model_type': 'ClassificationModel',
            'base_model_class': type(model.base_model).__name__
        }
        if model_name is not None:
            metadata['model_name'] = model_name
    elif isinstance(model, MultiModalModel) or isinstance(model, MultiModalModelFileContents) or isinstance(model, MultiModalContrastiveClassifier):
        # Handle MultiModalModel metadata
        try:
            # Get dimensions from the model structure
            gnn_hidden = getattr(model.gnn, 'out_dim', 32)  # GNN output dimension
            statistical_dim = getattr(model, 'statistical_dim', 0)  # Statistical features dimension
            fusion_type = getattr(model, 'fusion_type', 'concat')  # Fusion type
            model_training_type = getattr(model, 'model_type', 'classification')  # Training type
            
            # Get classifier output dimension for number of classes
            if hasattr(model, 'classifier') and hasattr(model.classifier, 'out_features'):
                num_classes = model.classifier.out_features
            else:
                num_classes = 2  # Default binary classification
            
            # Try to get NLP model information
            nlp_base_model_class = 'Unknown'
            if hasattr(model, 'nlp_encoder'):
                nlp_base_model_class = type(model.nlp_encoder).__name__
            elif hasattr(model, 'nlp') and hasattr(model.nlp, 'base_model'):
                nlp_base_model_class = type(model.nlp.base_model).__name__
            
            if isinstance(model, MultiModalContrastiveClassifier):
                has_file_contents = getattr(model, 'file_enabled', False)
                file_model_name = getattr(model, 'file_model_name', None) if has_file_contents else None
                file_projection_dim = getattr(model, 'file_projection_dim', None) if has_file_contents else None
                contrastive_projection_dim = getattr(model, 'contrastive_projection_dim', 128)
                training_stage = getattr(model, 'training_stage', 'classification')
                
                metadata = {
                    'model_type': 'MultiModalContrastiveClassifier',
                    'model_training_type': 'contrastive_classifier',
                    'training_stage': training_stage,
                    'fusion_type': fusion_type,
                    'gnn_hidden': gnn_hidden,
                    'statistical_dim': statistical_dim,
                    'num_classes': num_classes,
                    'contrastive_projection_dim': contrastive_projection_dim,
                    'has_statistical_features': statistical_dim > 0,
                    'has_file_contents': has_file_contents,
                    'file_model_name': file_model_name,
                    'file_projection_dim': file_projection_dim,
                    'base_model_class': nlp_base_model_class,
                    'stat_scaler_params': stat_scaler_params
                }
                if model_name is not None:
                    metadata['model_name'] = model_name
                if file_max_length is not None:
                    metadata['file_max_length'] = file_max_length
            elif isinstance(model, MultiModalModelFileContents):
                has_file_contents = getattr(model, 'file_enabled', False)
                file_model_name = getattr(model, 'file_model_name', None)
                file_projection_dim = getattr(model, 'file_projection_dim', None)
                
                metadata = {
                    'model_type': 'MultiModalModelFileContents',
                    'model_training_type': model_training_type,
                    'fusion_type': fusion_type,
                    'gnn_hidden': gnn_hidden,
                    'statistical_dim': statistical_dim,
                    'num_classes': num_classes,
                    'has_statistical_features': statistical_dim > 0,
                    'has_file_contents': has_file_contents,
                    'file_model_name': file_model_name,
                    'file_projection_dim': file_projection_dim,
                    'base_model_class': nlp_base_model_class,
                    'stat_scaler_params': stat_scaler_params
                }
                if model_name is not None:
                    metadata['model_name'] = model_name
                if file_max_length is not None:
                    metadata['file_max_length'] = file_max_length
            else:
                metadata = {
                    'model_type': 'MultiModalModel',
                    'model_training_type': model_training_type,
                    'fusion_type': fusion_type,
                    'gnn_hidden': gnn_hidden,
                    'statistical_dim': statistical_dim,
                    'num_classes': num_classes,
                    'has_statistical_features': statistical_dim > 0,
                    'base_model_class': nlp_base_model_class,
                    'stat_scaler_params': stat_scaler_params
                }
                if model_name is not None:
                    metadata['model_name'] = model_name
                if file_max_length is not None:
                    metadata['file_max_length'] = file_max_length
        except Exception as e:
            # If we can't determine the model structure, save basic info
            metadata = {
                'model_type': 'MultiModalModel',
                'base_model_class': type(model).__name__,
                'error': f"Could not determine model structure: {str(e)}"
            }
    else:
        # Handle base encoder models (e.g., RoBERTa, BERT) used in MLM pretraining
        try:
            # Try to get embedding dimension from the model
            if hasattr(model, 'config'):
                embedding_dim = model.config.hidden_size
            elif hasattr(model, 'embeddings') and hasattr(model.embeddings, 'word_embeddings'):
                embedding_dim = model.embeddings.word_embeddings.embedding_dim
            else:
                # Fallback: try to infer from first parameter
                embedding_dim = next(model.parameters()).size(-1) if list(model.parameters()) else 768
            
            metadata = {
                'embedding_dim': embedding_dim,
                'projection_dim': embedding_dim,  # Base models output same dimension
                'model_type': 'BaseEncoder',
                'base_model_class': type(model).__name__,
                'is_base_encoder': True
            }
            if model_name is not None:
                metadata['model_name'] = model_name
        except Exception as e:
            # If we can't determine the model structure, save basic info
            metadata = {
                'model_type': 'Unknown',
                'base_model_class': type(model).__name__,
                'error': f"Could not determine model structure: {str(e)}"
            }
    
    metadata_file = cache_dir / 'metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    return model


def load_cached_transformer_model(config, cache_key, class_obj, model_name='answerdotai/ModernBERT-base'):
    """
    Load cached fine-tuned transformer model from disk.
    
    This function replaces the old get_cached_transformer_model function.
    
    Args:
        config: Configuration dictionary
        cache_key: Unique cache key for this model
        class_obj: Class object to process ('repo', 'actor', 'commit')
        model_name: Name of the transformer model (optional, for compatibility)
    
    Returns:
        Tuple of (model, metadata) or (None, None) if not found
        - model: Fine-tuned ContrastiveModel, ClassificationModel, MultiModalModel, or base encoder model
        - metadata: Dictionary with model metadata from metadata.json
    """
    output_dir = Path(config.get('output_dir', './output'))
    cache_dir = output_dir / 'transformer_model_cache' / class_obj / cache_key
    
    model_file = cache_dir / 'contrastive_model.pt'
    metadata_file = cache_dir / 'metadata.json'
    
    try:
        # Check if all required files exist
        if not model_file.exists():
            print(f"Model file not found at: {model_file}")
            return None, None
        
        if not metadata_file.exists():
            print(f"Metadata file not found at: {metadata_file}")
            return None, None
        
        print(f"Loading cached model from {cache_dir}")
        
        # Load metadata
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        # Load model (use map_location='cpu' for compatibility and memory efficiency)
        model = torch.load(model_file, map_location='cpu', weights_only=False)
        print(f"Successfully loaded model from: {model_file}")
        
        # # Check if model has GNN component (graph-based models)
        # has_gnn = hasattr(model, 'gnn')
        
        # # Compile model for faster inference (can be disabled via config)
        # # Skip compilation for graph-based models as NeighborLoader produces variable-sized
        # # batches that trigger excessive recompilation, negating performance benefits
        # compile_model = config.get('transformer', {}).get('compile_model', True)
        # if compile_model and not has_gnn:
        #     try:
        #         model = torch.compile(model)
        #         print("Model compiled for faster inference")
        #     except Exception as e:
        #         print(f"Warning: Failed to compile model: {e}. Continuing without compilation.")
        # elif compile_model and has_gnn:
        #     print("Skipping model compilation: Graph-based models with variable-sized batches "
        #           "trigger excessive recompilation. Set compile_model=False in config to suppress this message.")
        # elif not compile_model:
        #     print("Model compilation disabled via config (compile_model=False)")
        
        return model, metadata
        
    except Exception as e:
        print(f"Error loading cached model from {cache_dir}: {e}")
        return None, None
