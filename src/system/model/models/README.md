# Model Architectures

This directory contains the neural model classes used by OctoWatch training,
evaluation, and representation-learning workflows.

| File | Purpose |
| --- | --- |
| `README.md` | This directory guide. |
| `__init__.py` | Marks `model.models` as a Python package. |
| `ClassificationModel.py` | Baseline classifier head around a Transformer encoder. |
| `ContrastiveModel.py` | Contrastive representation model and contrastive-loss helpers. |
| `GNNModel.py` | Heterogeneous GraphSAGE implementation for user-repository graph features. |
| `MultiModalModel.py` | Main multimodal model for NLP, graph, and statistical feature fusion. |
| `MultiModalModelFileContents.py` | Multimodal model variant that includes file-content features. |
| `MultiModalContrastiveClassifier.py` | Multimodal classifier with contrastive pretraining/fine-tuning support. |
