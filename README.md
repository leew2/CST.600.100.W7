# Advanced Algorithms — Week 7 Code

This repository contains a small ML pipeline used in the Week 7 assignment: data loading, preprocessing, model training, and evaluation using scikit-learn.

Project layout (important files under `src/`):

- `src/data_load.py` - data loading utilities
- `src/preprocess.py` - preprocessing pipeline (remove outliers, normalize, encode labels, split data)
- `src/model.py` - model factories and `model_handler` to train and evaluate models
- `src/evaluate.py` - evaluation helpers that compute accuracy, precision, recall, F1 and confusion matrix
- `src/main.py` - project entrypoint (if present)

Dependencies

This project uses Python 3.8+ and the packages listed in `requirements.txt`. Install them in a virtual environment before running the code:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

How to run

From the repository root (the folder containing `src/`) you can run either the main script or import modules interactively. Example:

```powershell
# Activate virtualenv first
python -m src.main
```

Notes and caveats

- The code currently assumes a binary classification problem when printing confusion-matrix cells (TP/FP/FN/TN). If you use multi-class labels, `evaluate.py` will still compute weighted precision/recall/F1 but the confusion-matrix print formatting should be updated.
