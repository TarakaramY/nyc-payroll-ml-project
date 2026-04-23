"""NYC Payroll multi-task ML pipeline.

Submodules
----------
config
    Centralized paths, feature lists, and hyperparameter grids.
utils
    Logging, seeding, directory management, timing helpers.
data_loader
    CSV loading, stratified splits, sliding window sequence construction.
preprocessing
    Raw -> 29-feature matrix transformations (dollar parsing, tenure,
    annualized salary, log transforms, one-hot encoding, aggregates).
models
    Tree-based pipeline factory, Temporal LSTM, and Wide&Deep + MMoE nets.
train
    End-to-end training orchestrators for each model family.
evaluate
    Metrics, confusion matrix plots, SHAP explainability.

Entry point
-----------
    $ python -m src.main --help
"""

__all__ = [
    "config",
    "utils",
    "data_loader",
    "preprocessing",
    "models",
    "train",
    "evaluate",
]
