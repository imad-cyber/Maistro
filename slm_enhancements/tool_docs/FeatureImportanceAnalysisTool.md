# FeatureImportanceAnalysisTool

Purpose: estimate feature importance for classification or regression tabular tasks.

Required arguments:
- `input_path`
- `output_dir`
- `target_column`

Common optional arguments:
- `task_type`
- `method`
- `n_features_to_select`

Usage notes:
- Use after EDA when the target column is already known.
- Save selected features and importance plots to `output_dir`.
