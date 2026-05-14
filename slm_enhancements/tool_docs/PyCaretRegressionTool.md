# PyCaretRegressionTool

Purpose: train tabular regression models with PyCaret.

Required arguments:
- `input_path`
- `output_dir`
- `target_column`

Common optional arguments:
- `experiment_name`
- `fold`
- `n_iter`
- `include`
- `exclude`
- `gpu`

Usage notes:
- Use conservative presets on edge devices to avoid OOM during AutoML search.
