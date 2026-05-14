# PyCaretClassificationTool

Purpose: train tabular classification models with PyCaret.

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
- Presets can cap the search space on low-resource hardware.
- Save models and metrics to `output_dir`.
