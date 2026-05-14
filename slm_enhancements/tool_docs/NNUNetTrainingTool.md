# NNUNetTrainingTool

Purpose: train nnU-Net segmentation models.

Required arguments:
- `dataset_id`

Common optional arguments:
- `configuration`
- `fold`
- `trainer`
- `plans_identifier`
- `num_epochs`

Usage notes:
- On edge hardware, prefer preset-based calls that resolve to `3d_lowres` or `2d`.
- Avoid exposing all low-level parameters to small models.
- Keep logs outside the prompt and refer to artifacts instead.
