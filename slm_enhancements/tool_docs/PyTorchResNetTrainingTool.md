# PyTorchResNetTrainingTool

Purpose: train image classification models with a ResNet backbone.

Required arguments:
- `data_dir`
- `output_dir`
- `num_classes`

Common optional arguments:
- `model_type`
- `num_epochs`
- `batch_size`
- `learning_rate`

Usage notes:
- Prefer lower batch sizes on limited VRAM.
- Save checkpoints, metrics, and configs to `output_dir`.
