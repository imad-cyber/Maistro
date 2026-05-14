# PyRadiomicsFeatureExtractionTool

Purpose: extract radiomic features from image and mask directories.

Required arguments:
- `image_dir`
- `mask_dir`
- `output_dir`

Common optional arguments:
- `image_types`
- `feature_classes`
- `specific_features`
- `mask_labels`
- `n_workers`

Usage notes:
- `image_dir` and `mask_dir` should contain aligned cases.
- Prefer low worker counts on edge hardware.
