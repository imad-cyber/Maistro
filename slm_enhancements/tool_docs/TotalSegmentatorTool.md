# TotalSegmentatorTool

Purpose: segment organs and tissues from CT or MR input.

Required arguments:
- `input_path`
- `output_dir`

Common optional arguments:
- `task`
- `fast`
- `fastest`
- `device`
- `ml`

Usage notes:
- Edge hardware should prefer `fast=True` and CPU fallback when VRAM is limited.
- Use focused tasks when possible to reduce compute.
