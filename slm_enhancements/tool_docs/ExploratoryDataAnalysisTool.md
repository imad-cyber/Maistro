# ExploratoryDataAnalysisTool

Purpose: run exploratory data analysis on CSV or Excel files and save reports.

Required arguments:
- `input_path`
- `output_dir`

Common optional arguments:
- `target_column`
- `sheet_name`
- `correlation_method`
- `sample_size`

Usage notes:
- Prefer absolute paths.
- The tool writes charts and summary files to `output_dir`.
- Keep downstream context short by passing the artifact path instead of raw tables.
