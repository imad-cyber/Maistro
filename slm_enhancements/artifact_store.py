"""Disk-backed artifact store for large tool outputs."""

from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict
from uuid import uuid4


class ArtifactStore:
    def __init__(self, base_dir: str = "slm_artifacts") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.base_dir / "registry.json"
        self.registry: Dict[str, Dict[str, Any]] = {}
        if self.registry_path.exists():
            try:
                self.registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
            except Exception:
                self.registry = {}

    def save(self, tool_name: str, data: Any, summary: str | None = None) -> Dict[str, Any]:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        artifact_id = f"{tool_name}_{timestamp}_{uuid4().hex[:8]}"
        file_path = self._serialize(artifact_id, data)
        summary_text = summary or self._auto_summarize(tool_name, data, file_path)
        metadata = {
            "artifact_id": artifact_id,
            "tool": tool_name,
            "path": str(file_path),
            "summary": summary_text,
            "created_at": timestamp,
        }
        self.registry[artifact_id] = metadata
        self._persist_registry()
        return {
            "status": "success",
            "artifact_id": artifact_id,
            "result_path": str(file_path),
            "summary": summary_text,
        }

    def _serialize(self, artifact_id: str, data: Any) -> Path:
        if hasattr(data, "to_csv") and hasattr(data, "shape"):
            file_path = self.base_dir / f"{artifact_id}.csv"
            data.to_csv(file_path, index=False)
            return file_path
        if isinstance(data, (dict, list)):
            file_path = self.base_dir / f"{artifact_id}.json"
            file_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
            return file_path
        if isinstance(data, str):
            file_path = self.base_dir / f"{artifact_id}.txt"
            file_path.write_text(data, encoding="utf-8")
            return file_path
        file_path = self.base_dir / f"{artifact_id}.pkl"
        with file_path.open("wb") as handle:
            pickle.dump(data, handle)
        return file_path

    def _auto_summarize(self, tool_name: str, data: Any, file_path: Path) -> str:
        if hasattr(data, "shape"):
            rows, cols = data.shape
            return f"{tool_name} completed. Output size: {rows} rows x {cols} columns. Saved to {file_path}."
        if isinstance(data, dict):
            keys = list(data.keys())[:5]
            return f"{tool_name} completed. Output keys: {keys}. Saved to {file_path}."
        if isinstance(data, list):
            return f"{tool_name} completed. Output list length: {len(data)}. Saved to {file_path}."
        if isinstance(data, str):
            return f"{tool_name} completed. Text output with about {len(data.split())} words. Saved to {file_path}."
        return f"{tool_name} completed. Output saved to {file_path}."

    def load(self, artifact_id: str) -> Any:
        metadata = self.registry.get(artifact_id)
        if not metadata:
            raise KeyError(f"Artifact {artifact_id} not found.")
        path = Path(metadata["path"])
        if path.suffix == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        if path.suffix == ".txt":
            return path.read_text(encoding="utf-8")
        if path.suffix == ".pkl":
            with path.open("rb") as handle:
                return pickle.load(handle)
        if path.suffix == ".csv":
            import pandas as pd

            return pd.read_csv(path)
        raise ValueError(f"Unsupported artifact type: {path.suffix}")

    def _persist_registry(self) -> None:
        self.registry_path.write_text(json.dumps(self.registry, indent=2, default=str), encoding="utf-8")
