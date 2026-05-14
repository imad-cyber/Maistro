"""Lightweight tool-documentation retrieval for mAIstro tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple


AGENT_TO_TOOL_MAP = {
    "radiomic_extraction_agent": "PyRadiomicsFeatureExtractionTool",
    "eda_agent": "ExploratoryDataAnalysisTool",
    "feature_importance_agent": "FeatureImportanceAnalysisTool",
    "nnunet_agent": "NNUNetTrainingTool",
    "totalsegmentator_agent": "TotalSegmentatorTool",
    "pycaret_classification_agent": "PyCaretClassificationTool",
    "pycaret_regression_agent": "PyCaretRegressionTool",
    "image_classification_agent": "PyTorchResNetTrainingTool",
}


class ToolDocumentationRAG:
    def __init__(self, docs_dir: str = "slm_enhancements/tool_docs") -> None:
        self.docs_dir = Path(docs_dir)
        self.chunks: List[Dict[str, Any]] = []
        self.embedder = None
        self.collection = None
        self._build_index()

    def _build_index(self) -> None:
        if not self.docs_dir.exists():
            return
        try:
            from sentence_transformers import SentenceTransformer
            import chromadb

            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            self.collection = chromadb.Client().create_collection("tool_docs")
        except Exception:
            self.embedder = None
            self.collection = None

        for path in sorted(self.docs_dir.glob("*.md")):
            tool_name = path.stem
            content = path.read_text(encoding="utf-8")
            for index, chunk in enumerate(self._chunk_text(content)):
                record = {"tool": tool_name, "chunk_id": index, "text": chunk}
                self.chunks.append(record)
                if self.collection is not None:
                    self.collection.add(
                        documents=[chunk],
                        metadatas=[{"tool": tool_name, "chunk_id": index}],
                        ids=[f"{tool_name}_{index}"],
                    )

    def _chunk_text(self, text: str, chunk_size: int = 220) -> List[str]:
        words = text.split()
        return [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]

    def retrieve(self, query: str, tool_name: str | None = None, n_results: int = 3) -> str:
        if self.collection is not None:
            where = {"tool": tool_name} if tool_name else None
            try:
                results = self.collection.query(query_texts=[query], n_results=n_results, where=where)
                return "\n\n---\n\n".join(results["documents"][0])
            except Exception:
                pass

        ranked: List[Tuple[int, str]] = []
        query_terms = set(query.lower().split())
        for chunk in self.chunks:
            if tool_name and chunk["tool"] != tool_name:
                continue
            overlap = len(query_terms.intersection(set(chunk["text"].lower().split())))
            if overlap:
                ranked.append((overlap, chunk["text"]))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return "\n\n---\n\n".join(text for _, text in ranked[:n_results])

    def build_augmented_context(self, agent_name: str, task_description: str) -> str:
        tool_name = AGENT_TO_TOOL_MAP.get(agent_name)
        docs = self.retrieve(task_description, tool_name=tool_name)
        if not docs:
            return ""
        return f"Relevant tool documentation:\n{docs}\n"
