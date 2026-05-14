"""CLI entry point for running mAIstro with toggleable SLM enhancements."""

from __future__ import annotations

import argparse
from typing import Any, Dict

from integrated_system.master_router_agent import MasterRouterAgent
from integrated_system.optimized_code_agent import OptimizedSLMAgent
from integrated_system.week2_agent import MockLLM
from mAIstro_tools import (
    ExploratoryDataAnalysisTool,
    FeatureImportanceAnalysisTool,
    NNUNetInferenceTool,
    NNUNetTrainingTool,
    PyCaretClassificationTool,
    PyCaretInferenceTool,
    PyCaretRegressionInferenceTool,
    PyCaretRegressionTool,
    PyRadiomicsFeatureExtractionTool,
    PyTorchInceptionV3InferenceTool,
    PyTorchInceptionV3TrainingTool,
    PyTorchResNetInferenceTool,
    PyTorchResNetTrainingTool,
    PyTorchVGG16InferenceTool,
    PyTorchVGG16TrainingTool,
    TotalSegmentatorTool,
)

from slm_enhancements.agent_patcher import EnhancedRouterWrapper, patch_agent_with_enhancements
from slm_enhancements.artifact_store import ArtifactStore
from slm_enhancements.constrained_decoding import ConstrainedDecoder
from slm_enhancements.context_manager import ContextWindowManager
from slm_enhancements.model_registry import MODEL_REGISTRY, select_model_for_hardware
from slm_enhancements.preset_manager import apply_presets
from slm_enhancements.quantization_setup import load_awq_model
from slm_enhancements.self_refine import SelfRefineModule
from slm_enhancements.tool_rag import ToolDocumentationRAG
from slm_enhancements.tool_wrapper import apply_artifact_wrapping


class TransformersChatAdapter:
    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = getattr(model, "name_or_path", "hf-local-model")

    def infer(self, prompt: str, system_prompt: str | None = None, max_tokens: int = 512) -> str:
        import torch

        combined = f"{system_prompt or ''}\n\n{prompt}".strip()
        inputs = self.tokenizer(combined, return_tensors="pt")
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)


def _build_model(args) -> Any:
    if args.mock:
        return MockLLM()
    if args.use_awq:
        model_name = MODEL_REGISTRY[args.model].get("awq_name")
        if not model_name:
            raise ValueError(f"No AWQ model is registered for {args.model}.")
        model, tokenizer = load_awq_model(model_name)
        return TransformersChatAdapter(model, tokenizer)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = MODEL_REGISTRY[args.model]["hf_name"]
        hf_model = AutoModelForCausalLM.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return TransformersChatAdapter(hf_model, tokenizer)
    except Exception:
        return MockLLM()


def _build_base_agents(model: Any) -> Dict[str, Any]:
    radiomic_agent = OptimizedSLMAgent(
        tools=[PyRadiomicsFeatureExtractionTool()],
        model=model,
        name="radiomic_extraction_agent",
        description="Extracts radiomic features from medical images and saves them as CSV files",
        max_steps=5,
    )
    eda_agent = OptimizedSLMAgent(
        tools=[ExploratoryDataAnalysisTool()],
        model=model,
        name="eda_agent",
        description="Performs comprehensive exploratory data analysis",
        max_steps=5,
    )
    feature_selection_agent = OptimizedSLMAgent(
        tools=[FeatureImportanceAnalysisTool()],
        model=model,
        name="feature_importance_agent",
        description="Performs feature importance analysis and exports the most important features to CSV files",
        max_steps=5,
    )
    nnunet_agent = OptimizedSLMAgent(
        tools=[NNUNetTrainingTool(), NNUNetInferenceTool()],
        model=model,
        name="nnunet_agent",
        description="Uses the nnUNet framework for training and inference of medical image segmentation models",
        max_steps=5,
    )
    totalsegmentator_agent = OptimizedSLMAgent(
        tools=[TotalSegmentatorTool()],
        model=model,
        name="totalsegmentator_agent",
        description="Utilizes the TotalSegmentator framework to segment organs and tissues in medical imaging data",
        max_steps=5,
    )
    pycaret_classification_agent = OptimizedSLMAgent(
        tools=[PyCaretClassificationTool(), PyCaretInferenceTool()],
        model=model,
        name="pycaret_classification_agent",
        description="Builds and deploys classification models using the PyCaret framework on tabular data inputs",
        max_steps=5,
    )
    pycaret_regression_agent = OptimizedSLMAgent(
        tools=[PyCaretRegressionTool(), PyCaretRegressionInferenceTool()],
        model=model,
        name="pycaret_regression_agent",
        description="Builds and deploys regression models using the PyCaret framework on tabular data inputs",
        max_steps=5,
    )
    image_classification_agent = OptimizedSLMAgent(
        tools=[
            PyTorchResNetTrainingTool(),
            PyTorchResNetInferenceTool(),
            PyTorchInceptionV3TrainingTool(),
            PyTorchInceptionV3InferenceTool(),
            PyTorchVGG16TrainingTool(),
            PyTorchVGG16InferenceTool(),
        ],
        model=model,
        name="image_classification_agent",
        description="Builds and deploys ResNet, InceptionV3, and VGG16 image classification models",
        max_steps=5,
    )

    managed = {
        radiomic_agent.name: radiomic_agent,
        eda_agent.name: eda_agent,
        feature_selection_agent.name: feature_selection_agent,
        nnunet_agent.name: nnunet_agent,
        totalsegmentator_agent.name: totalsegmentator_agent,
        pycaret_classification_agent.name: pycaret_classification_agent,
        pycaret_regression_agent.name: pycaret_regression_agent,
        image_classification_agent.name: image_classification_agent,
    }
    master_agent = MasterRouterAgent(
        tools=[],
        managed_agents=list(managed.values()),
        model=model,
        name="mAIstro",
        max_steps=15,
    )
    managed["mAIstro"] = master_agent
    return managed


def build_enhanced_agent(args):
    model = _build_model(args)
    agents = _build_base_agents(model)
    store = ArtifactStore(base_dir=args.artifact_dir) if args.enable_artifact_store else None
    rag = ToolDocumentationRAG() if args.enable_rag else None
    refiner = SelfRefineModule(model) if args.enable_self_refine else None
    context_manager = ContextWindowManager(model_max_tokens=args.context_length, artifact_store=store) if args.enable_context_manager else None
    decoder = None
    if args.enable_constrained_decoding:
        decoder = ConstrainedDecoder(
            backend=args.decoding_backend,
            model=getattr(model, "model", None),
            tokenizer=getattr(model, "tokenizer", None),
            generator_fn=lambda prompt, tool_schema=None: model.infer(prompt),
        )

    wrapped_agents = {}
    for name, agent in agents.items():
        if name == "mAIstro":
            continue
        if args.enable_presets:
            apply_presets(agent)
        if store:
            apply_artifact_wrapping(agent, store)
        wrapped_agents[name] = patch_agent_with_enhancements(
            agent,
            constrained_decoder=decoder,
            context_manager=context_manager,
            rag=rag,
            refiner=refiner,
            dry_run=args.dry_run,
        )

    router = EnhancedRouterWrapper(
        agents["mAIstro"],
        managed_agents=wrapped_agents,
        constrained_decoder=decoder,
        context_manager=context_manager,
    )
    return router


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mAIstro with SLM enhancements")
    parser.add_argument("--model", default="auto", choices=list(MODEL_REGISTRY.keys()) + ["auto"])
    parser.add_argument("--use-awq", action="store_true")
    parser.add_argument("--enable-constrained-decoding", action="store_true")
    parser.add_argument("--enable-artifact-store", action="store_true")
    parser.add_argument("--enable-context-manager", action="store_true")
    parser.add_argument("--enable-rag", action="store_true")
    parser.add_argument("--enable-self-refine", action="store_true")
    parser.add_argument("--enable-presets", action="store_true")
    parser.add_argument("--enable-all", action="store_true")
    parser.add_argument("--decoding-backend", default="none", choices=["none", "outlines", "schema"])
    parser.add_argument("--artifact-dir", default="slm_artifacts")
    parser.add_argument("--context-length", type=int, default=32768)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only verify routing/decoding; do not execute tools.")
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()

    if args.model == "auto":
        args.model = select_model_for_hardware()
    if args.enable_all:
        args.use_awq = True
        args.enable_constrained_decoding = True
        args.enable_artifact_store = True
        args.enable_context_manager = True
        args.enable_rag = True
        args.enable_self_refine = True
        args.enable_presets = True

    agent = build_enhanced_agent(args)
    print(agent.run(args.prompt))


if __name__ == "__main__":
    main()
