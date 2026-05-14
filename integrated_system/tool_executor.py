"""Tool Executor - Simulates tool execution with realistic mock outputs."""

import json
import csv
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
import random


class ToolExecutor:
    """
    Executes tools with extracted parameters and returns realistic mock outputs.
    In Week 2, this simulates tool execution. In Week 3+, can integrate real tools.
    """
    
    def __init__(self):
        self.execution_count = 0
        self.execution_log = []
        self._last_normalized_params = {}
    
    def execute(self, tool_name: str, parameters: Dict[str, Any]) -> Dict:
        """
        Execute tool simulation with given parameters.
        
        Args:
            tool_name: Name of tool (radiomics, eda, classification, nnunet)
            parameters: Extracted parameters dict
            
        Returns:
            Execution result dict with success status, output, and metadata
        """
        self.execution_count += 1
        
        # Normalize parameters
        normalized_params = self._normalize_parameters(tool_name, parameters)
        
        if tool_name == "radiomics":
            result = self._execute_radiomics(normalized_params)
        elif tool_name == "eda":
            result = self._execute_eda(normalized_params)
        elif tool_name == "classification":
            result = self._execute_classification(normalized_params)
        elif tool_name == "nnunet":
            result = self._execute_nnunet(normalized_params)
        elif tool_name == "regression_training":
            result = self._execute_regression_training(normalized_params)
        elif tool_name == "regression_inference":
            result = self._execute_regression_inference(normalized_params)
        else:
            result = {"success": False, "error": f"Unknown tool: {tool_name}"}
        
        # Add execution metadata
        result["tool"] = tool_name
        result["execution_id"] = self.execution_count
        result["timestamp"] = datetime.now().isoformat()
        
        self.execution_log.append(result)
        
        return result
    
    def _execute_radiomics(self, params: Dict) -> Dict:
        """
        Simulate radiomics feature extraction.
        Expects: image_dir, mask_dir, output_dir, [n_workers]
        """
        try:
            image_dir = params.get("image_dir", "")
            mask_dir = params.get("mask_dir", "")
            output_dir = params.get("output_dir", "")
            n_workers = params.get("n_workers", 1)
            
            if not all([image_dir, mask_dir, output_dir]):
                return {"success": False, "error": "Missing required parameters"}
            
            # Mock feature extraction
            features = self._generate_radiomics_features()
            
            return {
                "success": True,
                "parameters_used": params,
                "features_extracted": len(features),
                "sample_features": dict(list(features.items())[:5]),  # Show first 5
                "n_images_processed": random.randint(15, 45),
                "extraction_time_seconds": round(random.uniform(2.5, 8.5), 2),
                "output_format": "CSV with radiomics features",
                "cache_path": f"{output_dir}/radiomics_features.csv"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _execute_eda(self, params: Dict) -> Dict:
        """
        Simulate exploratory data analysis.
        Expects: csv_file, output_dir, [test_size, n_workers]
        """
        try:
            csv_file = params.get("csv_file", "")
            output_dir = params.get("output_dir", "")
            test_size = params.get("test_size", 0.2)
            
            if not all([csv_file, output_dir]):
                return {"success": False, "error": "Missing required parameters"}
            
            # Mock analysis
            statistics = self._generate_eda_statistics()
            
            return {
                "success": True,
                "parameters_used": params,
                "rows_analyzed": random.randint(500, 5000),
                "columns_analyzed": random.randint(10, 50),
                "missing_values_detected": random.randint(0, 20),
                "statistical_summary": statistics,
                "test_set_size": f"{test_size*100:.0f}%",
                "visualizations_generated": random.randint(5, 12),
                "output_format": "HTML report + CSV statistics",
                "cache_path": f"{output_dir}/eda_report.html"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _execute_classification(self, params: Dict) -> Dict:
        """
        Simulate image classification.
        Expects: image_dir, output_dir, [model_type, batch_size]
        """
        try:
            image_dir = params.get("image_dir", "")
            output_dir = params.get("output_dir", "")
            model_type = params.get("model_type", "ResNet50")
            batch_size = params.get("batch_size", 32)
            
            if not all([image_dir, output_dir]):
                return {"success": False, "error": "Missing required parameters"}
            
            # Mock classification
            metrics = self._generate_classification_metrics()
            
            return {
                "success": True,
                "parameters_used": params,
                "images_classified": random.randint(100, 500),
                "model_used": model_type,
                "batch_size": batch_size,
                "accuracy": round(random.uniform(0.75, 0.98), 4),
                "precision": round(random.uniform(0.75, 0.98), 4),
                "recall": round(random.uniform(0.75, 0.98), 4),
                "f1_score": round(random.uniform(0.75, 0.98), 4),
                "inference_time_per_image_ms": round(random.uniform(10, 100), 2),
                "output_format": "JSON predictions + confidence scores",
                "cache_path": f"{output_dir}/classification_results.json"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _execute_nnunet(self, params: Dict) -> Dict:
        """
        Simulate nnUNet segmentation.
        Expects: input_dir, output_dir, [task_id, trainer_class]
        """
        try:
            input_dir = params.get("input_dir", "")
            output_dir = params.get("output_dir", "")
            task_id = params.get("task_id", 999)
            
            if not all([input_dir, output_dir]):
                return {"success": False, "error": "Missing required parameters"}
            
            # Mock segmentation
            metrics = self._generate_nnunet_metrics()
            
            return {
                "success": True,
                "parameters_used": params,
                "volumes_segmented": random.randint(20, 100),
                "task_id": task_id,
                "dice_coefficient": round(random.uniform(0.70, 0.95), 4),
                "hausdorff_distance": round(random.uniform(1.5, 15.0), 2),
                "segmentation_time_per_volume_seconds": round(random.uniform(30, 180), 2),
                "memory_used_gb": round(random.uniform(4, 12), 2),
                "output_format": "NIfTI segmentation masks",
                "class_names": ["background", "target_organ"],
                "cache_path": f"{output_dir}/segmentations/"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _execute_regression_training(self, params: Dict) -> Dict:
        """
        Simulate regression model training.
        Expects: input_path, output_dir, target_column
        """
        try:
            input_path = params.get("input_path", "")
            output_dir = params.get("output_dir", "")
            target_column = params.get("target_column", "")
            
            if not all([input_path, output_dir, target_column]):
                return {"success": False, "error": "Missing required parameters"}
            
            return {
                "success": True,
                "parameters_used": params,
                "model_trained": "RandomForestRegressor_optimized",
                "r2_score": round(random.uniform(0.70, 0.98), 4),
                "mse": round(random.uniform(0.5, 10.0), 4),
                "mae": round(random.uniform(0.2, 5.0), 4),
                "training_time_seconds": round(random.uniform(15, 120), 2),
                "output_format": "PyCaret model (.pkl)",
                "cache_path": f"{output_dir}/best_regression_model.pkl"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _execute_regression_inference(self, params: Dict) -> Dict:
        """
        Simulate regression model inference.
        Expects: input_path, model_path, [output_dir]
        """
        try:
            input_path = params.get("input_path", "")
            model_path = params.get("model_path", "")
            output_dir = params.get("output_dir", "")
            
            if not all([input_path, model_path]):
                return {"success": False, "error": "Missing required parameters"}
            
            return {
                "success": True,
                "parameters_used": params,
                "samples_predicted": random.randint(100, 5000),
                "inference_time_seconds": round(random.uniform(0.5, 5.0), 2),
                "output_format": "CSV with predictions",
                "cache_path": f"{output_dir if output_dir else '.'}/predictions.csv"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _generate_radiomics_features(self) -> Dict[str, float]:
        """Generate mock radiomics features."""
        feature_names = [
            "shape_Volume",
            "shape_SurfaceArea",
            "glcm_Correlation",
            "glcm_Contrast",
            "glrlm_ShortRunEmphasis",
            "glszm_SmallAreaHighIntensityEmphasis",
            "ngtdm_Busyness",
            "lbp_uniformity"
        ]
        
        return {name: round(random.uniform(0.1, 100), 4) for name in feature_names}
    
    def _generate_eda_statistics(self) -> Dict:
        """Generate mock EDA statistics."""
        return {
            "mean": round(random.uniform(50, 150), 2),
            "std": round(random.uniform(10, 50), 2),
            "min": round(random.uniform(0, 30), 2),
            "max": round(random.uniform(150, 250), 2),
            "q1": round(random.uniform(40, 80), 2),
            "q3": round(random.uniform(120, 200), 2),
            "correlation_strongest": round(random.uniform(0.5, 0.95), 3),
            "outlier_percentage": round(random.uniform(0.1, 5.0), 2),
        }
    
    def _generate_classification_metrics(self) -> Dict:
        """Generate mock classification metrics."""
        return {
            "accuracy": round(random.uniform(0.75, 0.98), 4),
            "precision": round(random.uniform(0.75, 0.98), 4),
            "recall": round(random.uniform(0.75, 0.98), 4),
            "class_distribution": {f"class_{i}": random.randint(10, 100) for i in range(3)}
        }
    
    def _generate_nnunet_metrics(self) -> Dict:
        """Generate mock nnUNet metrics."""
        return {
            "dice_overall": round(random.uniform(0.70, 0.95), 4),
            "hausdorff_mean": round(random.uniform(1.5, 15.0), 2),
            "volumetric_similarity": round(random.uniform(0.70, 0.95), 4),
        }
    
    def validate_parameters(self, tool_name: str, parameters: Dict) -> tuple:
        """
        Validate parameters before execution.
        Normalizes parameter names to expected format.
        
        Args:
            tool_name: Tool name
            parameters: Parameters dict
            
        Returns:
            (is_valid, errors) tuple
        """
        # Normalize parameter names
        params = self._normalize_parameters(tool_name, parameters)
        
        required_by_tool = {
            "radiomics": ["image_dir", "mask_dir", "output_dir"],
            "eda": ["csv_file", "output_dir"],
            "classification": ["image_dir", "output_dir"],
            "nnunet": ["input_dir", "output_dir"],
            "regression_training": ["input_path", "output_dir", "target_column"],
            "regression_inference": ["input_path", "model_path"]
        }
        
        required = required_by_tool.get(tool_name, [])
        missing = [p for p in required if p not in params or not params[p]]
        
        if missing:
            return False, f"Missing required parameters: {missing}"
        
        # Store normalized params for executor
        self._last_normalized_params = params
        return True, None
    
    def _normalize_parameters(self, tool_name: str, params: Dict) -> Dict:
        """
        Normalize parameter names to expected format.
        Maps alternative names to standard names.
        """
        normalized = params.copy()
        
        # EDA: data_path -> csv_file
        if tool_name == "eda" and "data_path" in normalized and "csv_file" not in normalized:
            normalized["csv_file"] = normalized.pop("data_path")
        
        # nnUNet: image_dir -> input_dir
        if tool_name == "nnunet" and "image_dir" in normalized and "input_dir" not in normalized:
            normalized["input_dir"] = normalized.pop("image_dir")
        
        return normalized
    
    def get_execution_summary(self) -> Dict:
        """Get summary of all executions."""
        successful = sum(1 for log in self.execution_log if log.get("success", False))
        failed = len(self.execution_log) - successful
        
        return {
            "total_executions": self.execution_count,
            "successful": successful,
            "failed": failed,
            "success_rate": round(successful / self.execution_count * 100, 2) if self.execution_count > 0 else 0,
            "execution_log": self.execution_log
        }
