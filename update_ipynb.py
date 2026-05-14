import json
import os

ipynb_path = r'c:\Users\HP\Desktop\mAIstro_docker\mAIstro_workspace\mAIstro_workspace\mAIstro_Interactive_UI.ipynb'

with open(ipynb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell.get('cell_type') == 'code':
        new_source = []
        for line in cell.get('source', []):
            line = line.replace('radiomic_agent = CodeAgent(', 'radiomic_agent = OptimizedSLMAgent(')
            line = line.replace('eda_agent = CodeAgent(', 'eda_agent = OptimizedSLMAgent(')
            line = line.replace('feature_selection_agent = CodeAgent(', 'feature_selection_agent = OptimizedSLMAgent(')
            line = line.replace('nnunet_agent = CodeAgent(', 'nnunet_agent = OptimizedSLMAgent(')
            line = line.replace('totalsegmentator_agent = CodeAgent(', 'totalsegmentator_agent = OptimizedSLMAgent(')
            line = line.replace('pycaret_classification_agent = CodeAgent(', 'pycaret_classification_agent = OptimizedSLMAgent(')
            line = line.replace('pycaret_regression_agent = CodeAgent(', 'pycaret_regression_agent = OptimizedSLMAgent(')
            line = line.replace('image_classification_agent = CodeAgent(', 'image_classification_agent = OptimizedSLMAgent(')
            line = line.replace('master_agent = CodeAgent(', 'master_agent = MasterRouterAgent(')
            line = line.replace('from smolagents import LiteLLMModel, CodeAgent', 'from smolagents import LiteLLMModel\nfrom integrated_system.optimized_code_agent import OptimizedSLMAgent\nfrom integrated_system.master_router_agent import MasterRouterAgent\n')
            new_source.append(line)
        cell['source'] = new_source

with open(ipynb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook updated.")
