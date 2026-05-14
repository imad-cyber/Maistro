# OpenRouter API Setup Guide

## Overview
Week 2 uses **OpenRouter** as the standard LLM provider, with MockLLM as graceful fallback.

## What is OpenRouter?
OpenRouter is an API proxy service that provides access to multiple LLM models via a single, unified interface:
- Claude (Anthropic)
- GPT-4, GPT-4 Turbo (OpenAI)
- Local models (DeepSeek, Llama, etc.)
- Multi-model load balancing and cost optimization

Website: https://openrouter.ai/

---

## Setup Instructions

### Step 1: Get OpenRouter API Key
1. Go to https://openrouter.ai/
2. Sign up for a free account
3. Navigate to API Keys section
4. Create a new API key
5. Copy the key (looks like: `sk-or-xxxxxxxxxxxx`)

### Step 2: Set Environment Variable

#### Windows PowerShell:
```powershell
$env:OPENROUTER_API_KEY = "sk-or-your-actual-key-here"
```

#### Windows Command Prompt:
```cmd
set OPENROUTER_API_KEY=sk-or-your-actual-key-here
```

#### Persistent (Windows):
```powershell
[Environment]::SetEnvironmentVariable("OPENROUTER_API_KEY", "sk-or-your-actual-key-here", "User")
```

Then restart your terminal or Python IDE.

#### Linux/macOS:
```bash
export OPENROUTER_API_KEY="sk-or-your-actual-key-here"
```

#### Persistent (Linux/macOS):
Add to `~/.bashrc`, `~/.zshrc`, or `~/.profile`:
```bash
export OPENROUTER_API_KEY="sk-or-your-actual-key-here"
```

### Step 3: Verify Setup
Run the test suite to confirm it's using OpenRouter:

```bash
cd c:\Users\HP\Desktop\mAIstro_docker\mAIstro_workspace\mAIstro_workspace
python -m integrated_system.run_week2
```

If successful, you should NOT see `[WARNING] OpenRouter initialization failed` messages.

---

## Available Models on OpenRouter

### Recommended for Week 2
- **Claude 3.5 Sonnet** (default): `openrouter/anthropic/claude-3.5-sonnet`
  - High quality, good for structured reasoning
  - Cost: ~$3/M input, $15/M output tokens

- **Claude 3 Opus**: `openrouter/anthropic/claude-3-opus`
  - Even better reasoning, slightly more expensive
  - Cost: ~$15/M input, $75/M output tokens

- **GPT-4 Turbo**: `openrouter/openai/gpt-4-turbo`
  - Alternative high-quality model
  - Cost: ~$10/M input, $30/M output tokens

### Cost-Optimization Options
- **Claude 3 Haiku**: `openrouter/anthropic/claude-3-haiku`
  - Fastest, cheapest, good for simple tasks
  - Cost: ~$0.25/M input, $1.25/M output tokens

- **Open (local) DeepSeek**: `openrouter/deepseek/deepseek-chat`
  - Open source model, good for SLM research
  - Cost: ~$0.14/M input, $0.28/M output tokens

---

## How to Change Model

Edit `integrated_system/week2_agent.py`, line 46:

```python
def _create_default_llm(self) -> LLMInterface:
    return LLMFactory.create_openrouter_llm(
        model_name="openrouter/anthropic/claude-3.5-sonnet"  # Change this
    )
```

Or pass directly when creating an agent:

```python
from integrated_system.week2_agent import Week2RadiomicsAgent
from integrated_system.llm_interface import LLMFactory

llm = LLMFactory.create_openrouter_llm("openrouter/anthropic/claude-3-opus")
agent = Week2RadiomicsAgent(llm=llm)
```

---

## Fallback Behavior

### When API Key is NOT Set
- Code automatically falls back to **MockLLM**
- All tests still PASS (100%)
- LLM reasoning is simulated (echoes input)
- Token pruning and tool execution still work

### When API Key IS Set
- Real LLM inference from OpenRouter
- Actual language model reasoning applied
- Real token usage measured
- Actual API costs incurred

---

## Cost Estimation

### Week 2 Test Suite (8 tests)
Using Claude 3.5 Sonnet:
- Per test: ~2000 tokens (prompt + response)
- 8 tests × 2000 tokens = 16,000 tokens
- Estimated cost: **~$0.05 per test run**
- Safe cost: Run tests 100+ times without exceeding $5

### Token Pruning Impact
- Original prompts: ~2500 tokens/test
- After pruning: ~1700 tokens/test
- Savings: **30-40% reduction**
- Cost reduction: **$0.015 per test run**

---

## Troubleshooting

### Error: "OpenRouter API key not found"
- **Solution**: Set `OPENROUTER_API_KEY` environment variable
- **Verify**: `echo $env:OPENROUTER_API_KEY` (PowerShell) or `echo $OPENROUTER_API_KEY` (Bash)

### Error: "Invalid API key"
- **Solution**: Check key format (`sk-or-...`)
- **Verify**: Go to OpenRouter dashboard, copy key again
- **Note**: Free accounts may have limited model access

### Error: "Rate limit exceeded"
- **Solution**: Wait a few minutes and retry
- **Note**: OpenRouter has rate limiting on free tier (~10 req/min)

### Tests run with MockLLM but I set the API key
- **Solution**: Restart Python/terminal after setting environment variable
- **Verify**: Print the key: `python -c "import os; print(os.environ.get('OPENROUTER_API_KEY'))"`

### Model not available
- **Solution**: Check available models at https://openrouter.ai/models
- **Note**: Some models require paid subscription or higher account tier

---

## Integration Code Example

```python
from integrated_system.week2_agent import Week2RadiomicsAgent, AgentRegistry
from integrated_system.llm_interface import LLMFactory

# Method 1: Use default (Claude 3.5 Sonnet)
agent = Week2RadiomicsAgent()  # Will try OpenRouter, fall back to Mock

# Method 2: Specify custom model
from integrated_system.llm_interface import LLMFactory
llm = LLMFactory.create_openrouter_llm("openrouter/anthropic/claude-3-opus")
agent = Week2RadiomicsAgent(llm=llm)

# Method 3: Use registry with custom LLM
llm = LLMFactory.create_openrouter_llm()
registry = AgentRegistry(llm=llm)
result = registry.process("radiomics", "extract features from /path/to/images")

# Result will include:
# - Extracted parameters
# - LLM reasoning
# - Token count
# - Latency
# - Tool execution output
```

---

## Week 2 Full Pipeline with OpenRouter

```
User Prompt
    ↓
Context Pruner (algorithmic - 30-50% token reduction)
    ↓
OpenRouter LLM (actual LLM inference for reasoning)
    ↓
Constrained Decoder (parameter extraction via regex)
    ↓
Tool Executor (simulated tool execution)
    ↓
Results (with metrics: tokens, latency, success rate)
```

---

## Next Steps

1. **Set OPENROUTER_API_KEY** environment variable
2. **Run tests**: `python -m integrated_system.run_week2`
3. **Monitor costs**: Check OpenRouter dashboard for API usage
4. **Proceed to Week 3**: Domain-specific CoT prompting optimization

For questions or issues, see main PROJECT_STATUS.md or check Week 2 comparison results.
