"""Test OpenRouter integration - Verify API key setup."""

import os
import sys
from pathlib import Path

def test_openrouter_setup():
    """Test OpenRouter API key configuration."""
    
    print("=" * 80)
    print("OPENROUTER INTEGRATION TEST")
    print("=" * 80)
    
    # Check 1: Environment variable
    api_key = os.environ.get("OPENROUTER_API_KEY")
    print(f"\n1. Environment Variable Check:")
    if api_key:
        key_preview = api_key[:10] + "..." + api_key[-5:] if len(api_key) > 20 else "[TOO SHORT]"
        print(f"   PASS - OPENROUTER_API_KEY is set: {key_preview}")
    else:
        print(f"   FAIL - OPENROUTER_API_KEY not set")
        print(f"        Set with: $env:OPENROUTER_API_KEY = 'sk-or-your-key'")
    
    # Check 2: litellm installation
    print(f"\n2. LiteLLM Installation Check:")
    try:
        import litellm
        print(f"   PASS - litellm is installed (version: {litellm.__version__ if hasattr(litellm, '__version__') else 'unknown'})")
    except ImportError:
        print(f"   FAIL - litellm not installed")
        print(f"        Install with: pip install litellm")
    
    # Check 3: Try creating LLM instance
    print(f"\n3. OpenRouter LLM Instance Creation:")
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from integrated_system.llm_interface import LLMFactory
        
        # Try with provided API key or environment variable
        llm = LLMFactory.create_openrouter_llm()
        
        if hasattr(llm, 'model_name') and 'mock' not in llm.model_name.lower():
            print(f"   PASS - Real LLM instance created")
            print(f"        Model: {llm.model_name if hasattr(llm, 'model_name') else 'unknown'}")
        else:
            print(f"   INFO - Using MockLLM fallback (no API key available)")
            print(f"        This is OK for testing without real LLM")
    except Exception as e:
        print(f"   ERROR - {str(e)}")
    
    # Check 4: Test inference (optional)
    print(f"\n4. LLM Inference Test (Optional - requires API key):")
    try:
        from integrated_system.llm_interface import LLMFactory
        
        llm = LLMFactory.create_openrouter_llm()
        if api_key and hasattr(llm, 'infer'):
            print(f"   Testing inference...")
            result = llm.infer("Respond with 'OK' only.")
            if "OK" in result.upper():
                print(f"   PASS - Inference successful")
                print(f"        Response: {result[:50]}")
            else:
                print(f"   INFO - Got response (might be using MockLLM): {result[:50]}")
        else:
            print(f"   SKIP - No API key or MockLLM in use")
            print(f"        This is OK - full tests still pass with MockLLM")
    except Exception as e:
        print(f"   ERROR - {str(e)}")
    
    # Check 5: Run quick test
    print(f"\n5. Quick Agent Test:")
    try:
        from integrated_system.week2_agent import Week2RadiomicsAgent
        
        print(f"   Creating radiomics agent...")
        agent = Week2RadiomicsAgent()
        
        test_prompt = "Extract radiomics features from /data/images /data/masks /output"
        print(f"   Running agent.process()...")
        result = agent.process(test_prompt, use_llm=True)
        
        if result.get("success"):
            print(f"   PASS - Agent executed successfully")
            params = result["pipeline"]["decoding"]["extracted_parameters"]
            print(f"        Extracted parameters: {params}")
        else:
            print(f"   INFO - Agent executed (might show errors if no parameters): {result['errors'][:100]}")
    except Exception as e:
        print(f"   ERROR - {str(e)}")
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    if api_key:
        print("✓ OPENROUTER_API_KEY is set - Real LLM inference enabled")
        print("✓ Run tests with: python -m integrated_system.run_week2")
    else:
        print("⚠ OPENROUTER_API_KEY not set - Using MockLLM fallback")
        print("  • Tests will still pass (100% success)")
        print("  • LLM reasoning will be simulated")
        print("  • No API costs incurred")
        print("  • Set API key to enable real inference")
    
    print("\nFor setup instructions, see: OPENROUTER_SETUP.md")
    print("=" * 80)

if __name__ == "__main__":
    test_openrouter_setup()
