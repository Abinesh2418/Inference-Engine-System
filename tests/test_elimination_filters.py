"""
Sample Test Prompts for Decision Agent Elimination Testing

This file contains various prompts designed to test different elimination filters
and observe how the Decision Agent handles them.
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

# =============================================================================
# TEST CATEGORY 1: TASK SUITABILITY ELIMINATION
# =============================================================================

def test_task_suitability():
    """
    Test prompts that should trigger task suitability elimination.
    Models with low similarity scores should be eliminated.
    """
    
    print("\n" + "="*80)
    print("TEST 1: TASK SUITABILITY ELIMINATION")
    print("="*80)
    
    # 1.1: Highly technical coding task (should favor llama-3.3-70b)
    prompt_coding = "Write a Python implementation of the A* pathfinding algorithm with heuristic optimization and explain the time complexity"
    
    # 1.2: Simple generic query (may eliminate specialized models)
    prompt_simple = "What is 2+2?"
    
    # 1.3: Math reasoning task (should favor reasoning models)
    prompt_math = "Prove that the square root of 2 is irrational using proof by contradiction"
    
    # 1.4: Creative writing (should favor models with creative capabilities)
    prompt_creative = "Write a creative short story about a robot learning emotions"
    
    # 1.5: Multilingual task (should favor mixtral)
    prompt_multilingual = "Translate the following to Spanish, French, and German: 'Machine learning is transforming technology"
    
    test_prompts = [
        ("Coding Task", prompt_coding),
        ("Simple Query", prompt_simple),
        ("Math Proof", prompt_math),
        ("Creative Writing", prompt_creative),
        ("Multilingual", prompt_multilingual)
    ]
    
    for name, prompt in test_prompts:
        print(f"\n--- {name} ---")
        print(f"Prompt: {prompt[:60]}...")
        response = send_request(prompt)
        print_elimination_summary(response)
        time.sleep(1)


# =============================================================================
# TEST CATEGORY 2: CONTEXT WINDOW ELIMINATION
# =============================================================================

def test_context_window():
    """
    Test prompts that should trigger context window elimination.
    Very long prompts should eliminate models with small context windows.
    """
    
    print("\n" + "="*80)
    print("TEST 2: CONTEXT WINDOW ELIMINATION")
    print("="*80)
    
    # 2.1: Extremely long prompt (should eliminate gemma2-9b-it with 8K context)
    long_text = "Analyze the following document: " + " ".join([f"Section {i}: This is detailed content about topic {i}." for i in range(1, 500)])
    prompt_long = f"{long_text} Provide a comprehensive summary."
    
    # 2.2: Moderate length prompt
    medium_text = "Analyze the following document: " + " ".join([f"Paragraph {i}." for i in range(1, 100)])
    prompt_medium = f"{medium_text} Summarize the key points."
    
    # 2.3: Short prompt
    prompt_short = "Summarize quantum computing in 3 sentences."
    
    test_prompts = [
        ("Very Long Prompt (~3500 words)", prompt_long),
        ("Medium Prompt (~700 words)", prompt_medium),
        ("Short Prompt", prompt_short)
    ]
    
    for name, prompt in test_prompts:
        print(f"\n--- {name} ---")
        print(f"Prompt length: {len(prompt.split())} words")
        response = send_request(prompt)
        print_elimination_summary(response)
        time.sleep(1)


# =============================================================================
# TEST CATEGORY 3: RATE LIMIT ELIMINATION
# =============================================================================

def test_rate_limit():
    """
    Test rate limit elimination by exhausting quota for a model.
    After 100 requests to a model, it should be eliminated from future rankings.
    """
    
    print("\n" + "="*80)
    print("TEST 3: RATE LIMIT ELIMINATION")
    print("="*80)
    
    prompt = "Quick test: What is Python?"
    
    print("\nSending 105 requests to exhaust rate limit (default: 100)...")
    print("This will take a few minutes...")
    
    for i in range(1, 106):
        if i % 10 == 0:
            print(f"  Request {i}/105...")
        
        response = send_request(prompt)
        
        # Check if fallback was used (indicates rate limit hit)
        if i >= 100 and response and "trajectory" in response:
            eliminated = response.get("trajectory", {}).get("eliminated", 0)
            if eliminated > 0 and i == 101:
                print(f"\n✓ Rate limit elimination detected at request {i}!")
                print_elimination_summary(response)
        
        time.sleep(0.5)  # Small delay to avoid overwhelming the server
    
    print("\n--- Final Request (All Limits Should Be Hit) ---")
    response = send_request(prompt)
    print_elimination_summary(response)


# =============================================================================
# TEST CATEGORY 4: COMBINED ELIMINATION SCENARIOS
# =============================================================================

def test_combined_elimination():
    """
    Test scenarios where multiple elimination filters should trigger.
    """
    
    print("\n" + "="*80)
    print("TEST 4: COMBINED ELIMINATION SCENARIOS")
    print("="*80)
    
    # 4.1: Long + Technical (should eliminate small context + non-coding models)
    prompt_long_coding = """
    Analyze and refactor the following Python codebase. It contains multiple modules 
    for a distributed system with microservices architecture. Pay special attention to:
    1. Design patterns used
    2. Performance bottlenecks
    3. Scalability concerns
    4. Code smells and anti-patterns
    
    """ + "\n".join([f"Module {i}: Complex code implementation here..." for i in range(1, 200)])
    
    # 4.2: Simple + Generic (may eliminate high-cost models)
    prompt_simple_generic = "Hello, how are you today?"
    
    # 4.3: Creative + Long
    prompt_creative_long = """
    Write an epic fantasy novel chapter (at least 2000 words) that includes:
    - A detailed world with magic system
    - Character development for 5 main characters
    - Political intrigue
    - A major battle scene
    - Dialogue and internal monologue
    """ + "\n".join([f"Scene requirement {i}..." for i in range(1, 100)])
    
    test_prompts = [
        ("Long Technical Coding", prompt_long_coding),
        ("Simple Generic", prompt_simple_generic),
        ("Creative Long Form", prompt_creative_long)
    ]
    
    for name, prompt in test_prompts:
        print(f"\n--- {name} ---")
        print(f"Prompt length: {len(prompt.split())} words")
        response = send_request(prompt)
        print_elimination_summary(response)
        time.sleep(1)


# =============================================================================
# TEST CATEGORY 5: CUSTOM CONSTRAINTS
# =============================================================================

def test_custom_constraints():
    """
    Test with custom constraints passed to the Decision Agent.
    Note: This requires modifying the inference_service to accept constraints parameter.
    """
    
    print("\n" + "="*80)
    print("TEST 5: CUSTOM CONSTRAINTS (Theoretical)")
    print("="*80)
    
    print("\nTo test custom constraints, modify the request to include:")
    print("""
    {
        "prompt": "Your prompt here",
        "user_id": "test_user",
        "constraints": {
            "min_capability_threshold": 0.5,  # Higher threshold
            "max_latency_ms": 1000,          # Only fast models
            "max_cost_category": 2            # Only cheap models
        }
    }
    """)
    
    # Example prompts that would be affected by constraints
    examples = [
        {
            "name": "High Capability Threshold (0.5)",
            "prompt": "General question about weather",
            "expected": "May eliminate models with low similarity to the task"
        },
        {
            "name": "Max Latency 1000ms",
            "prompt": "Write complex code",
            "expected": "Should eliminate llama-3.3-70b (2000ms) and llama-3.1-70b (1800ms)"
        },
        {
            "name": "Max Cost Category 2",
            "prompt": "Complex reasoning task",
            "expected": "Should eliminate expensive models, keep llama-3.1-8b-instant and gemma2-9b-it"
        }
    ]
    
    for example in examples:
        print(f"\n--- {example['name']} ---")
        print(f"Prompt: {example['prompt']}")
        print(f"Expected: {example['expected']}")


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def send_request(prompt, user_id="test_user"):
    """Send inference request to the API."""
    try:
        response = requests.post(
            f"{BASE_URL}/infer",
            json={
                "prompt": prompt,
                "user_id": user_id
            },
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Error: Status {response.status_code}")
            print(response.text)
            return None
    except Exception as e:
        print(f"Request failed: {str(e)}")
        return None


def print_elimination_summary(response):
    """Print summary of elimination results."""
    if not response:
        print("No response received")
        return
    
    if "trajectory" in response:
        trajectory = response["trajectory"]
        
        print(f"\n📊 Trajectory Summary:")
        print(f"  Initial Candidates: {trajectory.get('candidates', 'N/A')}")
        print(f"  Eliminated: {trajectory.get('eliminated', 'N/A')}")
        print(f"  Ranked: {trajectory.get('ranked', 'N/A')}")
        print(f"  Attempted: {trajectory.get('attempted', 'N/A')}")
        
        if "filter_stats" in trajectory:
            print(f"\n  Filter Breakdown:")
            for filter_name, stats in trajectory["filter_stats"].items():
                passed = stats.get("passed", 0)
                eliminated = stats.get("eliminated", 0)
                if eliminated > 0:
                    print(f"    ✗ {filter_name}: {eliminated} eliminated, {passed} passed")
                else:
                    print(f"    ✓ {filter_name}: {passed} passed")
    
    if "selected_model" in response:
        print(f"\n✓ Selected Model: {response['selected_model']}")
        print(f"  Fallback Used: {response.get('fallback_used', False)}")
    
    if "error" in response:
        print(f"\n✗ Error: {response['error']}")


# =============================================================================
# INTERACTIVE TESTING
# =============================================================================

def interactive_test():
    """Interactive mode for custom prompt testing."""
    
    print("\n" + "="*80)
    print("INTERACTIVE TESTING MODE")
    print("="*80)
    print("\nEnter your custom prompts to see elimination behavior.")
    print("Type 'quit' to exit.\n")
    
    while True:
        prompt = input("Enter prompt: ").strip()
        
        if prompt.lower() in ['quit', 'exit', 'q']:
            break
        
        if not prompt:
            continue
        
        print("\nSending request...")
        response = send_request(prompt)
        print_elimination_summary(response)
        print("\n" + "-"*80 + "\n")


# =============================================================================
# EXPECTED ELIMINATION PATTERNS
# =============================================================================

def print_expected_patterns():
    """Print expected elimination patterns for reference."""
    
    print("\n" + "="*80)
    print("EXPECTED ELIMINATION PATTERNS")
    print("="*80)
    
    patterns = [
        {
            "Scenario": "Complex Coding Task",
            "Top Candidates": "llama-3.3-70b, llama-3.1-70b",
            "Likely Eliminated": "llama-3.1-8b-instant (low coding capability)",
            "Reason": "Task suitability - low similarity score for coding"
        },
        {
            "Scenario": "Simple Generic Query",
            "Top Candidates": "llama-3.1-8b-instant, gemma2-9b-it",
            "Likely Eliminated": "None (all models suitable)",
            "Reason": "General queries match all models reasonably well"
        },
        {
            "Scenario": "Very Long Document (>2000 words)",
            "Top Candidates": "llama-3.3-70b, llama-3.1-70b, mixtral-8x7b",
            "Likely Eliminated": "gemma2-9b-it (8K context window)",
            "Reason": "Context window - insufficient for large documents"
        },
        {
            "Scenario": "After 100 Requests",
            "Top Candidates": "Models not at limit",
            "Likely Eliminated": "Most-used model",
            "Reason": "Rate limit - daily quota exceeded"
        },
        {
            "Scenario": "Multilingual Translation",
            "Top Candidates": "mixtral-8x7b (95% multilingual capability)",
            "Likely Eliminated": "Models with low multilingual scores",
            "Reason": "Task suitability - low similarity for translation"
        }
    ]
    
    for i, pattern in enumerate(patterns, 1):
        print(f"\n{i}. {pattern['Scenario']}")
        print(f"   Top Candidates: {pattern['Top Candidates']}")
        print(f"   Likely Eliminated: {pattern['Likely Eliminated']}")
        print(f"   Reason: {pattern['Reason']}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("="*80)
    print("DECISION AGENT ELIMINATION TESTING SUITE")
    print("="*80)
    print("\nThis script tests various elimination scenarios in the Decision Agent.")
    print("Make sure the server is running at http://localhost:8000")
    print("\nAvailable Tests:")
    print("  1. Task Suitability Elimination")
    print("  2. Context Window Elimination")
    print("  3. Rate Limit Elimination (takes ~5 minutes)")
    print("  4. Combined Elimination Scenarios")
    print("  5. Custom Constraints (informational)")
    print("  6. Interactive Testing")
    print("  7. Expected Patterns Reference")
    print("  8. Run All Tests")
    
    choice = input("\nSelect test (1-8): ").strip()
    
    if choice == "1":
        test_task_suitability()
    elif choice == "2":
        test_context_window()
    elif choice == "3":
        confirm = input("This test sends 105 requests and takes ~5 minutes. Continue? (y/n): ")
        if confirm.lower() == 'y':
            test_rate_limit()
    elif choice == "4":
        test_combined_elimination()
    elif choice == "5":
        test_custom_constraints()
    elif choice == "6":
        interactive_test()
    elif choice == "7":
        print_expected_patterns()
    elif choice == "8":
        print("\nRunning all tests (except rate limit test)...")
        test_task_suitability()
        test_context_window()
        test_combined_elimination()
        test_custom_constraints()
        print_expected_patterns()
    else:
        print("Invalid choice. Exiting.")
    
    print("\n" + "="*80)
    print("Testing complete!")
    print("="*80)
