"""
Groq API Connection Test
Tests the Groq API key validity and lists available models
"""
from groq import Groq
import os
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get API key from environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    print("❌ GROQ_API_KEY not found in environment variables")
    exit(1)

client = Groq(api_key=GROQ_API_KEY)

try:
    models = client.models.list()
    print("✅ Groq API key is valid\n")
    print("Available Groq models:\n")
    
    # Create output text
    output_lines = []
    output_lines.append(f"Groq API Test Results - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    output_lines.append("=" * 60)
    output_lines.append("\nGroq API key is valid\n")
    output_lines.append("Available Groq models:\n")
    
    for model in models.data:
        print("-", model.id)
        output_lines.append(f"- {model.id}")
    
    # Save to text file with UTF-8 encoding
    output_file = os.path.join(os.path.dirname(__file__), "groq_models_output.txt")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(output_lines))
    
    print(f"\n✓ Results saved to: {output_file}")
    
except Exception as e:
    print(f"❌ Groq API key is invalid or failed")
    print(f"Reason: {e}")
    
    # Save error to text file with UTF-8 encoding
    output_file = os.path.join(os.path.dirname(__file__), "groq_models_output.txt")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"Groq API Test Results - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n")
        f.write("\nGroq API key is invalid or failed\n")
        f.write(f"Reason: {e}\n")
    
    print(f"\n✓ Error saved to: {output_file}")
