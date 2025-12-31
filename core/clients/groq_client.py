import os
import json
from typing import Dict, Any, List
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class GroqClient:
    
    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY")
        
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        self.client = Groq(api_key=self.api_key)
        
        self.available_models = {
            "llama-3.3-70b-versatile": {
                "display_name": "Llama 3.3 70B",
                "description": "Most capable Llama model. Excellent for complex reasoning, coding, math, and general tasks.",
                "capabilities": ["reasoning", "code", "math", "general", "creative"],
                "speed": "medium",
                "best_for": ["complex reasoning", "code generation", "mathematical problems", "in-depth analysis", "technical writing"]
            },
            "llama-3.1-8b-instant": {
                "display_name": "Llama 3.1 8B Instant",
                "description": "Fast and efficient model best for quick responses and simple tasks.",
                "capabilities": ["general", "chat", "summarization", "quick-queries"],
                "speed": "very-fast",
                "best_for": ["simple queries", "chat", "quick summaries", "casual conversation"]
            },
            "mixtral-8x7b-32768": {
                "display_name": "Mixtral 8x7B",
                "description": "Mixture of experts model strong at diverse tasks with balanced performance.",
                "capabilities": ["general", "code", "reasoning", "summarization", "multilingual"],
                "speed": "fast",
                "best_for": ["diverse tasks", "multilingual content", "general purpose use"]
            },
            "gemma2-9b-it": {
                "display_name": "Gemma 2 9B",
                "description": "Google's Gemma model with balanced performance for various tasks.",
                "capabilities": ["general", "chat", "reasoning"],
                "speed": "fast",
                "best_for": ["general conversation", "balanced tasks"]
            },
            "llama-3.2-90b-text-preview": {
                "display_name": "Llama 3.2 90B Text",
                "description": "Large context model (128K tokens) for long documents and complex reasoning.",
                "capabilities": ["reasoning", "long-context", "math", "general", "code"],
                "speed": "slow",
                "best_for": ["long documents", "complex analysis", "extensive context", "research papers"]
            },
            "llama-3.2-11b-text-preview": {
                "display_name": "Llama 3.2 11B Text",
                "description": "Balanced model with good performance and speed.",
                "capabilities": ["general", "reasoning", "code", "chat"],
                "speed": "fast",
                "best_for": ["general tasks", "balanced performance", "moderate complexity"]
            },
            "llama-3.2-3b-preview": {
                "display_name": "Llama 3.2 3B",
                "description": "Lightweight, ultra-fast model for simple tasks and quick responses.",
                "capabilities": ["general", "chat", "quick-queries"],
                "speed": "very-fast",
                "best_for": ["simple queries", "fast responses", "basic chat", "low-latency needs"]
            },
            "llama-3.2-1b-preview": {
                "display_name": "Llama 3.2 1B",
                "description": "Extremely lightweight model for minimal tasks and instant responses.",
                "capabilities": ["chat", "quick-queries"],
                "speed": "instant",
                "best_for": ["trivial queries", "instant responses", "resource-constrained environments"]
            }
        }
    
    def get_available_models(self) -> Dict[str, Dict[str, Any]]:
        return self.available_models
    
    def is_model_available(self, model_id: str) -> bool:
        """Check if a model is available in the registry."""
        return model_id in self.available_models
    
    def generate_response(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        system_prompt: str = None
    ) -> Dict[str, Any]:
        try:
            print(f"\n[Groq Execution] Model: {model}")
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            content = response.choices[0].message.content
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
            return {
                "success": True,
                "response": content,
                "model": model,
                "usage": usage,
                "finish_reason": response.choices[0].finish_reason
            }
            
        except Exception as e:
            print(f"[Error] Groq execution failed: {str(e)}")
            return {
                "success": False,
                "error": f"Execution failed: {str(e)}",
                "model": model
            }


# Global Groq client instance
_groq_client = None

def get_groq_client() -> GroqClient:
    global _groq_client
    if _groq_client is None:
        _groq_client = GroqClient()
    return _groq_client
