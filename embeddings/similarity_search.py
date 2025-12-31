"""
Similarity Search

Performs local similarity search to find Top-K candidate models
based on prompt embeddings.
"""

import numpy as np
from typing import List, Dict, Tuple
from .model_embeddings import get_embedding_store


class SimilaritySearch:
    """
    Performs similarity-based candidate selection using embeddings.
    
    Generates a simple prompt embedding based on keyword matching,
    then performs cosine similarity search against model embeddings.
    """
    
    def __init__(self):
        """Initialize the similarity search engine."""
        self.embedding_store = get_embedding_store()
        
        # Keyword mappings to embedding dimensions
        self.keyword_mappings = {
            # Coding keywords
            "coding": ["code", "python", "javascript", "java", "function", "class", 
                      "algorithm", "debug", "programming", "script", "implement",
                      "method", "variable", "loop", "array", "syntax"],
            
            # Reasoning keywords
            "reasoning": ["prove", "explain", "analyze", "why", "reason", "logic",
                         "deduce", "infer", "conclude", "argue", "justify"],
            
            # Math keywords
            "math": ["math", "equation", "calculate", "solve", "formula", "number",
                    "algebra", "calculus", "geometry", "integral", "derivative",
                    "proof", "theorem", "sqrt", "sum", "multiply"],
            
            # Chat keywords
            "chat": ["hello", "hi", "how are you", "what's up", "tell me", "chat",
                    "talk", "discuss", "conversation"],
            
            # Creative keywords
            "creative": ["write", "story", "creative", "imagine", "generate",
                        "compose", "create", "design", "poem", "narrative"],
            
            # Multilingual keywords
            "multilingual": ["translate", "spanish", "french", "german", "chinese",
                           "japanese", "language", "multilingual"],
            
            # Speed-related (implicit, no direct keywords)
            "speed": ["quick", "fast", "rapid", "instant", "brief", "short"],
            
            # Quality-related
            "quality": ["detailed", "comprehensive", "thorough", "in-depth",
                       "complete", "extensive", "elaborate"],
            
            # Context size
            "context_size": ["long", "large", "extensive", "document", "article",
                           "multiple", "several", "many"],
            
            # Reliability
            "reliability": ["production", "critical", "important", "accurate",
                          "precise", "correct", "exact"],
            
            # Cost efficiency
            "cost_efficiency": ["simple", "basic", "quick", "easy", "straightforward"],
            
            # General purpose
            "general_purpose": ["general", "various", "multiple", "different"],
            
            # Technical writing
            "technical_writing": ["documentation", "technical", "specification",
                                 "api", "guide", "manual", "readme"],
            
            # Summarization
            "summarization": ["summarize", "summary", "overview", "brief",
                            "tldr", "key points", "main idea"],
            
            # QA
            "qa": ["what", "how", "where", "when", "who", "which", "?"],
            
            # Instruction following
            "instruction_following": ["step", "instruction", "guide", "tutorial",
                                     "how to", "please", "can you"]
        }
    
    def generate_prompt_embedding(self, prompt: str) -> np.ndarray:
        """
        Generate a simple embedding for the user prompt based on keyword matching.
        
        Args:
            prompt: User's input prompt
            
        Returns:
            16-dimensional embedding vector
        """
        prompt_lower = prompt.lower()
        embedding = np.zeros(16)
        
        dimension_order = [
            "coding", "reasoning", "math", "chat", "creative", "multilingual",
            "speed", "quality", "context_size", "reliability", "cost_efficiency",
            "general_purpose", "technical_writing", "summarization", "qa",
            "instruction_following"
        ]
        
        # Count keyword matches for each dimension
        for i, dimension in enumerate(dimension_order):
            keywords = self.keyword_mappings.get(dimension, [])
            match_count = sum(1 for keyword in keywords if keyword in prompt_lower)
            embedding[i] = match_count
        
        # Normalize to unit vector
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        else:
            # If no keywords matched, create a generic embedding
            # Favor general_purpose, qa, and instruction_following
            embedding[11] = 0.5  # general_purpose
            embedding[14] = 0.5  # qa
            embedding[15] = 0.5  # instruction_following
            embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity score (0 to 1)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def find_top_k_candidates(
        self, 
        prompt: str, 
        k: int = 10,
        min_similarity: float = 0.0
    ) -> List[Dict]:
        """
        Find the Top-K candidate models for a given prompt.
        
        Args:
            prompt: User's input prompt
            k: Number of top candidates to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of candidate models with similarity scores, sorted by score (descending)
        """
        # Generate prompt embedding
        prompt_embedding = self.generate_prompt_embedding(prompt)
        
        # Calculate similarity scores for all models
        candidates = []
        for model_id in self.embedding_store.get_all_models():
            model_embedding = self.embedding_store.get_embedding(model_id)
            similarity = self.cosine_similarity(prompt_embedding, model_embedding)
            
            if similarity >= min_similarity:
                candidates.append({
                    "model_id": model_id,
                    "similarity_score": similarity,
                    "model_embedding": model_embedding
                })
        
        # Sort by similarity score (descending)
        candidates.sort(key=lambda x: x["similarity_score"], reverse=True)
        
        # Return top K
        return candidates[:k]
    
    def explain_similarity(self, prompt: str, model_id: str) -> Dict:
        """
        Explain why a model was selected based on prompt-model similarity.
        
        Args:
            prompt: User's input prompt
            model_id: Model identifier
            
        Returns:
            Dictionary with explanation details
        """
        prompt_embedding = self.generate_prompt_embedding(prompt)
        model_embedding = self.embedding_store.get_embedding(model_id)
        
        if np.all(model_embedding == 0):
            return {"error": "Model not found"}
        
        similarity = self.cosine_similarity(prompt_embedding, model_embedding)
        
        dimension_names = [
            "coding", "reasoning", "math", "chat", "creative", "multilingual",
            "speed", "quality", "context_size", "reliability", "cost_efficiency",
            "general_purpose", "technical_writing", "summarization", "qa",
            "instruction_following"
        ]
        
        # Find dimensions where prompt and model align
        aligned_dimensions = []
        for i, dim_name in enumerate(dimension_names):
            if prompt_embedding[i] > 0.1 and model_embedding[i] > 0.7:
                aligned_dimensions.append({
                    "dimension": dim_name,
                    "prompt_strength": float(prompt_embedding[i]),
                    "model_strength": float(model_embedding[i])
                })
        
        return {
            "model_id": model_id,
            "similarity_score": similarity,
            "aligned_dimensions": aligned_dimensions,
            "prompt_embedding": prompt_embedding.tolist(),
            "model_embedding": model_embedding.tolist()
        }


# Global singleton instance
_similarity_search = None


def get_similarity_search() -> SimilaritySearch:
    """Get the global similarity search instance."""
    global _similarity_search
    if _similarity_search is None:
        _similarity_search = SimilaritySearch()
    return _similarity_search
