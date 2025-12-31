"""
TF-IDF Prompt Embeddings

Replaces keyword-based embeddings with learned TF-IDF embeddings.
Automatically learns important words from historical prompts.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import pickle

from core.utils.logger import get_logger

logger = get_logger(__name__)


class TFIDFPromptEmbeddings:
    """
    Learns prompt embeddings using TF-IDF from historical data.
    Automatically discovers important keywords without manual definition.
    """
    
    def __init__(
        self,
        data_file: str = "model_limit/prompt_history.json",
        model_file: str = "model_limit/tfidf_model.pkl",
        embedding_dim: int = 16
    ):
        """
        Initialize TF-IDF prompt embeddings.
        
        Args:
            data_file: JSON file to store prompt history
            model_file: Pickle file to store trained TF-IDF model
            embedding_dim: Target dimension for embeddings
        """
        self.data_file = Path(data_file)
        self.model_file = Path(model_file)
        self.embedding_dim = embedding_dim
        
        self.vectorizer = None
        self.svd = None
        self.is_trained = False
        
        self.prompt_history = self._load_history()
        self._load_model()
    
    def _load_history(self) -> Dict:
        """Load prompt history from file."""
        if self.data_file.exists():
            try:
                with open(self.data_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading prompt history: {e}")
                return self._create_empty_history()
        return self._create_empty_history()
    
    def _create_empty_history(self) -> Dict:
        """Create empty prompt history structure."""
        return {
            "version": "1.0",
            "last_updated": datetime.now().isoformat(),
            "prompts": [],  # List of {prompt, task_type, timestamp}
            "task_types": {}  # task_type -> sample_prompts
        }
    
    def _save_history(self):
        """Save prompt history to file."""
        try:
            self.prompt_history["last_updated"] = datetime.now().isoformat()
            self.data_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.data_file, 'w') as f:
                json.dump(self.prompt_history, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving prompt history: {e}")
    
    def _load_model(self):
        """Load trained TF-IDF model from file."""
        if self.model_file.exists():
            try:
                with open(self.model_file, 'rb') as f:
                    model_data = pickle.load(f)
                    self.vectorizer = model_data["vectorizer"]
                    self.svd = model_data["svd"]
                    self.is_trained = True
                    logger.info("Loaded trained TF-IDF model")
            except Exception as e:
                logger.error(f"Error loading TF-IDF model: {e}")
                self.is_trained = False
    
    def _save_model(self):
        """Save trained TF-IDF model to file."""
        try:
            self.model_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.model_file, 'wb') as f:
                model_data = {
                    "vectorizer": self.vectorizer,
                    "svd": self.svd,
                    "trained_at": datetime.now().isoformat()
                }
                pickle.dump(model_data, f)
            logger.info("Saved trained TF-IDF model")
        except Exception as e:
            logger.error(f"Error saving TF-IDF model: {e}")
    
    def record_prompt(self, prompt: str, task_type: str):
        """
        Record a prompt for training.
        
        Args:
            prompt: User's input prompt
            task_type: Type of task (coding, math, chat, etc.)
        """
        self.prompt_history["prompts"].append({
            "prompt": prompt,
            "task_type": task_type,
            "timestamp": datetime.now().isoformat()
        })
        
        # Keep only last 10000 prompts
        if len(self.prompt_history["prompts"]) > 10000:
            self.prompt_history["prompts"] = self.prompt_history["prompts"][-10000:]
        
        # Update task type samples
        if task_type not in self.prompt_history["task_types"]:
            self.prompt_history["task_types"][task_type] = []
        
        task_prompts = self.prompt_history["task_types"][task_type]
        task_prompts.append(prompt)
        
        # Keep only last 1000 per task type
        if len(task_prompts) > 1000:
            self.prompt_history["task_types"][task_type] = task_prompts[-1000:]
        
        # Save periodically (every 10 prompts)
        if len(self.prompt_history["prompts"]) % 10 == 0:
            self._save_history()
    
    def train_model(self, min_prompts: int = 50):
        """
        Train TF-IDF model on historical prompts.
        
        Args:
            min_prompts: Minimum number of prompts required to train
            
        Returns:
            True if training succeeded
        """
        if len(self.prompt_history["prompts"]) < min_prompts:
            logger.warning(
                f"Not enough prompts to train TF-IDF model "
                f"({len(self.prompt_history['prompts'])} < {min_prompts})"
            )
            return False
        
        logger.info(f"Training TF-IDF model on {len(self.prompt_history['prompts'])} prompts...")
        
        try:
            # Extract prompts
            prompts = [p["prompt"] for p in self.prompt_history["prompts"]]
            
            # Train TF-IDF vectorizer
            self.vectorizer = TfidfVectorizer(
                max_features=500,  # Limit vocabulary size
                min_df=2,  # Word must appear in at least 2 prompts
                max_df=0.8,  # Ignore words that appear in >80% of prompts
                ngram_range=(1, 2),  # Use 1-grams and 2-grams
                stop_words='english'
            )
            
            tfidf_matrix = self.vectorizer.fit_transform(prompts)
            
            # Reduce dimensionality to target embedding size
            self.svd = TruncatedSVD(n_components=self.embedding_dim, random_state=42)
            self.svd.fit(tfidf_matrix)
            
            self.is_trained = True
            self._save_model()
            
            logger.info(
                f"TF-IDF model trained successfully - "
                f"Vocabulary: {len(self.vectorizer.vocabulary_)} words, "
                f"Embedding dim: {self.embedding_dim}"
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Error training TF-IDF model: {e}")
            self.is_trained = False
            return False
    
    def generate_embedding(self, prompt: str) -> np.ndarray:
        """
        Generate embedding for a prompt using TF-IDF.
        
        Args:
            prompt: User's input prompt
            
        Returns:
            Embedding vector (normalized)
        """
        if not self.is_trained:
            # Fallback to simple zero vector if not trained
            logger.warning("TF-IDF model not trained, using zero vector")
            return np.zeros(self.embedding_dim)
        
        try:
            # Transform prompt using TF-IDF
            tfidf_vector = self.vectorizer.transform([prompt])
            
            # Reduce dimensionality
            embedding = self.svd.transform(tfidf_vector)[0]
            
            # Normalize to unit vector
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating TF-IDF embedding: {e}")
            return np.zeros(self.embedding_dim)
    
    def get_important_words(self, task_type: Optional[str] = None, top_n: int = 20) -> List[str]:
        """
        Get most important words learned by TF-IDF.
        
        Args:
            task_type: Task type to analyze, or None for overall
            top_n: Number of top words to return
            
        Returns:
            List of important words
        """
        if not self.is_trained:
            return []
        
        try:
            if task_type and task_type in self.prompt_history["task_types"]:
                # Get important words for specific task type
                prompts = self.prompt_history["task_types"][task_type]
                tfidf_matrix = self.vectorizer.transform(prompts)
                
                # Average TF-IDF scores
                avg_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
            else:
                # Get overall important words
                feature_names = self.vectorizer.get_feature_names_out()
                avg_scores = np.random.random(len(feature_names))  # Placeholder
            
            # Get feature names
            feature_names = self.vectorizer.get_feature_names_out()
            
            # Get top N
            top_indices = avg_scores.argsort()[-top_n:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            
            return top_words
            
        except Exception as e:
            logger.error(f"Error getting important words: {e}")
            return []
    
    def schedule_weekly_training(self):
        """
        Perform weekly model retraining with accumulated prompts.
        Call this from a scheduled job or cron.
        """
        logger.info("=" * 60)
        logger.info("WEEKLY TF-IDF MODEL TRAINING")
        logger.info("=" * 60)
        
        success = self.train_model(min_prompts=50)
        
        if success:
            logger.info(f"Training successful - {len(self.prompt_history['prompts'])} prompts used")
            
            # Show learned keywords
            for task_type in self.prompt_history["task_types"].keys():
                words = self.get_important_words(task_type, top_n=10)
                if words:
                    logger.info(f"{task_type.upper()} keywords: {', '.join(words[:5])}")
        else:
            logger.warning("Training failed or insufficient data")
        
        logger.info("=" * 60)


# Global singleton
_tfidf_embeddings = None


def get_tfidf_embeddings() -> TFIDFPromptEmbeddings:
    """Get global TF-IDF embeddings instance."""
    global _tfidf_embeddings
    if _tfidf_embeddings is None:
        _tfidf_embeddings = TFIDFPromptEmbeddings()
    return _tfidf_embeddings
