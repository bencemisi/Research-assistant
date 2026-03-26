"""
Semantic Similarity Calculator
Szemantikus hasonlóság számítás többnyelvű szövegekre (magyar és angol)

A PDF alapján: "Detecting Semantic Similarity Of Documents Using Natural Language Processing"
Használt módszer: Sentence embeddings + cosine similarity

OPTIMIZATION: Singleton pattern to avoid reloading model for each test
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Global singleton instance - OPTIMIZATION
_global_similarity_calculator = None


class SemanticSimilarityCalculator:
    """
    Szemantikus hasonlóság számítása sentence embeddings használatával.
    Támogatja a magyar és angol nyelvű szövegeket.
    
    OPTIMIZATION: Uses singleton pattern via get_similarity_calculator()
    """
    
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Inicializálja a semantic similarity calculatort.
        
        Args:
            model_name: A használandó sentence transformer model neve.
                       Alapértelmezett: többnyelvű model (magyar + angol támogatás)
        """
        try:
            logger.info(f"Betöltés alatt: {model_name}")
            self.model = SentenceTransformer(model_name)
            # Set max sequence length to avoid tensor size mismatch
            self.model.max_seq_length = 512
            logger.info("Model sikeresen betöltve")
        except Exception as e:
            logger.error(f"Hiba a model betöltésekor: {e}")
            raise
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        Két szöveg közötti szemantikus hasonlóságot számít ki.
        
        Args:
            text1: Első szöveg
            text2: Második szöveg
            
        Returns:
            float: Hasonlósági score 0 és 1 között (cosine similarity)
                  1.0 = teljesen hasonló, 0.0 = teljesen különböző
        """
        if not text1 or not text2:
            return 0.0
        
        try:
            # Szövegek embeddingjei
            embeddings = self.model.encode([text1, text2])
            
            # Cosine similarity számítás
            similarity = cosine_similarity(
                embeddings[0].reshape(1, -1),
                embeddings[1].reshape(1, -1)
            )[0][0]
            
            similarity = max(0.0, min(1.0, similarity))
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Hiba a hasonlóság számításakor: {e}")
            return 0.0
    
    def compute_batch_similarity(self, texts1: list, texts2: list) -> np.ndarray:
        """
        Több szövegpár hasonlóságát számítja ki egyszerre (batch processing).
        
        Args:
            texts1: Első szövegek listája
            texts2: Második szövegek listája (azonos hosszúságú mint texts1)
            
        Returns:
            np.ndarray: Hasonlósági score-ok tömbje
        """
        if len(texts1) != len(texts2):
            raise ValueError("A két szöveglista hosszának egyeznie kell!")
        
        try:
            # Minden szövegpár embedding-je
            embeddings1 = self.model.encode(texts1)
            embeddings2 = self.model.encode(texts2)
            
            # Páronkénti cosine similarity
            similarities = []
            for emb1, emb2 in zip(embeddings1, embeddings2):
                sim = cosine_similarity(
                    emb1.reshape(1, -1),
                    emb2.reshape(1, -1)
                )[0][0]
                similarities.append(max(0.0, min(1.0, sim)))
            
            return np.array(similarities)
            
        except Exception as e:
            logger.error(f"Hiba a batch hasonlóság számításakor: {e}")
            return np.zeros(len(texts1))
    
    def compute_average_similarity(self, source_text: str, target_texts: list) -> float:
        """
        Egy forrás szöveg és több cél szöveg átlagos hasonlósága.
        
        Args:
            source_text: Forrás szöveg
            target_texts: Cél szövegek listája
            
        Returns:
            float: Átlagos hasonlósági score 0 és 1 között
        """
        if not source_text or not target_texts:
            return 0.0
        
        try:
            # Forrás embedding
            source_embedding = self.model.encode([source_text])[0]
            
            # Cél embeddings
            target_embeddings = self.model.encode(target_texts)
            
            # Minden cél szöveggel való hasonlóság
            similarities = []
            for target_emb in target_embeddings:
                sim = cosine_similarity(
                    source_embedding.reshape(1, -1),
                    target_emb.reshape(1, -1)
                )[0][0]
                similarities.append(max(0.0, min(1.0, sim)))
            
            # Átlag visszaadása
            return float(np.mean(similarities)) if similarities else 0.0
            
        except Exception as e:
            logger.error(f"Hiba az átlagos hasonlóság számításakor: {e}")
            return 0.0
    
    def compute_weighted_similarity(self, 
                                   text1: str, 
                                   text2: str,
                                   weight_semantic: float = 0.7,
                                   weight_lexical: float = 0.3) -> float:
        """
        Kombinált hasonlóság: szemantikus + lexikális (szó átfedés).
        
        Args:
            text1: Első szöveg
            text2: Második szöveg
            weight_semantic: Szemantikus hasonlóság súlya (0-1)
            weight_lexical: Lexikális hasonlóság súlya (0-1)
            
        Returns:
            float: Kombinált hasonlósági score 0 és 1 között
        """
        # Szemantikus hasonlóság
        semantic_sim = self.compute_similarity(text1, text2)
        
        # Lexikális hasonlóság (Jaccard index szavakon)
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            lexical_sim = 0.0
        else:
            intersection = len(words1.intersection(words2))
            union = len(words1.union(words2))
            lexical_sim = intersection / union if union > 0 else 0.0
        
        # Súlyozott kombináció
        combined_sim = (semantic_sim * weight_semantic + 
                       lexical_sim * weight_lexical)
        
        return float(combined_sim)


# Globális instance (singleton pattern)
_similarity_calculator: Optional[SemanticSimilarityCalculator] = None


def get_similarity_calculator() -> SemanticSimilarityCalculator:
    """
    Globális SemanticSimilarityCalculator instance-t ad vissza.
    Lazy initialization - csak akkor töltődik be, amikor először használjuk.
    """
    global _similarity_calculator
    if _similarity_calculator is None:
        _similarity_calculator = SemanticSimilarityCalculator()
    return _similarity_calculator


def calculate_semantic_similarity(text1: str, text2: str) -> float:
    """
    Kényelmi függvény: két szöveg szemantikus hasonlóságát számítja ki.
    
    Args:
        text1: Első szöveg
        text2: Második szöveg
        
    Returns:
        float: Hasonlósági score 0 és 1 között
    """
    calculator = get_similarity_calculator()
    return calculator.compute_similarity(text1, text2)


def get_similarity_calculator() -> SemanticSimilarityCalculator:
    """
    Get global singleton instance of SemanticSimilarityCalculator.
    
    OPTIMIZATION: Reuses same model instance across all tests to avoid reloading.
    
    Returns:
        SemanticSimilarityCalculator: Singleton instance
    """
    global _global_similarity_calculator
    
    if _global_similarity_calculator is None:
        print(" Initializing global SemanticSimilarityCalculator...")
        _global_similarity_calculator = SemanticSimilarityCalculator()
        print(" SemanticSimilarityCalculator ready")
    
    return _global_similarity_calculator


def cleanup_similarity_calculator():
    """
    Cleanup global similarity calculator instance.
    Call this at the end of testing to free up resources.
    """
    global _global_similarity_calculator
    _global_similarity_calculator = None
    print(" SemanticSimilarityCalculator cleaned up")


# Teszt példák
if __name__ == "__main__":
    print(" Szemantikus Hasonlóság Teszt\n")
    
    calculator = SemanticSimilarityCalculator()
    
    # Magyar példák
    print("=" * 60)
    print("MAGYAR NYELV TESZTEK")
    print("=" * 60)
    
    text1_hu = "Az AI területén jelentős fejlődés történt az elmúlt években."
    text2_hu = "A mesterséges intelligencia gyorsan fejlődik mostanában."
    text3_hu = "Ma szép idő van, süt a nap."
    
    sim_hu_similar = calculator.compute_similarity(text1_hu, text2_hu)
    sim_hu_different = calculator.compute_similarity(text1_hu, text3_hu)
    
    print(f"\n1. Hasonló mondatok:")
    print(f"   Mondat 1: {text1_hu}")
    print(f"   Mondat 2: {text2_hu}")
    print(f"   Hasonlóság: {sim_hu_similar:.4f}")
    
    print(f"\n2. Különböző mondatok:")
    print(f"   Mondat 1: {text1_hu}")
    print(f"   Mondat 2: {text3_hu}")
    print(f"   Hasonlóság: {sim_hu_different:.4f}")
    
    # Angol példák
    print("\n" + "=" * 60)
    print("ANGOL NYELV TESZTEK")
    print("=" * 60)
    
    text1_en = "Artificial intelligence has made significant progress in recent years."
    text2_en = "AI technology is rapidly advancing nowadays."
    text3_en = "The weather is nice today, the sun is shining."
    
    sim_en_similar = calculator.compute_similarity(text1_en, text2_en)
    sim_en_different = calculator.compute_similarity(text1_en, text3_en)
    
    print(f"\n1. Similar sentences:")
    print(f"   Sentence 1: {text1_en}")
    print(f"   Sentence 2: {text2_en}")
    print(f"   Similarity: {sim_en_similar:.4f}")
    
    print(f"\n2. Different sentences:")
    print(f"   Sentence 1: {text1_en}")
    print(f"   Sentence 2: {text3_en}")
    print(f"   Similarity: {sim_en_different:.4f}")
    
    # Többnyelvű teszt (angol-magyar)
    print("\n" + "=" * 60)
    print("TÖBBNYELVŰ TESZT (Magyar-Angol)")
    print("=" * 60)
    
    sim_cross_lang = calculator.compute_similarity(text1_hu, text1_en)
    print(f"\n Magyar: {text1_hu}")
    print(f" Angol:  {text1_en}")
    print(f" Cross-language hasonlóság: {sim_cross_lang:.4f}")
    
    print("\n Tesztek befejezve!")
