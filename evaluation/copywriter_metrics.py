"""
Copywriter Agent Evaluation Metrics
Copywriter ügynök értékelési metrikák

OPTIMIZATION: Singleton pattern for BERT sentiment models to avoid reloading
"""

import json
import re
from typing import Dict, List, Any, Optional, Tuple, Set
from dataclasses import dataclass
from datetime import datetime
import textstat
from collections import Counter
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from semantic_similarity import SemanticSimilarityCalculator

# Global sentiment models cache - OPTIMIZATION
_global_sentiment_models = {}
_global_sentiment_initialized = False


def _get_global_sentiment_models(device: int = -1) -> dict:
    """
    Get or initialize global sentiment models (singleton pattern).
    
    OPTIMIZATION: Reuses same BERT models across all tests to avoid reloading.
    
    Args:
        device: Device to use (0 for GPU, -1 for CPU)
        
    Returns:
        dict: Dictionary with sentiment models for each language
    """
    global _global_sentiment_models, _global_sentiment_initialized
    
    if not _global_sentiment_initialized:
        print("Initializing global sentiment models...")
        
        try:
            # Magyar BERT model
            hu_model_name = "NYTK/sentiment-ohb3-hubert-hungarian"
            _global_sentiment_models['hungarian'] = pipeline(
                "sentiment-analysis",
                model=hu_model_name,
                tokenizer=hu_model_name,
                device=device,
                truncation=True,
                max_length=512
            )
            print(f"Hungarian sentiment model loaded")
        except Exception as e:
            print(f"Hungarian sentiment model failed: {e}")
            _global_sentiment_models['hungarian'] = None
        
        try:
            # Angol BERT model
            en_model_name = "distilbert-base-uncased-finetuned-sst-2-english"
            _global_sentiment_models['english'] = pipeline(
                "sentiment-analysis",
                model=en_model_name,
                tokenizer=en_model_name,
                device=device,
                truncation=True,
                max_length=512
            )
            print(f"English sentiment model loaded")
        except Exception as e:
            print(f"English sentiment model failed: {e}")
            _global_sentiment_models['english'] = None
        
        _global_sentiment_initialized = True
        print("Global sentiment models ready")
    
    return _global_sentiment_models


def cleanup_sentiment_models():
    """
    Cleanup global sentiment models.
    Call this at the end of testing to free up resources.
    """
    global _global_sentiment_models, _global_sentiment_initialized
    _global_sentiment_models = {}
    _global_sentiment_initialized = False
    print("Global sentiment models cleaned up")


# NLTK letöltések (első futtatáskor szükséges)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/wordnet')
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    print("NLTK adatok letöltése...")
    nltk.download('punkt')
    nltk.download('wordnet')
    nltk.download('averaged_perceptron_tagger')
    
# Újabb NLTK verzióhoz szükséges adatok letöltése
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("NLTK punkt_tab letöltése...")
    nltk.download('punkt_tab')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    print("NLTK POS tagger (eng) letöltése...")
    nltk.download('averaged_perceptron_tagger_eng')


@dataclass
class CopywriterMetrics:
    """Copywriter metrikák adatstruktúrája"""
    research_utilization: float  # 0-1 között
    content_coherence: float  # 0-1 között
    writing_quality: float  # 0-1 között
    readability_score: float  # 0-1 között
    engagement_potential: float  # 0-1 között
    format_compliance: float  # 0-1 között
    overall_score: float  # 0-1 között
    evaluation_details: Dict[str, Any]


class CopywriterEvaluator:
    """Copywriter ügynök értékelője
    
    """
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        
        # GPU detektálás
        self.device = 0 if torch.cuda.is_available() else -1
        device_name = "GPU" if self.device == 0 else "CPU"
        print(f"Sentiment analysis fut {device_name}-n")
        
        # BERT sentiment modellek inicializálása (globális cache)
        self.sentiment_models = _get_global_sentiment_models(self.device)
        
        # Szemantikus hasonlóság számító
        self.similarity_calculator = SemanticSimilarityCalculator()
        
        # POS tag súlyok - tartalmi szavak prioritizálása
        self.pos_weights = {
            'NN': 1.0,    # Főnév (singular)
            'NNS': 1.0,   # Főnév (plural)
            'NNP': 1.2,   # Tulajdonnév (singular) - még fontosabb
            'NNPS': 1.2,  # Tulajdonnév (plural)
            'VB': 0.9,    # Ige (base form)
            'VBD': 0.9,   # Ige (past tense)
            'VBG': 0.9,   # Ige (gerund/present participle)
            'VBN': 0.9,   # Ige (past participle)
            'VBP': 0.9,   # Ige (non-3rd person singular present)
            'VBZ': 0.9,   # Ige (3rd person singular present)
            'JJ': 0.7,    # Melléknév
            'JJR': 0.7,   # Melléknév (comparative)
            'JJS': 0.7,   # Melléknév (superlative)
            'RB': 0.4,    # Határozószó (kevésbé fontos)
            'RBR': 0.4,   # Határozószó (comparative)
            'RBS': 0.4,   # Határozószó (superlative)
        }
        
        # Platform-specifikus követelmények
        self.platform_requirements = {
            'blog': {
                'min_length': 500,
                'max_length': 10000,
                'required_elements': ['title', 'headers', 'paragraphs'],
                'optimal_readability': 70  # Flesch Reading Ease SCORE
            },
            'linkedin': {
                'min_length': 300,
                'max_length': 2000,
                'required_elements': ['call_to_action', 'hashtags'],
                'optimal_readability': 70
            }
        }
        
        # Engagement kulcsszavak (magyar és angol)
        self.engagement_words = [
            # Angol engagement szavak
            'discover', 'learn', 'amazing', 'incredible', 'essential',
            'important', 'breakthrough', 'innovative', 'transform',
            'revolutionize', 'game-changing', 'must-know', 'exclusive',
            'proven', 'effective', 'powerful', 'ultimate', 'best', 'new',
            'exciting', 'outstanding', 'remarkable', 'extraordinary',
            
            # Magyar engagement szavak
            'fedezd', 'tanulj', 'megtanulj', 'csodálatos', 'hihetetlen', 'nélkülözhetetlen',
            'fontos', 'lényeges', 'kulcsfontosságú', 'áttörés', 'innovatív', 'újító',
            'forradalmi', 'megváltoztat', 'átalakít', 'hatékony', 'eredményes',
            'bizonyított', 'kipróbált', 'erős', 'hatásos', 'legjobb', 'új', 'legújabb',
            'izgalmas', 'kiváló', 'kiemelkedő', 'rendkívüli', 'fantasztikus',
            'különleges', 'egyedülálló', 'exkluzív', 'titkos', 'rejtett',
            'garantált', 'sikeres', 'megbízható', 'professzionális'
        ]
        
        # Kérdő szavak (engagement növelő, magyar és angol)
        self.question_words = [
            # Angol kérdő szavak
            'what', 'why', 'how', 'when', 'where', 'who', 'which',
            
            # Magyar kérdő szavak
            'mi', 'mit', 'miért', 'hogyan', 'hogy', 'mikor', 'amikor',
            'hol', 'ahol', 'ki', 'kik', 'kit', 'kinek', 'melyik',
            'milyen', 'mennyi', 'hány', 'vajon', 'talán'
        ]
        
        # Stop szavak (magyar és angol kötőszavak és gyakori szavak)
        self.stop_words = {
            # Magyar stop szavak
            'a', 'az', 'és', 'de', 'vagy', 'hogy', 'van', 'volt', 'egy', 'ez', 'azt', 'ezt',
            'amely', 'ami', 'mivel', 'után', 'alatt', 'között', 'előtt', 'mellett', 'nélkül',
            'által', 'számára', 'szerint', 'során', 'ellen', 'felé', 'körül', 'között', 'közül',
            'mint', 'csak', 'már', 'még', 'is', 'sem', 'se', 'nem', 'igen', 'igen', 'majd',
            'itt', 'ott', 'ahol', 'amikor', 'amíg', 'mert', 'hiszen', 'tehát', 'így', 'úgy',
            'minden', 'semmi', 'valami', 'valaki', 'senki', 'bárki', 'bárhol', 'bárhogy',
            'lehet', 'lesz', 'lett', 'lenne', 'legyen', 'való', 'lévő', 'levő',
            
            # Angol stop szavak
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before', 'after',
            'above', 'below', 'out', 'off', 'down', 'under', 'again', 'further', 'then',
            'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both',
            'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
            'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
            'just', 'don', 'should', 'now', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'shall', 'this', 'that', 'these', 'those',
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
            'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her',
            'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs',
            'themselves', 'what', 'which', 'who', 'whom', 'whose', 'whoever', 'whatever',
            'whichever', 'if', 'because', 'as', 'until', 'while', 'although', 'though',
            'since', 'unless', 'whether'
        }
        
        # Nyelv-specifikus szókészletek
        self.language_specific = {
            'hungarian': {
                'indicators': {'a', 'az', 'és', 'hogy', 'van', 'volt', 'egy', 'ez', 'azt', 'ezt', 'amely', 'ami'},
                'engagement_words': [
                    'fedezd', 'tanulj', 'megtanulj', 'csodálatos', 'hihetetlen', 'nélkülözhetetlen',
                    'fontos', 'lényeges', 'kulcsfontosságú', 'áttörés', 'innovatív', 'újító',
                    'forradalmi', 'megváltoztat', 'átalakít', 'hatékony', 'eredményes',
                    'bizonyított', 'kipróbált', 'erős', 'hatásos', 'legjobb', 'új', 'legújabb',
                    'izgalmas', 'kiváló', 'kiemelkedő', 'rendkívüli', 'fantasztikus',
                    'különleges', 'egyedülálló', 'exkluzív', 'titkos', 'rejtett',
                    'garantált', 'sikeres', 'megbízható', 'professzionális'
                ],
                'question_words': [
                    'mi', 'mit', 'miért', 'hogyan', 'hogy', 'mikor', 'amikor',
                    'hol', 'ahol', 'ki', 'kik', 'kit', 'kinek', 'melyik',
                    'milyen', 'mennyi', 'hány', 'vajon', 'talán'
                ],
                'cta_words': [
                    'fedezd fel', 'tanulj meg', 'tudj meg', 'olvass tovább', 'kattints', 'látogass',
                    'töltsd le', 'iratkozz fel', 'követe', 'oszd meg', 'kommentálj', 'csatlakozz',
                    'próbáld ki', 'kezdd el', 'szerezd meg', 'vásárold meg', 'rendeld meg', 
                    'kapcsolatfelvétel', 'hívj', 'írj', 'jelentkezz', 'regisztrálj'
                ],
                'personal_words': [
                    'én', 'nekem', 'engem', 'mi', 'nekünk', 'minket', 'te', 'neked', 'téged',
                    'ti', 'nektek', 'titeket', 'az én', 'a mi', 'a te', 'a ti',
                    'saját', 'sajátom', 'sajátunk', 'sajátod', 'sajátotok'
                ],
                'professional_words': [
                    'kutatás', 'elemzés', 'tanulmány', 'adat', 'bizonyíték',
                    'eredmény', 'következtetés', 'módszertan', 'megközelítés', 'vizsgálat',
                    'felmérés', 'statisztika', 'kísérlet', 'hipotézis', 'feltételezés',
                    'értékelés', 'mérés', 'megfigyelés', 'dokumentáció', 'jelentés'
                ],
                'transition_words': [
                    'azonban', 'ezért', 'továbbá', 'ráadásul', 'emellett',
                    'következésképpen', 'ugyanakkor', 'hasonlóan', 'másrészt',
                    'mindazonáltal', 'ennek ellenére', 'végül', 'összefoglalva'
                ]
            },
            'english': {
                'indicators': {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'},
                'engagement_words': [
                    'discover', 'learn', 'amazing', 'incredible', 'essential',
                    'important', 'breakthrough', 'innovative', 'transform',
                    'revolutionize', 'game-changing', 'must-know', 'exclusive',
                    'proven', 'effective', 'powerful', 'ultimate', 'best', 'new',
                    'exciting', 'outstanding', 'remarkable', 'extraordinary'
                ],
                'question_words': [
                    'what', 'why', 'how', 'when', 'where', 'who', 'which'
                ],
                'cta_words': [
                    'discover', 'learn', 'find out', 'read more', 'click', 'visit', 
                    'download', 'subscribe', 'follow', 'share', 'comment', 'join',
                    'try', 'start', 'get', 'buy', 'order', 'contact', 'call'
                ],
                'personal_words': [
                    'i', 'my', 'me', 'we', 'our', 'you', 'your'
                ],
                'professional_words': [
                    'research', 'analysis', 'study', 'data', 'evidence', 
                    'findings', 'conclusion', 'methodology', 'approach', 'investigation',
                    'survey', 'statistics', 'results', 'experiment', 'hypothesis'
                ],
                'transition_words': [
                    'however', 'therefore', 'furthermore', 'moreover', 
                    'additionally', 'consequently', 'meanwhile', 'similarly'
                ]
            }
        }
    
    def _init_sentiment_models(self):
        """BERT sentiment modellek inicializálása"""
        try:
            print("Sentiment modellek betöltése...")
            
            # Magyar sentiment model
            self.sentiment_models['hungarian'] = pipeline(
                "sentiment-analysis",
                model="NYTK/sentiment-ohb3-hubert-hungarian",
                device=self.device,
                truncation=True,
                max_length=512
            )
            
            # Angol/multilingual sentiment model
            self.sentiment_models['english'] = pipeline(
                "sentiment-analysis",
                model="nlptown/bert-base-multilingual-uncased-sentiment",
                device=self.device,
                truncation=True,
                max_length=512
            )
            
            print("Sentiment modellek sikeresen betöltve")
        except Exception as e:
            print(f"Hiba a sentiment modellek betöltése során: {e}")
            print("Fallback: alapértelmezett sentiment analízis használata")
            self.sentiment_models = None
    
    def _analyze_sentiment_bert(self, text: str, language: str) -> Dict[str, float]:
        """
        BERT alapú sentiment analízis chunkolással
        
        Args:
            text: A vizsgálandó szöveg
            language: 'hungarian' vagy 'english'
            
        Returns:
            Dict[str, float]: {'pos': pozitív_pontszám, 'neg': negatív_pontszám, 'neu': semleges_pontszám}
        """
        if not self.sentiment_models:
            # Fallback ha nem sikerült betölteni a modelleket
            return {'pos': 0.5, 'neg': 0.3, 'neu': 0.2}
        
        # Szöveg chunkolása mondatokra
        sentences = sent_tokenize(text)
        
        if not sentences:
            return {'pos': 0.5, 'neg': 0.3, 'neu': 0.2}
        
        # Chunk méret: max 3 mondat egyszerre (hogy ne lépjük túl a 512 token limitet)
        chunk_size = 3
        chunks = []
        
        for i in range(0, len(sentences), chunk_size):
            chunk = ' '.join(sentences[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        if not chunks:
            return {'pos': 0.5, 'neg': 0.3, 'neu': 0.2}
        
        # Sentiment analízis chunkonként
        sentiment_pipeline = self.sentiment_models.get(language, self.sentiment_models['english'])
        
        try:
            # Explicit truncation és max_length beállítás minden chunk-nál
            results = sentiment_pipeline(chunks, truncation=True, max_length=512)
            
            # Magyar model esetén (3 osztály: LABEL_0=negative, LABEL_1=neutral, LABEL_2=positive)
            if language == 'hungarian':
                pos_scores = []
                neg_scores = []
                neu_scores = []
                
                for result in results:
                    label = result['label']
                    score = result['score']
                    
                    if label == 'LABEL_2':  # Pozitív
                        pos_scores.append(score)
                        neg_scores.append(0)
                        neu_scores.append(1 - score)
                    elif label == 'LABEL_0':  # Negatív
                        neg_scores.append(score)
                        pos_scores.append(0)
                        neu_scores.append(1 - score)
                    elif label == 'LABEL_1':  # Semleges
                        neu_scores.append(score)
                        pos_scores.append((1 - score) / 2)
                        neg_scores.append((1 - score) / 2)
                
                return {
                    'pos': np.mean(pos_scores) if pos_scores else 0.33,
                    'neg': np.mean(neg_scores) if neg_scores else 0.33,
                    'neu': np.mean(neu_scores) if neu_scores else 0.33
                }
            
            # Angol model esetén (POSITIVE/NEGATIVE labels)
            else:
                pos_scores = []
                neg_scores = []
                
                for result in results:
                    label = result['label']
                    score = result['score']
                    
                    if label == 'POSITIVE':
                        pos_scores.append(score)
                        neg_scores.append(1 - score)
                    elif label == 'NEGATIVE':
                        neg_scores.append(score)
                        pos_scores.append(1 - score)
                    else:
                        # Ha valami más label jönne (nem várható)
                        print(" Ismeretlen label a sentiment analízis eredményben")
                
                avg_pos = np.mean(pos_scores) if pos_scores else 0.5
                avg_neg = np.mean(neg_scores) if neg_scores else 0.5
                
                # Semleges pontszám: ami nem egyértelműen pozitív vagy negatív
                # Ha a pozitív és negatív közel azonos, akkor magas a semleges
                avg_neu = 1 - (abs(avg_pos - avg_neg))
                
                # Normalizálás, hogy összesen 1.0 legyen
                total = avg_pos + avg_neg + avg_neu
                if total > 0:
                    avg_pos /= total
                    avg_neg /= total
                    avg_neu /= total
                
                return {
                    'pos': max(0, min(1, avg_pos)),
                    'neg': max(0, min(1, avg_neg)),
                    'neu': max(0, min(1, avg_neu))
                }
                
        except Exception as e:
            print(f" Sentiment analízis hiba: {e}")
            return {'pos': 0.5, 'neg': 0.3, 'neu': 0.2}
    
    def _detect_language(self, text: str) -> str:
        """
        Automatikus nyelv-detektálás magyar és angol között
        
        Args:
            text: A vizsgálandó szöveg
            
        Returns:
            str: 'hungarian' vagy 'english'
        """
        text_lower = text.lower()
        words = word_tokenize(text_lower)
        
        # Pontszámok számítása minden nyelvre
        scores = {}
        
        for lang, lang_data in self.language_specific.items():
            score = 0
            indicators = lang_data['indicators']
            
            # Indikátor szavak számolása
            for word in words:
                if word in indicators:
                    score += 1
            
            # Normalizálás a szöveg hosszához
            scores[lang] = score / len(words) if words else 0
        
        # A legnagyobb pontszámú nyelv visszaadása
        detected_lang = max(scores, key=scores.get)
        
        # Ha nincs egyértelmű győztes, alapértelmezett: angol
        if scores[detected_lang] == 0:
            return 'english'
            
        return detected_lang
    
    def _extract_content_words_with_pos(self, text: str) -> Dict[str, float]:
        """
        Tartalmi szavak kinyerése POS tagging alapján súlyozással
        
        Args:
            text: A vizsgálandó szöveg
            
        Returns:
            Dict[str, float]: {lemmatizált_szó: súly} dictionary
        """
        tokens = word_tokenize(text.lower())
        # POS tagging
        pos_tags = pos_tag(tokens)
        
        content_words = {}
        
        for word, pos in pos_tags:
            # Stop szavak és rövid szavak kiszűrése
            if word in self.stop_words or len(word) <= 2:
                continue
            
            # POS alapú súly
            weight = self.pos_weights.get(pos, 0.3)  # Alapértelmezett súly más szófajoknak
            
            # Ha a súly jelentős (tartalmi szó), hozzáadjuk
            if weight >= 0.4:  # Csak a fontosabb szófajok
                lemma = self.lemmatizer.lemmatize(word)
                # Ha már van a szótárban, a nagyobb súlyt tartjuk meg
                if lemma in content_words:
                    content_words[lemma] = max(content_words[lemma], weight)
                else:
                    content_words[lemma] = weight
        
        return content_words
    
    def _get_language_specific_words(self, text: str, word_type: str) -> List[str]:
        """
        Nyelv-specifikus szavak lekérése
        
        Args:
            text: A szöveg, amelyből a nyelvet detektáljuk
            word_type: A szótípus ('engagement_words', 'question_words', stb.)
            
        Returns:
            List[str]: A megfelelő nyelv szavai
        """
        detected_lang = self._detect_language(text)
        return self.language_specific[detected_lang].get(word_type, [])
    
    def evaluate_content(self, 
                        content: str,
                        content_type: str,  # 'blog' vagy 'linkedin'
                        research_reports: List[Dict[str, Any]],
                        title: str = "") -> CopywriterMetrics:
        """
        Copywriter tartalom teljes értékelése
        
        Args:
            content: A generált tartalom
            content_type: Tartalom típusa ('blog' vagy 'linkedin')
            research_reports: Felhasznált kutatási jelentések
            title: A tartalom címe
        
        Returns:
            CopywriterMetrics: Értékelési metrikák
        """
        
        # Kutatási anyag felhasználásának értékelése
        try:
            research_utilization = self._evaluate_research_utilization(content, research_reports)
        except Exception as e:
            print(f" HIBA [research_utilization]: {e}")
            research_utilization = 0.0
        
        # Tartalmi koherencia értékelése
        try:
            content_coherence = self._evaluate_content_coherence(content)
        except Exception as e:
            print(f" HIBA [content_coherence]: {e}")
            content_coherence = 0.0
        
        # Írási minőség értékelése
        try:
            writing_quality = self._evaluate_writing_quality(content)
        except Exception as e:
            print(f" HIBA [writing_quality]: {e}")
            writing_quality = 0.0
        
        # Olvashatóság értékelése
        try:
            readability_score = self._evaluate_readability(content)
        except Exception as e:
            print(f" HIBA [readability_score]: {e}")
            readability_score = 0.0
        
        # Engagement potenciál értékelése
        try:
            engagement_potential = self._evaluate_engagement_potential(content, content_type)
        except Exception as e:
            print(f" HIBA [engagement_potential]: {e}")
            engagement_potential = 0.0
        
        # Formátum megfelelőség értékelése
        try:
            format_compliance = self._evaluate_format_compliance(content, content_type, title)
        except Exception as e:
            print(f" HIBA [format_compliance]: {e}")
            format_compliance = 0.0
        
        # Információ pontosság értékelése
        # Összesített pontszám
        overall_score = self._calculate_overall_score(
            research_utilization, content_coherence, writing_quality,
            readability_score, engagement_potential, format_compliance
        )
        
        evaluation_details = {
            'evaluation_timestamp': datetime.now().isoformat(),
            'content_type': content_type,
            'content_length': len(content),
            'word_count': len(content.split()),
            'sentence_count': len(sent_tokenize(content)),
            'paragraph_count': len([p for p in content.split('\n\n') if p.strip()]),
            'detailed_scores': {
                'research_utilization': research_utilization,
                'content_coherence': content_coherence,
                'writing_quality': writing_quality,
                'readability_score': readability_score,
                'engagement_potential': engagement_potential,
                'format_compliance': format_compliance
            }
        }
        
        return CopywriterMetrics(
            research_utilization=research_utilization,
            content_coherence=content_coherence,
            writing_quality=writing_quality,
            readability_score=readability_score,
            engagement_potential=engagement_potential,
            format_compliance=format_compliance,
            overall_score=overall_score,
            evaluation_details=evaluation_details
        )
    
    def _evaluate_research_utilization(self, content: str, research_reports: List[Dict[str, Any]]) -> float:
        """
        Kutatási anyag felhasználásának értékelése
        
        Három komponens:
        1. Szemantikus hasonlóság (50%) - BERT-alapú jelentésbeli hasonlóság
        2. TF-IDF alapú kulcsszó átfedés (25%)
        3. POS-alapú súlyozott tartalmi szó átfedés (25%)
        """
        if not research_reports:
            print(" FIGYELMEZTETÉS [research_utilization]: Nincs elérhető kutatási anyag")
            return 0.0
        
        content_lower = content.lower()
        
        # Kutatási jelentések szövegeinek összegyűjtése
        report_texts = [report.get('report', '') for report in research_reports]
        
        # ============================================================
        # 1. SZEMANTIKUS HASONLÓSÁG
        # ============================================================
        semantic_scores = []
        for report in research_reports:
            report_text = report.get('report', '')
            if report_text:
                try:
                    # Szemantikus hasonlóság számítása research report -> copywriter content
                    similarity = self.similarity_calculator.compute_similarity(
                        report_text, content
                    )
                    semantic_scores.append(similarity)
                except Exception as e:
                    print(f" HIBA [semantic_similarity]: {e}")
                    semantic_scores.append(0.0)
            else:
                semantic_scores.append(0.0)
        
        avg_semantic_similarity = sum(semantic_scores) / len(semantic_scores) if semantic_scores else 0.0
        
        # ============================================================
        # 2. TF-IDF ALAPÚ KULCSSZÓ EXTRAKCIÓ 
        # ============================================================
        avg_tfidf = 0.0
        if report_texts and any(report_texts):
            try:
                # TF-IDF vectorizer inicializálása
                vectorizer = TfidfVectorizer(
                    max_features=100,
                    stop_words=list(self.stop_words),
                    ngram_range=(1, 2),  # Uni-gramok és bi-gramok
                    min_df=1,
                    lowercase=True
                )
                
                # TF-IDF mátrix generálása
                tfidf_matrix = vectorizer.fit_transform(report_texts)
                feature_names = vectorizer.get_feature_names_out()
                
                # ÖSSZES dokumentum TF-IDF értékeinek összesítése
                # Minden szóra vesszük a maximális TF-IDF értéket az összes dokumentumból
                max_tfidf_scores = np.max(tfidf_matrix.toarray(), axis=0)
                
                # Top 10 kulcsszó az ÖSSZES jelentésre nézve
                top_indices = np.argsort(max_tfidf_scores)[-10:]
                top_keywords = [feature_names[i] for i in top_indices if max_tfidf_scores[i] > 0]
                
                print(f" Top 10 kulcsszó az ÖSSZES jelentésből: {top_keywords}")
                
                # Ellenőrizzük, hány kulcsszó jelenik meg a content-ben
                found_keywords = sum(1 for keyword in top_keywords if keyword.lower() in content_lower)
                
                if top_keywords:
                    avg_tfidf = found_keywords / len(top_keywords)
                    print(f" TF-IDF találatok: {found_keywords}/{len(top_keywords)} = {avg_tfidf:.2%}")
                else:
                    avg_tfidf = 0.0
                        
            except Exception as e:
                print(f" HIBA [tfidf_calculation]: {e}")
                avg_tfidf = 0.0
        
       
        combined_score = (
            avg_semantic_similarity * 0.75 +
            avg_tfidf * 0.25
            
        )
        
        return combined_score
    
    def _evaluate_content_coherence(self, content: str) -> float:
        """
        Tartalmi koherencia értékelése - JAVÍTOTT verzió
        
        Két fő komponens:
        1. Anaforikus hivatkozások (10%) - this, these, such stb.
        2. Téma-konzisztencia (90%) - top kulcsszavak eloszlása
        """
        try:
            sentences = sent_tokenize(content)
        except Exception as e:
            print(f" HIBA [sentence_tokenize]: {e}")
            return 0.0
        
        if len(sentences) < 2:
            print(" FIGYELMEZTETÉS [content_coherence]: Túl kevés mondat (<2)")
            return 0.0
        
        
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
        
        if len(paragraphs) < 2:
            print(" FIGYELMEZTETÉS [content_coherence]: Túl kevés bekezdés (<2)")
            return 0.0
        
        # 1. ANAFORIKUS HIVATKOZÁSOK (10%)
        # "This", "These", "Such" kezdetű mondatok - korábbi tartalomra hivatkoznak
        # Magyar és angol anaforikus szavak
        anaphora_words = [
            # Angol
            'this', 'these', 'those', 'such', 'that', 'it',
            # Magyar
            'ez', 'ezek', 'az', 'azok', 'olyan', 'ilyen', 'ezen', 'azon', 'ezt', 'azt'
        ]
        anaphora_count = 0
        
        for sent in sentences:
            sent_lower = sent.lower().strip()
            # Mondat elején vagy bekezdés elején álló anaforikus szavak
            for word in anaphora_words:
                if sent_lower.startswith(word + ' '):
                    anaphora_count += 1
                    break
        
        # Elvárás: ~10% mondatok használjon anaforikus hivatkozást
        anaphora_score = min(anaphora_count / (len(sentences) * 0.1), 1.0)

        # 2. TÉMAKONSISZTENCIA (90%)
        # A top 10 kulcsszó hány bekezdésben jelenik meg?
        try:
            words = word_tokenize(content.lower())
            word_freq = Counter(words)
            
            meaningful_words = {word: freq for word, freq in word_freq.items() 
                              if word not in self.stop_words and len(word) > 3}
            
            if meaningful_words:
                # Top 10 leggyakoribb kulcsszó
                top_10_words = set([word for word, _ in sorted(meaningful_words.items(), 
                                                               key=lambda x: x[1], 
                                                               reverse=True)[:10]])
                
                # Hány bekezdésben jelennek meg a top kulcsszavak?
                paragraphs_with_key_words = 0
                for paragraph in paragraphs:
                    para_words = set(word_tokenize(paragraph.lower()))
                    if top_10_words.intersection(para_words):
                        paragraphs_with_key_words += 1
                
                topic_consistency = paragraphs_with_key_words / len(paragraphs)
            else:
                topic_consistency = 0
        except Exception as e:
            print(f" HIBA [topic_consistency]: {e}")
            topic_consistency = 0.0
        
        # Kombinált pontszám: 10% anaforikus + 90% téma-konzisztencia
        return (anaphora_score * 0.1 + topic_consistency * 0.9)
    
    def _evaluate_writing_quality(self, content: str) -> float:
        """Írási minőség értékelése"""
        try:
            # Mondat hossz variabilitás
            sentences = sent_tokenize(content)
            if len(sentences) < 2:
                print(" FIGYELMEZTETÉS [writing_quality]: Túl kevés mondat (<2)")
                return 0.0
            
            sentence_lengths = [len(word_tokenize(sentence)) for sentence in sentences]
            avg_length = sum(sentence_lengths) / len(sentence_lengths)
            length_variance = sum((length - avg_length) ** 2 for length in sentence_lengths) / len(sentence_lengths)
            
            # Optimális mondat hossz: 15-20 szó
            length_score = 1.0 if 15 <= avg_length <= 20 else max(0, 1 - abs(avg_length - 17.5) / 10)
            variety_score = min(length_variance / 50, 1.0)  # Variabilitás pozitív
            
            # Ismétlődő szavak elkerülése
            words = word_tokenize(content.lower())
            unique_words = len(set(words))
            repetition_score = unique_words / len(words) if words else 0
            
            
            return (length_score * 0.33 + variety_score * 0.34 + 
                    repetition_score * 0.33)
        except Exception as e:
            print(f" HIBA [writing_quality]: {e}")
            return 0.0
    
    def _evaluate_readability(self, content: str) -> float:
        """Olvashatóság értékelése"""
        # Flesch Reading Ease pontszám
        try:
            flesch_score = textstat.flesch_reading_ease(content)
            # 60-70 közötti pontszám optimális (közepes nehézség)
            if 60 <= flesch_score <= 70:
                readability_score = 1.0
            else:
                readability_score = max(0, 1 - abs(flesch_score - 65) / 35)
        except Exception as e:
            print(f" HIBA [flesch_score]: {e}")
            readability_score = 0.0
        
        # Átlagos szóhossz
        try:
            words = word_tokenize(content)
            if words:
                avg_word_length = sum(len(word) for word in words) / len(words)
                # 4-8 karakter optimális
                word_length_score = 1.0 if 4 <= avg_word_length <= 8 else max(0, 1 - abs(avg_word_length - 5) / 3)
            else:
                word_length_score = 0
        except Exception as e:
            print(f" HIBA [word_length]: {e}")
            word_length_score = 0.0
        
        return (readability_score * 1 + word_length_score * 0) # A Fleash Reading Ease tartalmaz már szóhosszra utaló mértéket
    
    def _evaluate_engagement_potential(self, content: str, content_type: str) -> float:
        """Engagement potenciál értékelése - dinamikus nyelv-detektálás"""
        try:
            content_lower = content.lower()
            
            # Engagement szavak száma - nyelv-specifikus
            engagement_words = self._get_language_specific_words(content, 'engagement_words')
            engagement_count = sum(1 for word in engagement_words if word in content_lower)
            engagement_score = min(engagement_count / 5, 1.0)
            
            # Kérdések száma
            question_count = content.count('?')
            questions_score = min(question_count / 3, 1.0)
            
            # Érzelmi tónus - BERT alapú
            try:
                detected_lang = self._detect_language(content)
                sentiment_scores = self._analyze_sentiment_bert(content, detected_lang)
                # Pozitív sentiment jobb engagement-hez
                emotion_score = max(0, sentiment_scores['pos'] / (sentiment_scores['pos'] + sentiment_scores['neg'] + 1e-6))
            except Exception as e:
                print(f" HIBA [sentiment_analysis]: {e}")
                emotion_score = 0.0
            
            # Call-to-action jelenléte - nyelv-specifikus
            cta_words = self._get_language_specific_words(content, 'cta_words')
            cta_count = sum(1 for cta in cta_words if cta in content_lower)
            cta_score = min(cta_count / 2, 1.0)
            
            # Platform-specifikus faktok
            if content_type == 'linkedin':
                # Hashtag használat
                hashtag_count = content.count('#')
                hashtag_score = min(hashtag_count / 5, 1.0)
                
                # Személyes hang - nyelv-specifikus
                personal_words = self._get_language_specific_words(content, 'personal_words')
                personal_count = sum(1 for word in personal_words if word in content_lower)
                personal_score = min(personal_count / 10, 1.0)
                
                return (engagement_score * 0.0 + questions_score * 0.1 + emotion_score * 0.6 + 
                       cta_score * 0.1 + hashtag_score * 0.1 + personal_score * 0.1)
            else:
                # Blog esetén más súlyozás
                return (engagement_score * 0.0 + questions_score * 0.1 + 
                       emotion_score * 0.8 + cta_score * 0.1)
        except Exception as e:
            print(f" HIBA [engagement_potential]: {e}")
            return 0.0
    
    def _evaluate_format_compliance(self, content: str, content_type: str, title: str) -> float:
        """Formátum megfelelőség értékelése"""
        try:
            requirements = self.platform_requirements.get(content_type, {})
            
            # Hosszúság ellenőrzés
            content_length = len(content)
            min_length = requirements.get('min_length', 0)
            max_length = requirements.get('max_length', float('inf'))
            
            if min_length <= content_length <= max_length:
                length_score = 1.0
            else:
                if content_length < min_length:
                    length_score = content_length / min_length
                else:
                    length_score = max(0, 1 - (content_length - max_length) / max_length)
            
            # Struktúra ellenőrzés
            structure_score = 0
            structure_elements = 0
            required_elements = requirements.get('required_elements', [])
            
            for element in required_elements:
                if element == 'title' and title:
                    structure_elements += 1
                elif element == 'headers' and ('##' in content or '#' in content):
                    structure_elements += 1
                elif element == 'paragraphs' and len(content.split('\n\n')) > 1:
                    structure_elements += 1
                elif element == 'hashtags' and '#' in content:
                    structure_elements += 1
                elif element == 'call_to_action':
                    cta_indicators = ['?', '!', 'click', 'visit', 'learn', 'discover']
                    if any(indicator in content.lower() for indicator in cta_indicators):
                        structure_elements += 1
            
            if required_elements:
                structure_score = structure_elements / len(required_elements)
            else:
                structure_score = 1.0
            
            return (length_score * 0.6 + structure_score * 0.4)
        except Exception as e:
            print(f" HIBA [format_compliance]: {e}")
            return 0.0
    
    
    def _detect_contradictions(self, content: str) -> float:
        """
        Belső ellentmondások detektálása a szövegben
        
        Keres olyan mondatokat, amelyek ellentmondanak egymásnak
        """
        try:
            sentences = sent_tokenize(content)
            
            if len(sentences) < 2:
                return 1.0
            
            # Ellentmondást jelző szavak és kifejezések
            contradiction_patterns = {
                'strong': [  # Erős ellentmondások
                    'however', 'but', 'although', 'despite', 'nevertheless', 
                    'on the contrary', 'in contrast', 'conversely',
                    'azonban', 'de', 'ellenben', 'mégis', 'mindazonáltal',
                    'ezzel szemben', 'viszont', 'ugyanakkor'
                ],
                'negation': [  # Tagadás
                    'not', 'never', 'no', 'neither', 'nor', 'nothing',
                    'nem', 'soha', 'semmi', 'semmilyen', 'egyik sem'
                ]
            }
            
            # Számítás: hány mondatban van ellentmondás-jelző
            contradiction_count = 0
            negation_count = 0
            
            for sentence in sentences:
                sentence_lower = sentence.lower()
                
                # Erős ellentmondások
                if any(pattern in sentence_lower for pattern in contradiction_patterns['strong']):
                    contradiction_count += 1
                
                # Tagadások
                if any(pattern in sentence_lower for pattern in contradiction_patterns['negation']):
                    negation_count += 1
            
            # Túl sok ellentmondás = rossz
            # Normális: max 10-15% mondatok tartalmazzanak ellentmondást
            contradiction_ratio = contradiction_count / len(sentences)
            negation_ratio = negation_count / len(sentences)
            
            # Büntetés ha túl sok
            contradiction_penalty = 0
            if contradiction_ratio > 0.15:
                contradiction_penalty += (contradiction_ratio - 0.15) * 2
            
            if negation_ratio > 0.20:
                contradiction_penalty += (negation_ratio - 0.20) * 1.5
            
            return max(0, 1 - contradiction_penalty)
        except Exception as e:
            print(f" HIBA [detect_contradictions]: {e}")
            return 0.0
    
    
    def _calculate_overall_score(self, research_utilization: float, content_coherence: float,
                               writing_quality: float, readability_score: float,
                               engagement_potential: float, format_compliance: float) -> float:
        """
        Összesített pontszám számítása
        
        Súlyok:
        - research_utilization: 25% (kutatási anyag felhasználása)
        - content_coherence: 10% (tartalom koherencia)
        - writing_quality: 15% (írás minőség)
        - readability_score: 15% (olvashatóság)
        - engagement_potential: 25% (engagement potenciál)
        - format_compliance: 10% (formátum megfelelés)
        """
        weights = {
            'research_utilization': 0.35,
            'content_coherence': 0.00,  # kikapsolva, mert a research_utilization nagyobb súlyt érdemel, mert fontosabb
            'writing_quality': 0.15,
            'readability_score': 0.15,
            'engagement_potential': 0.25,
            'format_compliance': 0.10,
        }
        
        return (
            research_utilization * weights['research_utilization'] +
            content_coherence * weights['content_coherence'] +
            writing_quality * weights['writing_quality'] +
            readability_score * weights['readability_score'] +
            engagement_potential * weights['engagement_potential'] +
            format_compliance * weights['format_compliance']
        )


# Használati példa
def evaluate_copywriter_example():
    """Példa a copywriter értékelés használatára"""
    evaluator = CopywriterEvaluator()
    
    # Példa blog tartalom
    blog_content = """
    # Az AI forradalma 2024-ben
    
    A mesterséges intelligencia területén 2024-ben történt fejlesztések alapvetően megváltoztatták...
    
    ## Főbb fejlesztések
    
    1. GPT-4 továbbfejlesztése 85%-os pontosság növekedéssel
    2. Gemini bevezetése új képességekkel
    
    Mit gondolsz ezekről a fejlesztésekről? Oszd meg velünk a véleményed!
    """
    
    # Példa kutatási jelentés
    research_reports = [{
        "topic": "AI fejlesztések 2024",
        "report": "GPT-4 85%-os pontosság növekedés, Gemini új képességek..."
    }]
    
    metrics = evaluator.evaluate_content(
        content=blog_content,
        content_type='blog',
        research_reports=research_reports,
        title="Az AI forradalma 2024-ben"
    )
    
    print(f"Összesített pontszám: {metrics.overall_score:.2f}")
    print(f"Kutatási anyag felhasználás: {metrics.research_utilization:.2f}")
    print(f"Engagement potenciál: {metrics.engagement_potential:.2f}")


if __name__ == "__main__":
    evaluate_copywriter_example()