"""
Researcher Agent Evaluation Metrics
Kutatási ügynök értékelési metrikák
"""

import json
import re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import requests
from urllib.parse import urlparse
import asyncio
from pathlib import Path
from nltk.tokenize import word_tokenize
import nltk
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# NLTK letöltések (első futtatáskor szükséges)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("NLTK adatok letöltése...")
    nltk.download('punkt')

# Újabb NLTK verzióhoz szükséges punkt_tab letöltése
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("NLTK punkt_tab letöltése...")
    nltk.download('punkt_tab')


@dataclass
class ResearchMetrics:
    """Kutatási metrikák adatstruktúrája"""
    relevance_score: float  # 0-1 között
    completeness_score: float  # 0-1 között
    source_quality_score: float  # 0-1 között
    citation_accuracy: float  # 0-1 között
    source_diversity: float  # 0-1 között
    overall_score: float  # 0-1 között
    extracted_query: str  # LLM által kinyert lényegi kérdés
    evaluation_details: Dict[str, Any]


class ResearcherEvaluator:
    """Researcher ügynök értékelője
    
    OPTIMIZATION: Uses singleton pattern for SentenceTransformer model
    """
    
    def __init__(self):
        # SentenceTransformer model a keyword extraction-höz
        # OPTIMIZATION: Use global singleton instead of creating new instance
        from semantic_similarity import get_similarity_calculator
        self.sentence_model = get_similarity_calculator().model
        
        # Prompt fájlok elérési útja (már nem használt, de megtartjuk kompatibilitás miatt)
        current_dir = Path(__file__).parent.parent
        prompt_dir = current_dir / "prompts"
        
        # Megbízható domainek listája
        self.trusted_domains = {
            'wikipedia.org': 0.8,
            'reuters.com': 0.9,
            'bbc.com': 0.9,
            'cnn.com': 0.8,
            'nature.com': 0.95,
            'science.org': 0.95,
            'pubmed.ncbi.nlm.nih.gov': 0.95,
            'gov': 0.9,  # kormányzati oldalak
            'edu': 0.85  # oktatási intézmények
        }
        
        # Kulcsszavak súlyozása különböző témakörökben
        self.topic_keywords = {
            'technology': ['AI', 'machine learning', 'innovation', 'digital', 'tech', 'software', 'hardware','workflow'],
            'business': ['market', 'revenue', 'profit', 'company', 'industry', 'startup', 'investment','stocks'],
            'health': ['medical', 'healthcare', 'treatment', 'study', 'research', 'disease', 'vaccine'],
            'science': ['study', 'research', 'experiment', 'data', 'analysis'],
            'nature' : ['ecosystem', 'biodiversity', 'conservation', 'species', 'habitat', 'climate']
        }
        
        # Stop szavak (magyar és angol kötőszavak és gyakori szavak)
        self.stop_words = {
            # Magyar stop szavak
            'a', 'az', 'és', 'de', 'vagy', 'hogy', 'van', 'volt', 'egy', 'ez', 'azt', 'ezt',
            'amely', 'ami', 'mivel', 'után', 'alatt', 'között', 'előtt', 'mellett', 'nélkül',
            'által', 'számára', 'szerint', 'során', 'ellen', 'felé', 'körül', 'között', 'közül',
            'mint', 'csak', 'már', 'még', 'is', 'sem', 'se', 'nem', 'igen', 'igen', 'majd',
            'itt', 'ott', 'ahol', 'amikor', 'amíg', 'mert', 'hiszen', 'tehát', 'így', 'úgy',
            'minden', 'semmi', 'valami', 'valaki', 'senki', 'bárki', 'bárhol', 'bárhogy',
            'lehet', 'lesz', 'lett', 'lenne', 'legyen', 'való', 'lévő',
            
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
            'since', 'unless', 'whether',
            
            # Task-specific stop words (szűrjük ki az utasításokat, nem a tartalmat)
            'write', 'írj', 'blog', 'post', 'linkedin', 'generate', 'készíts', 'generálj',
            'create', 'make', 'research', 'kutasd', 'find', 'keress', 'search', 'bejegyzést',
            'posztot', 'poszt', 'fel', 'call', 'hívására', 'chance', 'lehetőséged', 'róla', 'róluk'
        }
        
        # Nyelv-specifikus szavak detektáláshoz
        self.language_specific = {
            'hungarian': {
                'indicators': {'a', 'az', 'és', 'hogy', 'van', 'volt', 'egy', 'ez', 'azt', 'ezt', 'amely', 'ami',
                             'de', 'vagy', 'mivel', 'után', 'alatt', 'között', 'előtt', 'mellett',
                             'által', 'számára', 'szerint', 'során', 'ellen', 'felé', 'körül'}
            },
            'english': {
                'indicators': {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
                             'from', 'about', 'into', 'through', 'during', 'before', 'after'}
            }
        }
    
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
    
    def _extract_intent_with_llm(self, query: str) -> str:
        """
        SentenceTransformer-alapú intent extractor - keyword extraction
        
        Args:
            query: Az eredeti user prompt
            
        Returns:
            str: A kinyert lényegi téma/kulcsszavak
        """
        if not query or not query.strip():
            print("FIGYELMEZTETÉS [extract_intent]: Üres query")
            return query
            
        try:
            # Tokenizálás
            words = word_tokenize(query.lower())
            
            # Stop szavak kiszűrése
            filtered_words = [word for word in words 
                            if word.isalnum() and word not in self.stop_words]
            
            if not filtered_words:
                return query
            
            # N-gramok generálása (1-8 szavas kombinációk)
            candidates = []
            
            # 1-gramok (egyedi szavak)
            candidates.extend(filtered_words)
            
            # 2-8 gramok
            for n in range(2, min(9, len(filtered_words) + 1)):
                for i in range(len(filtered_words) - n + 1):
                    candidates.append(" ".join(filtered_words[i:i+n]))
            
            if not candidates:
                return query
            
            # Embeddings készítése
            query_embedding = self.sentence_model.encode([query])
            candidate_embeddings = self.sentence_model.encode(candidates)
            
            # Cosine similarity számítás
            similarities = cosine_similarity(query_embedding, candidate_embeddings)[0]
            
            # Top 5 legjobb kandidátus kiválasztása
            top_indices = np.argsort(similarities)[-5:][::-1]
            
            # Válasszuk ki a legjobb kandidátust
            best_candidate = None
            best_score = -1
            
            for idx in top_indices:
                candidate = candidates[idx]
                word_count = len(candidate.split())
                # Súlyozzuk a hasonlósági pontszámot: 
                # - preferáljuk a közepes hosszúságú kifejezéseket (3-6 szó)
                # - de nem büntetjük túlságosan a hosszabbakat
                length_weight = 1.0
                if 3 <= word_count <= 6:
                    length_weight = 1.2
                elif word_count > 10:
                    length_weight = 0.9
                
                adjusted_score = similarities[idx] * length_weight
                
                if adjusted_score > best_score:
                    best_score = adjusted_score
                    best_candidate = candidate
            
            if best_candidate:
                return best_candidate
            
            # Ha nem találtunk jó kandidátust, az összes jelentős szót adjuk vissza
            return " ".join(filtered_words)
            
        except Exception as e:
            # Ha bármi hiba történik, visszaadjuk az eredeti query-t
            print(f"Hiba az intent extraction során: {e}")
            return query
    
    def evaluate_research_report(self, 
                                research_report: Dict[str, Any], 
                                original_query: str,
                                search_results: List[Dict[str, Any]]) -> ResearchMetrics:
        """
        Kutatási jelentés teljes értékelése
        
        Args:
            research_report: A generált kutatási jelentés
            original_query: Az eredeti kutatási kérdés
            search_results: A keresési eredmények listája
        
        Returns:
            ResearchMetrics: Értékelési metrikák
        """
        
        # LLM-mel kinyerjük a lényegi kérdést (ezt használja majd a relevance számítás)
        try:
            extracted_query = self._extract_intent_with_llm(original_query)
        except Exception as e:
            print(f" HIBA [extract_intent]: {e}")
            extracted_query = original_query
        
        # Releváncia értékelése (a _evaluate_relevance belül is meghívja, de itt eltároljuk)
        try:
            relevance_score = self._evaluate_relevance(research_report, original_query)
        except Exception as e:
            print(f" HIBA [relevance_score]: {e}")
            relevance_score = 0.0
        
        # Teljességi értékelés
        try:
            completeness_score = self._evaluate_completeness(research_report, original_query)
        except Exception as e:
            print(f" HIBA [completeness_score]: {e}")
            completeness_score = 0.0
        
        # Források minőségének értékelése
        try:
            source_quality_score = self._evaluate_source_quality(search_results)
        except Exception as e:
            print(f" HIBA [source_quality_score]: {e}")
            source_quality_score = 0.0
        
        # Citációk pontosságának értékelése
        try:
            citation_accuracy = self._evaluate_citation_accuracy(research_report, search_results)
        except Exception as e:
            print(f" HIBA [citation_accuracy]: {e}")
            citation_accuracy = 0.0
        
        # Források diverzitásának értékelése
        try:
            source_diversity = self._evaluate_source_diversity(search_results)
        except Exception as e:
            print(f" HIBA [source_diversity]: {e}")
            source_diversity = 0.0
        
        # Összesített pontszám számítása
        overall_score = self._calculate_overall_score(
            relevance_score, completeness_score, source_quality_score,
            citation_accuracy, source_diversity
        )
        
        evaluation_details = {
            'evaluation_timestamp': datetime.now().isoformat(),
            'query': original_query,
            'extracted_query': extracted_query,  # Hozzáadjuk az extracted query-t is
            'report_length': len(research_report.get('report', '')),
            'sources_count': len(search_results),
            'detailed_scores': {
                'relevance': relevance_score,
                'completeness': completeness_score,
                'source_quality': source_quality_score,
                'citation_accuracy': citation_accuracy,
                'source_diversity': source_diversity
            }
        }
        
        return ResearchMetrics(
            relevance_score=relevance_score,
            completeness_score=completeness_score,
            source_quality_score=source_quality_score,
            citation_accuracy=citation_accuracy,
            source_diversity=source_diversity,
            overall_score=overall_score,
            extracted_query=extracted_query,
            evaluation_details=evaluation_details
        )
    
    def _evaluate_relevance(self, research_report: Dict[str, Any], query: str) -> float:
        """Releváncia értékelése a kutatási kérdés és a jelentés között"""
        try:
            report_text = research_report.get('report', '').lower()
            
            if not report_text:
                print("FIGYELMEZTETÉS [relevance]: Üres kutatási jelentés")
                return 0.0
            
            # LLM-mel kinyerjük a lényegi kérdést a promptból
            extracted_query = self._extract_intent_with_llm(query)
            
            # A kinyert kérdés szavai
            query_words = set(extracted_query.lower().split())
            
            # Stop szavak kiszűrése a kérdésből
            meaningful_query_words = {word for word in query_words 
                                     if word not in self.stop_words}
            
            # Ha minden szó stop szó volt, akkor használjuk az eredeti szavakat
            if not meaningful_query_words:
                meaningful_query_words = query_words
            
            if not meaningful_query_words:
                print(" FIGYELMEZTETÉS [relevance]: Nem találhatók jelentéssel bíró szavak")
                return 0.0
            
            # Kulcsszavak keresése a jelentésben (csak jelentéssel bíró szavak)
            found_keywords = sum(1 for word in meaningful_query_words if word in report_text)
            keyword_relevance = found_keywords / len(meaningful_query_words) if meaningful_query_words else 0
            
            
            # Kombinált relevancia pontszám
            return keyword_relevance
        except Exception as e:
            print(f"HIBA [_evaluate_relevance]: {e}")
            return 0.0
    
    def _evaluate_completeness(self, research_report: Dict[str, Any], query: str) -> float:
        """Teljességi értékelés - a jelentés mennyire fedi le a kérdés aspektusait"""
        try:
            report_text = research_report.get('report', '')
            
            if not report_text:
                print(" FIGYELMEZTETÉS [completeness]: Üres kutatási jelentés")
                return 0.0
            
            # Jelentés hossza (több információ = jobb lefedettség)
            length_score = min(len(report_text) / 2000, 1.0)  # Normalizált 1000 karakterhez
            
            # Struktura ellenőrzése (címek, felsorolások, bekezdések)
            structure_elements = 0
            if '##' in report_text:  # Címek
                structure_elements += 1
            if re.search(r'\d+\.', report_text):  # Számozott listák
                structure_elements += 1
            if re.search(r'[-*]', report_text):  # Felsorolások
                structure_elements += 1
            
            structure_score = min(structure_elements / 3, 1.0)
            
            # Citációk megléte
            citation_score = 1.0 if '[' in report_text and ']' in report_text else 0.0
            
            return (length_score * 0.2 + structure_score * 0.4 + citation_score * 0.4)
        except Exception as e:
            print(f" HIBA [_evaluate_completeness]: {e}")
            return 0.0
    
    def _evaluate_source_quality(self, search_results: List[Dict[str, Any]]) -> float:
        """Források minőségének értékelése"""
        if not search_results:
            print(" FIGYELMEZTETÉS [source_quality]: Nincsenek keresési eredmények")
            return 0.0
        
        try:
            total_quality = 0
            for result in search_results:
                url = result.get('url', '')
                if not url:
                    continue
                    
                try:
                    domain = urlparse(url).netloc.lower()
                except Exception as e:
                    print(f" HIBA [parse_url]: {e} - URL: {url}")
                    continue
                
                # Megbízható domain ellenőrzése
                quality_score = 0.5  # alapértelmezett pontszám
                
                for trusted_domain, score in self.trusted_domains.items():
                    if trusted_domain in domain:
                        quality_score = score
                        break
                
                # HTTPS ellenőrzése
                if url.startswith('https://'):
                    quality_score += 0.1
                
                total_quality += min(quality_score, 1.0)
            
            return total_quality / len(search_results) if search_results else 0.0
        except Exception as e:
            print(f" HIBA [_evaluate_source_quality]: {e}")
            return 0.0
    
    def _evaluate_citation_accuracy(self, research_report: Dict[str, Any], search_results: List[Dict[str, Any]]) -> float:
        """Citációk pontosságának értékelése"""
        try:
            report_text = research_report.get('report', '')
            
            if not report_text:
                print(" FIGYELMEZTETÉS [citation_accuracy]: Üres kutatási jelentés")
                return 0.0
            
            # Citációk kinyerése a jelentésből
            citations = re.findall(r'\[([^\]]+)\]\s*\(([^)]+)\)', report_text)
            
            if not citations:
                print(" FIGYELMEZTETÉS [citation_accuracy]: Nincsenek citációk a jelentésben")
                return 0.0
            
            accurate_citations = 0
            for citation_text, citation_url in citations:
                # Ellenőrzés, hogy a citált URL szerepel-e a keresési eredményekben
                for result in search_results:
                    if citation_url in result.get('url', '') or result.get('url', '') in citation_url:
                        accurate_citations += 1
                        break
            
            return accurate_citations / len(citations) if citations else 0.0
        except Exception as e:
            print(f" HIBA [_evaluate_citation_accuracy]: {e}")
            return 0.0
    
    def _evaluate_source_diversity(self, search_results: List[Dict[str, Any]]) -> float:
        """Források diverzitásának értékelése"""
        if not search_results:
            print(" FIGYELMEZTETÉS [source_diversity]: Nincsenek keresési eredmények")
            return 0.0
        
        try:
            # Egyedi domainek száma
            domains = set()
            for result in search_results:
                url = result.get('url', '')
                if not url:
                    continue
                try:
                    domain = urlparse(url).netloc
                    if domain:
                        domains.add(domain)
                except Exception as e:
                    print(f" HIBA [parse_domain]: {e} - URL: {url}")
                    continue
            
            if not domains:
                print(" FIGYELMEZTETÉS [source_diversity]: Nem sikerült domain-eket kinyerni")
                return 0.0
            
            # Diverzitás pontszám (több egyedi domain = jobb)
            diversity_score = len(domains) / len(search_results)
            
            # Domain típusok diverzitása
            domain_types = set()
            for domain in domains:
                if '.gov' in domain:
                    domain_types.add('government')
                elif '.edu' in domain:
                    domain_types.add('education')
                elif '.org' in domain:
                    domain_types.add('organization')
                elif '.com' in domain:
                    domain_types.add('commercial')
                else:
                    domain_types.add('other')
            
            type_diversity = len(domain_types) / 5  # 5 típus közül
            
            return (diversity_score * 0.6 + type_diversity * 0.4)
        except Exception as e:
            print(f" HIBA [_evaluate_source_diversity]: {e}")
            return 0.0
    
    def _calculate_overall_score(self, relevance: float, completeness: float, 
                               source_quality: float, citation_accuracy: float,
                                source_diversity: float) -> float:
        """Összesített pontszám számítása súlyozott átlag alapján"""
        weights = {
            'relevance': 0.30,
            'completeness': 0.20,
            'source_quality': 0.20,
            'citation_accuracy': 0.20,
            'source_diversity': 0.10
        }
        
        return (
            relevance * weights['relevance'] +
            completeness * weights['completeness'] +
            source_quality * weights['source_quality'] +
            citation_accuracy * weights['citation_accuracy'] +
            source_diversity * weights['source_diversity']
        )

