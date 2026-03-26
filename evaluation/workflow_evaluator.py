"""
Unified Evaluation Framework
Egységes értékelési keretrendszer az agentic workflow mérésére
"""

import json
import asyncio
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import os
import pandas as pd
from pathlib import Path

from researcher_metrics import ResearcherEvaluator, ResearchMetrics
from copywriter_metrics import CopywriterEvaluator, CopywriterMetrics
from semantic_similarity import get_similarity_calculator


@dataclass
class WorkflowMetrics:
    """Teljes workflow értékelési metrikák"""
    session_id: str
    timestamp: str
    query: str
    researcher_metrics: ResearchMetrics
    copywriter_metrics: Optional[CopywriterMetrics]
    workflow_coherence: float  # 0-1 között
    end_to_end_quality: float  # 0-1 között
    execution_time: float  # másodpercekben
    evaluation_details: Dict[str, Any]


class WorkflowEvaluator:
    """Teljes agentic workflow értékelője"""
    
    def __init__(self, results_dir: str = "evaluation_results"):
        self.researcher_evaluator = ResearcherEvaluator()
        self.copywriter_evaluator = CopywriterEvaluator()
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        # Szemantikus hasonlóság calculator
        self.similarity_calculator = get_similarity_calculator()
        
        # Eredmények tárolása
        self.session_results = []
    
    async def evaluate_full_workflow(self,
                                   session_id: str,
                                   original_query: str,
                                   research_report: Dict[str, Any],
                                   search_results: List[Dict[str, Any]],
                                   copywriter_content: Optional[str] = None,
                                   content_type: str = "blog",
                                   content_title: str = "",
                                   execution_time: float = 0.0) -> WorkflowMetrics:
        """
        Teljes workflow értékelése
        
        Args:
            session_id: Egyedi session azonosító
            original_query: Eredeti felhasználói kérdés
            research_report: Researcher ügynök eredménye
            search_results: Keresési eredmények
            copywriter_content: Copywriter ügynök eredménye (opcionális)
            content_type: Tartalom típusa ('blog' vagy 'linkedin')
            content_title: Tartalom címe
            execution_time: Végrehajtási idő másodpercekben
        
        Returns:
            WorkflowMetrics: Teljes értékelési eredmény
        """
        start_time = datetime.now()
        
        # Researcher értékelése
        researcher_metrics = self.researcher_evaluator.evaluate_research_report(
            research_report, original_query, search_results
        )
        
        # Copywriter értékelése (ha van)
        copywriter_metrics = None
        if copywriter_content:
            copywriter_metrics = self.copywriter_evaluator.evaluate_content(
                copywriter_content, content_type, [research_report], content_title
            )
        
        # Workflow koherencia értékelése
        workflow_coherence = self._evaluate_workflow_coherence(
            original_query, research_report, copywriter_content, researcher_metrics
        )
        
        # End-to-end minőség értékelése
        end_to_end_quality = self._evaluate_end_to_end_quality(
            researcher_metrics, copywriter_metrics, workflow_coherence
        )
        
        evaluation_details = {
            'evaluation_timestamp': datetime.now().isoformat(),
            'researcher_score': researcher_metrics.overall_score,
            'copywriter_score': copywriter_metrics.overall_score if copywriter_metrics else None,
            'has_copywriter_output': copywriter_content is not None,
            'content_type': content_type,
            'query_complexity': self._assess_query_complexity(original_query),
            'research_sources_count': len(search_results),
            'execution_time': execution_time
        }
        
        workflow_metrics = WorkflowMetrics(
            session_id=session_id,
            timestamp=start_time.isoformat(),
            query=original_query,
            researcher_metrics=researcher_metrics,
            copywriter_metrics=copywriter_metrics,
            workflow_coherence=workflow_coherence,
            end_to_end_quality=end_to_end_quality,
            execution_time=execution_time,
            evaluation_details=evaluation_details
        )
        
        # Eredmények mentése
        await self._save_results(workflow_metrics)
        self.session_results.append(workflow_metrics)
        
        return workflow_metrics
    
    def _evaluate_workflow_coherence(self,
                                   query: str,
                                   research_report: Dict[str, Any],
                                   copywriter_content: Optional[str],
                                   researcher_metrics: ResearchMetrics) -> float:
        """
        Workflow koherencia értékelése tisztán szemantikus hasonlóság alapján.
        Használja a sentence embeddings-t a szavak helyett a pontosabb méréshez.
        
        A query helyett az extracted_query-t használja (gemma3:1b által kinyert lényegi kérdés),
        hogy konzisztens legyen a researcher relevancia értékelésével.
        """
        if not copywriter_content:
            return 1.0  # Ha nincs copywriter output, tökéletes koherencia
        
        research_text = research_report.get('report', '')
        
        # A researcher által kinyert lényegi kérdés használata
        # Ez ugyanaz a szöveg, amit a researcher a relevancia vizsgálathoz használ
        extracted_query = researcher_metrics.extracted_query
        
        if not research_text or not extracted_query:
            return 0.0
        
        # 1. SZEMANTIKUS HASONLÓSÁG: Extracted Query -> Research
        # Mennyire releváns a kutatás a kinyert kérdéshez képest
        query_to_research_sim = self.similarity_calculator.compute_similarity(
            extracted_query, research_text
        )
        print(f"Query->Research sim: {query_to_research_sim:.4f}")
        print(f"Extracted Query: {extracted_query}")
        
        # 2. SZEMANTIKUS HASONLÓSÁG: Research -> Copywriter Content
        # Mennyire használja fel a copywriter a kutatási eredményeket
        research_to_content_sim = self.similarity_calculator.compute_similarity(
            research_text, copywriter_content
        )
        
        # 3. SZEMANTIKUS HASONLÓSÁG: Extracted Query -> Copywriter Content
        # Mennyire válaszol a végső tartalom a kinyert kérdésre
        query_to_content_sim = self.similarity_calculator.compute_similarity(
            extracted_query, copywriter_content
        )
    
        
        workflow_coherence = (
            query_to_research_sim * 0.30 +
            research_to_content_sim * 0.40 +
            query_to_content_sim * 0.30
        )
        
        return float(workflow_coherence)
    
    def _evaluate_end_to_end_quality(self,
                                    researcher_metrics: Optional[ResearchMetrics],
                                    copywriter_metrics: Optional[CopywriterMetrics],
                                    workflow_coherence: float) -> float:
        """End-to-end minőség értékelése - ha nincs metrika, 0 értékkel számol"""
        # Ha mindkét metrika hiányzik, csak a workflow koherencia számít
        if researcher_metrics is None and copywriter_metrics is None:
            return workflow_coherence
        
        # Ha csak researcher van
        if copywriter_metrics is None:
            researcher_score = researcher_metrics.overall_score if researcher_metrics else 0.0
            return researcher_score * 0.8 + workflow_coherence * 0.2
        
        # Ha csak copywriter van
        if researcher_metrics is None:
            copywriter_score = copywriter_metrics.overall_score if copywriter_metrics else 0.0
            return copywriter_score * 0.8 + workflow_coherence * 0.2
        
        # Mindkét ügynök eredményének kombinálása - egyenlő súlyokkal
        researcher_weight = 0.4
        copywriter_weight = 0.4
        coherence_weight = 0.2
        
        researcher_score = researcher_metrics.overall_score if researcher_metrics else 0.0
        copywriter_score = copywriter_metrics.overall_score if copywriter_metrics else 0.0
        
        return (researcher_score * researcher_weight +
                copywriter_score * copywriter_weight +
                workflow_coherence * coherence_weight)
    
    def _assess_query_complexity(self, query: str) -> str:
        """Kérdés komplexitásának felmérése"""
        word_count = len(query.split())
        question_marks = query.count('?')
        complex_words = ['analyze', 'compare', 'evaluate', 'explain', 'describe', 'summarize']
        
        complexity_score = 0
        if word_count > 10:
            complexity_score += 1
        if question_marks > 1:
            complexity_score += 1
        if any(word in query.lower() for word in complex_words):
            complexity_score += 1
        
        if complexity_score >= 2:
            return "high"
        elif complexity_score == 1:
            return "medium"
        else:
            return "low"
    
    async def _save_results(self, metrics: WorkflowMetrics):
        """Eredmények mentése JSON és CSV formátumban"""
        # JSON mentés (részletes adatok)
        json_file = self.results_dir / f"session_{metrics.session_id}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            # Custom serializer az dataclass-okhoz
            def serialize_dataclass(obj):
                if hasattr(obj, '__dict__'):
                    return asdict(obj)
                return str(obj)
            
            json.dump(asdict(metrics), f, ensure_ascii=False, indent=2, default=serialize_dataclass)
        
        # CSV mentés (összefoglaló adatok)
        csv_file = self.results_dir / "evaluation_summary.csv"
        
        summary_data = {
            'session_id': metrics.session_id,
            'timestamp': metrics.timestamp,
            'query': metrics.query,
            'researcher_extracted_query': metrics.researcher_metrics.extracted_query,
            'researcher_overall_score': metrics.researcher_metrics.overall_score,
            'researcher_relevance': metrics.researcher_metrics.relevance_score,
            'researcher_completeness': metrics.researcher_metrics.completeness_score,
            'researcher_source_quality': metrics.researcher_metrics.source_quality_score,
            'copywriter_overall_score': metrics.copywriter_metrics.overall_score if metrics.copywriter_metrics else None,
            'copywriter_research_utilization': metrics.copywriter_metrics.research_utilization if metrics.copywriter_metrics else None,
            'copywriter_engagement': metrics.copywriter_metrics.engagement_potential if metrics.copywriter_metrics else None,
            'workflow_coherence': metrics.workflow_coherence,
            'end_to_end_quality': metrics.end_to_end_quality,
            'execution_time': metrics.execution_time,
            'query_complexity': metrics.evaluation_details.get('query_complexity'),
            'content_type': metrics.evaluation_details.get('content_type')
        }
        
        # CSV fájl létrehozása vagy hozzáfűzés
        df = pd.DataFrame([summary_data])
        if csv_file.exists():
            df.to_csv(csv_file, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_file, index=False)
    
    def generate_performance_report(self, days: int = 7) -> Dict[str, Any]:
        """Teljesítmény jelentés generálása az utóbbi N napból"""
        csv_file = self.results_dir / "evaluation_summary.csv"
        
        if not csv_file.exists():
            return {"error": "Nincs elérhető adat az értékeléshez"}
        
        df = pd.read_csv(csv_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Utóbbi N nap szűrése
        cutoff_date = datetime.now() - pd.Timedelta(days=days)
        recent_df = df[df['timestamp'] >= cutoff_date]
        
        if recent_df.empty:
            return {"error": f"Nincs adat az utóbbi {days} napból"}
        
        report = {
            'period': f'Utóbbi {days} nap',
            'total_sessions': len(recent_df),
            'average_scores': {
                'researcher_overall': recent_df['researcher_overall_score'].mean(),
                'researcher_relevance': recent_df['researcher_relevance'].mean(),
                'researcher_completeness': recent_df['researcher_completeness'].mean(),
                'researcher_source_quality': recent_df['researcher_source_quality'].mean(),
                'copywriter_overall': recent_df['copywriter_overall_score'].dropna().mean() if not recent_df['copywriter_overall_score'].dropna().empty else None,
                'workflow_coherence': recent_df['workflow_coherence'].mean(),
                'end_to_end_quality': recent_df['end_to_end_quality'].mean()
            },
            'score_trends': {
                'improving_sessions': len(recent_df[recent_df['end_to_end_quality'] > recent_df['end_to_end_quality'].mean()]),
                'best_session': {
                    'session_id': recent_df.loc[recent_df['end_to_end_quality'].idxmax(), 'session_id'],
                    'score': recent_df['end_to_end_quality'].max(),
                    'query': recent_df.loc[recent_df['end_to_end_quality'].idxmax(), 'query']
                },
                'worst_session': {
                    'session_id': recent_df.loc[recent_df['end_to_end_quality'].idxmin(), 'session_id'],
                    'score': recent_df['end_to_end_quality'].min(),
                    'query': recent_df.loc[recent_df['end_to_end_quality'].idxmin(), 'query']
                }
            },
            'performance_by_complexity': recent_df.groupby('query_complexity')['end_to_end_quality'].mean().to_dict(),
            'average_execution_time': recent_df['execution_time'].mean(),
            'content_type_distribution': recent_df['content_type'].value_counts().to_dict()
        }
        
        return report
    
    def get_improvement_suggestions(self) -> List[str]:
        """Fejlesztési javaslatok generálása a teljesítmény adatok alapján"""
        csv_file = self.results_dir / "evaluation_summary.csv"
        
        if not csv_file.exists():
            return ["Nincs elegendő adat a javaslatok generálásához"]
        
        df = pd.read_csv(csv_file)
        suggestions = []
        
        # Researcher teljesítmény elemzése
        if df['researcher_relevance'].mean() < 0.7:
            suggestions.append("Researcher relevancia javítása: Finomítsd a keresési stratégiát és kulcsszavakat")
        
        if df['researcher_source_quality'].mean() < 0.8:
            suggestions.append("Researcher forrás minőség javítása: Preferáld a megbízható domain-eket")
        
        if df['researcher_completeness'].mean() < 0.7:
            suggestions.append("Researcher teljességi javítás: Többféle forrás használata és mélyebb kutatás")
        
        # Copywriter teljesítmény elemzése
        copywriter_scores = df['copywriter_overall_score'].dropna()
        if not copywriter_scores.empty and copywriter_scores.mean() < 0.7:
            suggestions.append("Copywriter minőség javítása: Jobb kutatási anyag felhasználás és engagement elemek")
        
        # Workflow koherencia
        if df['workflow_coherence'].mean() < 0.8:
            suggestions.append("Workflow koherencia javítása: Jobb információ áramlás a kutatás és írás között")
        
        # Execution time
        if df['execution_time'].mean() > 30:  # 30 másodperc felett
            suggestions.append("Teljesítmény optimalizálás: Csökkentsd a végrehajtási időt")
        
        if not suggestions:
            suggestions.append("Kiváló teljesítmény! Tartsd fenn a jelenlegi minőséget.")
        
        return suggestions
