"""semantic_scholar_enricher.py
Enriches paper records with citation data from Semantic Scholar API.

Features:
- Rate-limited API calls (respects Semantic Scholar API limits)
- Caching to avoid redundant requests
- Retry logic for transient failures
- Batch processing support
"""
from __future__ import annotations

import shelve
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class SemanticScholarEnricher:
    """Enriches paper records with Semantic Scholar citation data.
    
    Args:
        cache_path: path to shelve cache for API responses.
        rate_limit_delay: seconds to wait between API calls.
        max_retries: maximum number of retries for failed requests.
        timeout: request timeout in seconds.
    """
    
    BASE_URL = "https://api.semanticscholar.org/graph/v1/paper"
    
    def __init__(
        self,
        cache_path: str | Path = "data/raw/semantic_scholar_cache.db",
        rate_limit_delay: float = 0.5,
        max_retries: int = 3,
        timeout: int = 10,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.rate_limit_delay = rate_limit_delay
        self.timeout = timeout
        
        # Configurar sesión con reintentos automáticos
        self.session = requests.Session()
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        
        # Ensure cache directory exists
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
    
    def _build_arxiv_url(self, arxiv_id: str) -> str:
        """Build Semantic Scholar API URL for arXiv paper."""
        # Semantic Scholar acepta IDs de arXiv en formato ARXIV:1234.5678
        clean_id = arxiv_id.replace('arxiv:', '').replace('arXiv:', '')
        return f"{self.BASE_URL}/ARXIV:{clean_id}"
    
    def _fetch_paper_data(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """Fetch paper data from Semantic Scholar API.
        
        Args:
            arxiv_id: arXiv ID of the paper.
            
        Returns:
            Dictionary with paper data or None if not found.
        """
        url = self._build_arxiv_url(arxiv_id)
        
        # Campos que queremos obtener
        fields = "title,citationCount,influentialCitationCount,year,publicationDate,externalIds,url,referenceCount,citations"
        params = {"fields": fields}
        
        try:
            response = self.session.get(
                url,
                params=params,
                timeout=self.timeout,
                headers={"User-Agent": "ArxivAI-Research-Bot/1.0"}
            )
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 404:
                logger.debug("Paper no encontrado en Semantic Scholar: %s", arxiv_id)
                return None
            else:
                logger.warning(
                    "Error fetching %s: HTTP %d", 
                    arxiv_id, 
                    response.status_code
                )
                return None
                
        except requests.exceptions.RequestException as e:
            logger.error("Request failed para %s: %s", arxiv_id, e)
            return None
    
    def enrich_paper(self, arxiv_id: str) -> Dict[str, Any]:
        """Enrich a single paper with Semantic Scholar data.
        
        Args:
            arxiv_id: arXiv ID of the paper.
            
        Returns:
            Dictionary with enrichment data (may contain None values).
        """
        with shelve.open(str(self.cache_path)) as cache:
            # Check cache first
            if arxiv_id in cache:
                logger.debug("Cache hit para %s", arxiv_id)
                return cache[arxiv_id]
            
            # Respetar rate limit
            time.sleep(self.rate_limit_delay)
            
            # Fetch from API
            data = self._fetch_paper_data(arxiv_id)
            
            if data:
                enrichment = {
                    'semantic_scholar_id': data.get('paperId'),
                    'citation_count': data.get('citationCount', 0),
                    'influential_citation_count': data.get('influentialCitationCount', 0),
                    'reference_count': data.get('referenceCount', 0),
                    'semantic_scholar_url': data.get('url'),
                    'publication_date_s2': data.get('publicationDate'),
                    'year_s2': data.get('year'),
                }
            else:
                # Paper no encontrado o error
                enrichment = {
                    'semantic_scholar_id': None,
                    'citation_count': None,
                    'influential_citation_count': None,
                    'reference_count': None,
                    'semantic_scholar_url': None,
                    'publication_date_s2': None,
                    'year_s2': None,
                }
            
            # Cache result
            cache[arxiv_id] = enrichment
            
            return enrichment
    
    def enrich_dataframe(self, df: pd.DataFrame, arxiv_id_col: str = 'arxiv_id') -> pd.DataFrame:
        """Enrich a DataFrame of papers with Semantic Scholar data.
        
        Args:
            df: DataFrame containing papers with arXiv IDs.
            arxiv_id_col: name of the column containing arXiv IDs.
            
        Returns:
            DataFrame with additional Semantic Scholar columns.
        """
        if arxiv_id_col not in df.columns:
            raise ValueError(f"Column '{arxiv_id_col}' not found in DataFrame")
        
        enriched_data = []
        
        logger.info("Enriqueciendo %d papers con datos de Semantic Scholar...", len(df))
        
        for arxiv_id in tqdm(df[arxiv_id_col], desc="Enriching with S2 data", unit="paper"):
            enrichment = self.enrich_paper(arxiv_id)
            enriched_data.append(enrichment)
        
        # Convertir a DataFrame y unir con el original
        enrichment_df = pd.DataFrame(enriched_data)
        result_df = pd.concat([df.reset_index(drop=True), enrichment_df], axis=1)
        
        logger.info("Enriquecimiento completado. Papers con citas: %d", 
                   result_df['citation_count'].notna().sum())
        
        return result_df


def main() -> None:
    """Example usage of the enricher."""
    # Cargar papers desde el collector
    papers_path = Path("data/raw/arxiv_papers.csv")
    
    if not papers_path.exists():
        logger.error("No se encontró %s. Ejecuta primero el collector.", papers_path)
        return
    
    df = pd.read_csv(papers_path)
    logger.info("Cargados %d papers desde %s", len(df), papers_path)
    
    # Enriquecer con Semantic Scholar
    enricher = SemanticScholarEnricher(rate_limit_delay=0.5)
    enriched_df = enricher.enrich_dataframe(df)
    
    # Guardar resultado
    output_path = Path("data/processed/arxiv_papers_enriched.csv")
    enriched_df.to_csv(output_path, index=False)
    logger.info("Papers enriquecidos guardados en %s", output_path)
    
    # Mostrar estadísticas
    print("\n=== Estadísticas de Enriquecimiento ===")
    print(f"Total papers: {len(enriched_df)}")
    print(f"Papers encontrados en S2: {enriched_df['semantic_scholar_id'].notna().sum()}")
    print(f"Papers con citas: {(enriched_df['citation_count'] > 0).sum()}")
    print(f"Promedio de citas: {enriched_df['citation_count'].mean():.2f}")
    print(f"Mediana de citas: {enriched_df['citation_count'].median():.0f}")


if __name__ == '__main__':
    main()
