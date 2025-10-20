"""Test suite for arxiv_collector module."""
from __future__ import annotations

import unittest
from datetime import datetime
from unittest.mock import Mock, patch

from src.collection.arxiv_collector import ArxivCollector, PaperRecord


class TestPaperRecord(unittest.TestCase):
    """Tests for PaperRecord dataclass."""
    
    def test_paper_record_creation(self):
        """Test creating a PaperRecord with valid data."""
        record = PaperRecord(
            arxiv_id="2301.12345",
            title="Test Paper",
            authors=["Alice", "Bob"],
            abstract="This is a test abstract.",
            published=datetime(2023, 1, 15),
            updated=None,
            categories=["cs.AI", "cs.LG"],
            doi="10.1234/test",
            pdf_url="https://arxiv.org/pdf/2301.12345.pdf",
            comment="Test comment",
            affiliations=["University of Test"],
            raw={},
        )
        
        self.assertEqual(record.arxiv_id, "2301.12345")
        self.assertEqual(record.title, "Test Paper")
        self.assertEqual(len(record.authors), 2)
        self.assertIn("cs.AI", record.categories)
    
    def test_paper_record_optional_fields(self):
        """Test PaperRecord with optional fields as None."""
        record = PaperRecord(
            arxiv_id="2301.00001",
            title="Minimal Paper",
            authors=[],
            abstract="",
            published=None,
            updated=None,
            categories=[],
            doi=None,
            pdf_url=None,
            comment=None,
            affiliations=[],
            raw={},
        )
        
        self.assertIsNone(record.doi)
        self.assertIsNone(record.pdf_url)
        self.assertEqual(len(record.affiliations), 0)


class TestArxivCollector(unittest.TestCase):
    """Tests for ArxivCollector class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.collector = ArxivCollector(
            categories=["cs.AI"],
            start_year=2020,
            end_year=2021,
            max_results=10,
        )
    
    def test_build_query(self):
        """Test query building."""
        query = self.collector._build_query()
        self.assertIn("cs.AI", query)
        self.assertIn("2020", query)
        self.assertIn("2021", query)
        self.assertIn("submittedDate", query)
    
    def test_cache_key(self):
        """Test cache key generation."""
        key = self.collector._cache_key("2301.12345")
        self.assertEqual(key, "2301.12345")
    
    def test_keyword_filter_no_keywords(self):
        """Test keyword filter with no keywords set."""
        result = self.collector._passes_keyword_filter("Any abstract text")
        self.assertTrue(result)
    
    def test_keyword_filter_with_keywords(self):
        """Test keyword filter with keywords."""
        self.collector.keywords = ["machine learning", "neural"]
        
        # Should pass - contains both keywords
        result = self.collector._passes_keyword_filter(
            "This paper discusses machine learning and neural networks."
        )
        self.assertTrue(result)
        
        # Should fail - missing one keyword
        result = self.collector._passes_keyword_filter(
            "This paper discusses machine learning only."
        )
        self.assertFalse(result)
    
    def test_extract_affiliations_empty(self):
        """Test affiliation extraction with no affiliations."""
        mock_entry = Mock()
        mock_entry.authors = []
        mock_entry.comment = None
        
        affiliations = self.collector._extract_affiliations(mock_entry)
        self.assertEqual(len(affiliations), 0)
    
    def test_extract_affiliations_from_comment(self):
        """Test affiliation extraction from comment field."""
        mock_entry = Mock()
        mock_entry.authors = []
        mock_entry.comment = "Massachusetts Institute of Technology"
        
        affiliations = self.collector._extract_affiliations(mock_entry)
        # Should extract because 'institute' is in comment
        self.assertGreater(len(affiliations), 0)


class TestCollectorIntegration(unittest.TestCase):
    """Integration tests for the collector (requires network/mocking)."""
    
    @patch('src.collection.arxiv_collector.arxiv.Search')
    def test_collect_with_mock(self, mock_search):
        """Test collect with mocked arxiv API."""
        # Mock arxiv entry
        mock_entry = Mock()
        mock_entry.entry_id = "http://arxiv.org/abs/2301.12345v1"
        mock_entry.title = "Test Paper"
        mock_entry.summary = "Test abstract with machine learning keywords."
        mock_entry.authors = [Mock(name="Alice Test")]
        mock_entry.published = datetime(2023, 1, 15)
        mock_entry.updated = None
        mock_entry.tags = [Mock(term="cs.AI")]
        mock_entry.doi = None
        mock_entry.links = []
        mock_entry.comment = None
        
        # Configure mock to return our entry
        mock_search_instance = Mock()
        mock_search_instance.results.return_value = [mock_entry]
        mock_search.return_value = mock_search_instance
        
        # Run collector
        collector = ArxivCollector(
            categories=["cs.AI"],
            max_results=1,
            cache_path="data/raw/test_cache.db"
        )
        
        df = collector.collect()
        
        # Verify results
        self.assertEqual(len(df), 1)
        self.assertIn("arxiv_id", df.columns)
        self.assertIn("title", df.columns)
        self.assertEqual(df.iloc[0]['title'], "Test Paper")


if __name__ == '__main__':
    unittest.main()
