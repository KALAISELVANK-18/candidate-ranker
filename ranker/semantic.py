"""
Semantic Scoring using TF-IDF Cosine Similarity + BM25.

This module provides the 7th scoring dimension (weight: 20%).
It performs batch scoring of all candidates against the JD text using
two complementary NLP/IR techniques:
1. TF-IDF with cosine similarity (captures term importance)
2. BM25 (captures term frequency with length normalization)

The hybrid combination gives robust semantic matching.
"""

import math
import re
from collections import Counter

# Try to import sklearn; fall back to pure Python if unavailable
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

from .config import JD_TEXT


class SemanticScorer:
    """
    Hybrid TF-IDF + BM25 semantic scorer.

    Computes semantic similarity between each candidate's text representation
    and the JD text. Uses batch processing for efficiency.
    """

    def __init__(self):
        self.jd_text = JD_TEXT

    def build_candidate_text(self, candidate):
        """
        Build a single text document from all candidate text fields.

        Concatenates: headline, summary, career titles, career descriptions,
        skill names, education fields.
        """
        parts = []

        profile = candidate.get("profile", {})
        parts.append(profile.get("headline", ""))
        parts.append(profile.get("summary", ""))

        for job in candidate.get("career_history", []):
            parts.append(job.get("title", ""))
            parts.append(job.get("description", ""))
            parts.append(job.get("industry", ""))

        for skill in candidate.get("skills", []):
            name = skill.get("name", "")
            prof = skill.get("proficiency", "")
            parts.append(f"{name} {prof}")

        for edu in candidate.get("education", []):
            parts.append(edu.get("field_of_study", ""))
            parts.append(edu.get("degree", ""))
            parts.append(edu.get("institution", ""))

        # Include certifications
        for cert in candidate.get("certifications", []):
            parts.append(cert.get("name", ""))
            parts.append(cert.get("issuer", ""))

        return " ".join(filter(None, parts))

    def score_all(self, candidates):
        """
        Score all candidates using hybrid TF-IDF + BM25.

        Args:
            candidates: List of candidate dicts.

        Returns:
            list[float]: Scores between 0.0 and 1.0 for each candidate.
        """
        texts = [self.build_candidate_text(c) for c in candidates]

        # TF-IDF scoring
        if HAS_SKLEARN:
            tfidf_scores = self._tfidf_score(texts)
        else:
            tfidf_scores = self._simple_keyword_score(texts)

        # BM25 scoring
        bm25_scores = self._bm25_score(texts)

        # Normalize both to [0, 1]
        tfidf_norm = self._normalize(tfidf_scores)
        bm25_norm = self._normalize(bm25_scores)

        # Hybrid combination: 60% TF-IDF + 40% BM25
        hybrid = [
            0.6 * t + 0.4 * b
            for t, b in zip(tfidf_norm, bm25_norm)
        ]

        return hybrid

    def _tfidf_score(self, texts):
        """Compute TF-IDF cosine similarity scores."""
        vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
        )

        # Fit on all texts + JD
        all_texts = texts + [self.jd_text]
        tfidf_matrix = vectorizer.fit_transform(all_texts)

        # JD is the last document
        jd_vector = tfidf_matrix[-1:]
        candidate_vectors = tfidf_matrix[:-1]

        # Cosine similarity
        scores = cosine_similarity(candidate_vectors, jd_vector).flatten()
        return scores.tolist()

    def _bm25_score(self, texts, k1=1.5, b=0.75):
        """
        Compute BM25 scores for each candidate against the JD query.

        BM25 is a classic information retrieval scoring function that
        handles term frequency saturation and document length normalization.
        """
        def tokenize(text):
            return re.findall(r"\b\w+\b", text.lower())

        # Tokenize query and documents
        query_tokens = tokenize(self.jd_text)
        doc_tokens_list = [tokenize(t) for t in texts]

        n_docs = len(doc_tokens_list)
        if n_docs == 0:
            return []

        # Document frequencies
        df = Counter()
        for doc_tokens in doc_tokens_list:
            unique_terms = set(doc_tokens)
            for term in unique_terms:
                df[term] += 1

        # Average document length
        avg_dl = sum(len(doc) for doc in doc_tokens_list) / n_docs

        # Unique query terms (for efficiency)
        unique_query = set(query_tokens)

        # Score each document
        scores = []
        for doc_tokens in doc_tokens_list:
            tf = Counter(doc_tokens)
            dl = len(doc_tokens)
            score = 0.0

            for term in unique_query:
                if term not in tf:
                    continue

                term_freq = tf[term]
                doc_freq = df.get(term, 0)

                # IDF component
                idf = math.log(
                    (n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1
                )

                # TF component with BM25 length normalization
                tf_norm = (term_freq * (k1 + 1)) / (
                    term_freq + k1 * (1 - b + b * dl / avg_dl)
                )

                score += idf * tf_norm

            scores.append(score)

        return scores

    def _simple_keyword_score(self, texts):
        """Fallback keyword scoring when sklearn is unavailable."""
        jd_words = set(re.findall(r"\b\w+\b", self.jd_text.lower()))

        # Remove common stop words
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "can", "shall",
            "to", "of", "in", "for", "on", "with", "at", "by", "from",
            "as", "into", "through", "during", "before", "after",
            "and", "but", "or", "not", "no", "this", "that", "these",
            "those", "it", "its", "we", "you", "they", "them", "their",
            "what", "which", "who", "how", "when", "where", "why",
        }
        jd_words -= stop_words

        scores = []
        for text in texts:
            text_words = set(re.findall(r"\b\w+\b", text.lower()))
            overlap = len(jd_words & text_words)
            score = overlap / max(len(jd_words), 1)
            scores.append(score)

        return scores

    @staticmethod
    def _normalize(scores):
        """Min-max normalize scores to [0, 1]."""
        if not scores:
            return scores
        min_s = min(scores)
        max_s = max(scores)
        if max_s <= min_s:
            return [0.5] * len(scores)
        return [(s - min_s) / (max_s - min_s) for s in scores]


class NeuralReRanker:
    """
    Advanced semantic re-ranker using dense vector embeddings via sentence-transformers.
    Loads a local pre-downloaded model to comply with no-network sandbox constraints.
    """
    
    def __init__(self, model_dir):
        from sentence_transformers import SentenceTransformer
        import torch
        import os
        
        # Suppress tokenizers parallelism warning
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        print(f"       Loading neural model from {model_dir}...")
        # Load strictly from the offline local directory
        self.model = SentenceTransformer(model_dir)
        self.jd_text = JD_TEXT
        
    def re_score(self, candidates, top_n=2000):
        """
        Compute dense semantic similarity for the top candidates.
        
        Args:
            candidates: List of top candidates to re-score
            top_n: Number of candidates to actually process (for speed)
            
        Returns:
            list[float]: Neural semantic scores [0, 1]
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        # Build text for all candidates
        scorer = SemanticScorer()
        texts = [scorer.build_candidate_text(c) for c in candidates]
        
        print(f"       Encoding JD and {len(texts)} candidates...")
        # Encode JD and candidates
        jd_embedding = self.model.encode([self.jd_text], show_progress_bar=False)
        cand_embeddings = self.model.encode(texts, show_progress_bar=False, batch_size=32)
        
        # Compute cosine similarity
        similarities = cosine_similarity(cand_embeddings, jd_embedding).flatten()
        
        # Normalize to [0, 1] mapped roughly from the expected cosine sim range
        # Sentence-transformers usually output cosine sims in [0, 1] or slightly negative
        scores = []
        for sim in similarities:
            # Map [-1, 1] to [0, 1] but typical values are 0.2 to 0.8
            norm = max(0.0, min(1.0, (sim + 0.1) / 0.9))
            scores.append(norm)
            
        return scores

