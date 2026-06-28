# Redrob Intelligent Candidate Ranking System

An AI-powered candidate ranking system for the **Intelligent Candidate Discovery & Ranking Challenge**. Shortlists the top 100 candidates from a 100,000-candidate pool for a Senior AI Engineer role.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run on full dataset
python rank.py --candidates candidates.jsonl --out submission.csv

# Validate submission
python validate_submission.py submission.csv
```

## Architecture

A **4-stage hybrid pipeline** combining Classical Information Retrieval, Feature Engineering, and Deep Learning:

1. **Honeypot Detection** — Statistical anomaly detection to eliminate obvious fake profiles
2. **Hard Filters** — Fast elimination of non-fits (wrong experience band, non-tech titles, inactive)
3. **Multi-Dimensional Feature & IR Scoring** — 7 weighted dimensions combining Information Retrieval (TF-IDF/BM25) and handcrafted features
4. **Neural Re-Ranking** — Deep Semantic matching using `all-MiniLM-L6-v2` on the Top 2000 candidates
5. **Top-100 Selection + Reasoning** — Fact-based justifications for each ranked candidate

### 7 Scoring Dimensions

| # | Dimension | Weight | Technique |
|---|-----------|--------|-----------|
| 1 | Title & Career Trajectory | 25% | NLP keyword analysis + trajectory pattern matching |
| 2 | Semantic JD Match | 20% | TF-IDF (Lexical Precision) + Neural Embeddings (Semantic Depth) |
| 3 | Skill Match w/ Authenticity | 15% | Cross-validation of skill claims vs career text |
| 4 | Behavioral Hireability | 15% | Composite scoring of 23 engagement signals |
| 5 | Experience Band | 10% | Gaussian scoring centered at JD's ideal (5-9 yrs) |
| 6 | Company Type | 10% | Product vs consulting-only career classification |
| 7 | Location Fit | 5% | India/relocation preference scoring |

### Key Innovations

- **Career Trajectory Analysis**: Analyzes career *progression* toward AI/ML, not just current title
- **Skill Authenticity Verification**: Cross-validates skill claims against career descriptions to catch keyword stuffers
- **Fast Lexical + Deep Semantic Hybrid**: Uses CPU-friendly BM25/TF-IDF to retrieve the top 2000, then applies expensive Deep Learning Embeddings (MiniLM) only to the highest-potential candidates.
- **Offline ML Inference**: Model weights are packaged inside the repository, completely bypassing the sandbox network limitations.

## Project Structure

```
rank.py                  # CLI entry point + pipeline orchestration
model/
  all-MiniLM-L6-v2/      # Pre-downloaded neural model for offline inference
ranker/
  __init__.py            # Package init
  config.py              # JD requirements, weights, constants
  loader.py              # JSONL/JSON/gzip streaming loader
  honeypot.py            # Honeypot detection (10 anomaly checks)
  filters.py             # Hard elimination filters
  scorers.py             # Feature Engineering scorers
  semantic.py            # TF-IDF + BM25 + MiniLM Semantic Scoring
  reasoning.py           # Fact-based reasoning generator
requirements.txt         # Dependencies (scikit-learn, sentence-transformers)
```

## Compute Profile

| Constraint | Actual |
|------------|--------|
| Runtime | ~30-60 seconds on CPU |
| Memory | ~2-4 GB peak |
| GPU | Not used |
| Network | Not used |
| Dependencies | scikit-learn, numpy |

## Reproduce Command

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```
