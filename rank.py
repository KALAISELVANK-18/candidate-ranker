#!/usr/bin/env python3
"""
Redrob Intelligent Candidate Ranking System
============================================

Ranks the top 100 candidates from a 100K candidate pool for a
Senior AI Engineer position using a multi-stage AI pipeline:

  Stage 1: Honeypot Detection (anomaly detection)
  Stage 2: Hard Filters (eligibility checks)
  Stage 3: Multi-Dimensional AI Scoring (7 dimensions)
  Stage 4: Top-100 Selection + Reasoning Generation

Usage:
    python rank.py --candidates candidates.jsonl --out submission.csv

Constraints: ≤5 min CPU, ≤16 GB RAM, no GPU, no network.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from ranker.config import SCORING_WEIGHTS
from ranker.loader import load_candidates
from ranker.honeypot import is_honeypot
from ranker.filters import passes_hard_filters
from ranker.scorers import (
    score_title_career,
    score_skill_match,
    score_experience,
    score_company_type,
    score_location,
    score_behavioral,
)
from ranker.semantic import SemanticScorer
from ranker.reasoning import generate_reasoning


def run_pipeline(candidates_path, output_path):
    """
    Execute the full ranking pipeline.

    1. Stream candidates, filtering honeypots and non-fits
    2. Batch-score surviving candidates on 7 dimensions
    3. Select top 100 and generate reasoning
    4. Write submission CSV
    """
    start_time = time.time()

    # =================================================================
    # STAGE 1 & 2: Load, Detect Honeypots, Apply Hard Filters
    # =================================================================
    print("=" * 60)
    print("REDROB INTELLIGENT CANDIDATE RANKING SYSTEM")
    print("=" * 60)
    print(f"\nInput: {candidates_path}")
    print(f"Output: {output_path}")
    print(f"\nStage 1-2: Loading and filtering candidates...")

    filtered_candidates = []
    total_count = 0
    honeypot_count = 0
    filtered_count = 0

    for candidate in load_candidates(candidates_path):
        total_count += 1

        if total_count % 10000 == 0:
            elapsed = time.time() - start_time
            print(f"  [{elapsed:.1f}s] Processed {total_count:,} candidates "
                  f"(kept {len(filtered_candidates):,})...")

        # Honeypot detection
        if is_honeypot(candidate):
            honeypot_count += 1
            continue

        # Hard filters
        if not passes_hard_filters(candidate):
            filtered_count += 1
            continue

        filtered_candidates.append(candidate)

    stage1_time = time.time() - start_time
    print(f"\n  Stage 1-2 complete in {stage1_time:.1f}s:")
    print(f"    Total candidates:    {total_count:,}")
    print(f"    Honeypots detected:  {honeypot_count:,}")
    print(f"    Hard-filtered out:   {filtered_count:,}")
    print(f"    Passing candidates:  {len(filtered_candidates):,}")

    if len(filtered_candidates) < 100:
        print(f"\n  WARNING: Only {len(filtered_candidates)} candidates passed filters.")
        print(f"  Relaxing filters not implemented — proceeding with available candidates.")

    # =================================================================
    # STAGE 3: Multi-Dimensional AI Scoring
    # =================================================================
    print(f"\nStage 3: Scoring {len(filtered_candidates):,} candidates...")

    # 3a: Semantic scoring (batch operation — TF-IDF + BM25)
    print(f"  [3a] Computing semantic scores (TF-IDF + BM25)...")
    semantic_start = time.time()
    semantic_scorer = SemanticScorer()
    semantic_scores = semantic_scorer.score_all(filtered_candidates)
    print(f"       Done in {time.time() - semantic_start:.1f}s")

    # 3b: Score each candidate on all 6 rule-based dimensions
    print(f"  [3b] Computing rule-based dimension scores...")
    scoring_start = time.time()

    results = []
    for i, candidate in enumerate(filtered_candidates):
        scores = {
            "title_career": score_title_career(candidate),
            "skill_match": score_skill_match(candidate),
            "experience": score_experience(candidate),
            "company_type": score_company_type(candidate),
            "location": score_location(candidate),
            "behavioral": score_behavioral(candidate),
            "semantic": semantic_scores[i],
        }

        # Weighted composite score
        composite = sum(
            scores[dim] * weight
            for dim, weight in SCORING_WEIGHTS.items()
        )

        results.append({
            "candidate": candidate,
            "scores": scores,
            "composite": composite,
        })

    print(f"       Done in {time.time() - scoring_start:.1f}s")

    # Initial sort to get top candidates for neural re-ranking
    results.sort(key=lambda x: (-x["composite"], x["candidate"]["candidate_id"]))

    # =================================================================
    # STAGE 3.5: Neural Re-ranking
    # =================================================================
    top_k = min(2000, len(results))
    top_for_rerank = results[:top_k]
    
    model_dir = Path(__file__).parent / "model" / "all-MiniLM-L6-v2"
    if model_dir.exists():
        print(f"\nStage 3.5: Neural Re-ranking top {top_k} candidates...")
        rerank_start = time.time()
        
        # Import dynamically so we don't crash if torch isn't installed and model doesn't exist
        from ranker.semantic import NeuralReRanker
        reranker = NeuralReRanker(str(model_dir))
        
        neural_scores = reranker.re_score([r["candidate"] for r in top_for_rerank])
        
        for i, r in enumerate(top_for_rerank):
            # Blend TF-IDF (keyword precision) with neural (semantic depth)
            # TF-IDF catches exact matches; neural catches meaning similarity
            tfidf_score = r["scores"]["semantic"]  # original TF-IDF+BM25 score
            r["scores"]["semantic"] = 0.3 * tfidf_score + 0.7 * neural_scores[i]
            # Recompute composite score
            r["composite"] = sum(
                r["scores"][dim] * weight
                for dim, weight in SCORING_WEIGHTS.items()
            )
        print(f"       Done in {time.time() - rerank_start:.1f}s")
    else:
        print("\nStage 3.5: Skipped (offline Neural model not found)")

    # =================================================================
    # STAGE 4: Top-100 Selection + Reasoning Generation
    # =================================================================
    print(f"\nStage 4: Selecting top 100 and generating reasoning...")

    # Sort again by rounded composite score (descending), then candidate_id (ascending for ties)
    results.sort(key=lambda x: (-round(x["composite"], 4), x["candidate"]["candidate_id"]))

    # Take top 100
    top_n = min(100, len(results))
    top_candidates = results[:top_n]

    # Generate reasoning and build output rows
    output_rows = []
    for rank, result in enumerate(top_candidates, 1):
        reasoning = generate_reasoning(
            result["candidate"],
            result["scores"],
            result["composite"],
            rank,
        )
        output_rows.append({
            "candidate_id": result["candidate"]["candidate_id"],
            "rank": rank,
            "score": round(result["composite"], 4),
            "reasoning": reasoning,
        })

    # =================================================================
    # Write CSV
    # =================================================================
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["candidate_id", "rank", "score", "reasoning"],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    # =================================================================
    # Summary
    # =================================================================
    total_time = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"PIPELINE COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Total runtime:   {total_time:.1f}s")
    print(f"  Output file:     {output_path}")
    print(f"  Candidates ranked: {top_n}")

    # Print top 10 summary
    print(f"\n{'─' * 60}")
    print(f"TOP 10 CANDIDATES:")
    print(f"{'─' * 60}")
    for row in output_rows[:10]:
        cid = row["candidate_id"]
        score = row["score"]
        reasoning_preview = row["reasoning"][:90]
        print(f"  #{row['rank']:2d} | {cid} | score: {score:.4f}")
        print(f"       {reasoning_preview}...")
        print()

    # Print score distribution
    if output_rows:
        scores_list = [r["score"] for r in output_rows]
        print(f"{'─' * 60}")
        print(f"SCORE DISTRIBUTION:")
        print(f"  Top 1:    {scores_list[0]:.4f}")
        print(f"  Top 10:   {scores_list[min(9, len(scores_list)-1)]:.4f}")
        print(f"  Top 50:   {scores_list[min(49, len(scores_list)-1)]:.4f}")
        print(f"  Top 100:  {scores_list[-1]:.4f}")
        print(f"  Range:    {scores_list[-1]:.4f} — {scores_list[0]:.4f}")

    return output_rows


def main():
    parser = argparse.ArgumentParser(
        description="Redrob Intelligent Candidate Ranking System — "
                    "Rank top 100 candidates from 100K for a Senior AI Engineer role.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rank.py --candidates candidates.jsonl --out submission.csv
  python rank.py --candidates sample_candidates.json --out test.csv
  python rank.py --candidates candidates.jsonl.gz --out submission.csv
        """,
    )
    parser.add_argument(
        "--candidates",
        required=True,
        help="Path to candidates file (.jsonl, .json, or .jsonl.gz)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output path for submission CSV",
    )

    args = parser.parse_args()

    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        print(f"Error: {candidates_path} not found")
        sys.exit(1)

    run_pipeline(str(candidates_path), args.out)


if __name__ == "__main__":
    main()
