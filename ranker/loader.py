"""
Candidate data loader.
Supports JSONL, JSON, and gzipped JSONL formats.
Uses streaming to handle large files efficiently.
"""

import gzip
import json
from pathlib import Path


def load_candidates(filepath):
    """
    Stream candidates from a data file, yielding one candidate dict at a time.

    Supports:
    - .jsonl — one JSON object per line
    - .json — a JSON array of candidate objects
    - .jsonl.gz / .gz — gzipped JSONL

    Args:
        filepath: Path to the candidates file.

    Yields:
        dict: A single candidate record.
    """
    filepath = str(filepath)

    if filepath.endswith(".json"):
        yield from _load_json(filepath)
    elif filepath.endswith(".gz"):
        yield from _load_gzipped_jsonl(filepath)
    else:
        yield from _load_jsonl(filepath)


def _load_jsonl(filepath):
    """Load from JSONL (one JSON object per line)."""
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _load_json(filepath):
    """Load from a JSON file (array of objects)."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        if isinstance(data, list):
            yield from data
        else:
            yield data


def _load_gzipped_jsonl(filepath):
    """Load from gzipped JSONL."""
    with gzip.open(filepath, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
