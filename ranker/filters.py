"""
Hard Elimination Filters.

Quickly remove candidates who are clearly not a fit before expensive scoring.
These filters encode the JD's explicit disqualifiers and basic eligibility.
"""

from datetime import datetime, date

from .config import (
    NON_FIT_TITLE_PHRASES,
    MIN_EXPERIENCE,
    MAX_EXPERIENCE,
    MAX_INACTIVE_DAYS,
    MIN_RESPONSE_RATE,
    REFERENCE_DATE,
)


# Pre-compute reference date
_REFERENCE_DATE = datetime.strptime(REFERENCE_DATE, "%Y-%m-%d").date()

# Keywords that indicate AI/ML work in career descriptions
_ML_CAREER_MARKERS = [
    "machine learning", "deep learning", "ml", "ai", "nlp",
    "neural network", "model", "embedding", "retrieval",
    "data science", "recommendation", "ranking", "search",
    "natural language", "transformer", "prediction",
    "classification", "training", "inference",
]

# AI/ML title markers
_ML_TITLE_MARKERS = [
    "ml", "ai", "data scientist", "machine learning",
    "deep learning", "nlp", "research engineer",
    "data science", "applied scientist",
]


def passes_hard_filters(candidate):
    """
    Check if a candidate passes basic eligibility filters.

    These are fast, boolean checks that eliminate obvious non-fits:
    - Experience too low or too high
    - Non-technical title with no AI/ML career evidence
    - Completely inactive and unresponsive
    - Empty career history

    Args:
        candidate: A candidate dict.

    Returns:
        bool: True if the candidate should proceed to scoring.
    """
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    career = candidate.get("career_history", [])

    yoe = profile.get("years_of_experience", 0)
    current_title = profile.get("current_title", "").lower().strip()

    # ---- Filter 1: Experience range ----
    if yoe < MIN_EXPERIENCE or yoe > MAX_EXPERIENCE:
        return False

    # ---- Filter 2: Non-fit title with NO AI/ML career evidence ----
    is_non_fit_title = any(phrase in current_title for phrase in NON_FIT_TITLE_PHRASES)

    if is_non_fit_title:
        # Give them a chance if their career history shows AI/ML work
        has_ml_in_career = _has_ml_career_evidence(career)
        if not has_ml_in_career:
            return False

    # ---- Filter 3: Completely inactive AND unresponsive ----
    last_active = signals.get("last_active_date", "")
    response_rate = signals.get("recruiter_response_rate", 0)

    if last_active:
        try:
            last_active_date = datetime.strptime(last_active, "%Y-%m-%d").date()
            days_inactive = (_REFERENCE_DATE - last_active_date).days
            # Only filter if BOTH very inactive AND very unresponsive
            if days_inactive > MAX_INACTIVE_DAYS and response_rate < MIN_RESPONSE_RATE:
                return False
        except (ValueError, TypeError):
            pass

    # ---- Filter 4: Empty career history ----
    if not career:
        return False

    return True


def _has_ml_career_evidence(career):
    """
    Check if any career history entry shows evidence of AI/ML work.

    Looks at both job titles and descriptions for ML-related keywords.
    """
    for job in career:
        title = job.get("title", "").lower()
        desc = job.get("description", "").lower()

        # Check title for ML markers
        if any(marker in title for marker in _ML_TITLE_MARKERS):
            return True

        # Check description for ML markers (need at least 2 to be meaningful)
        ml_keyword_count = sum(1 for kw in _ML_CAREER_MARKERS if kw in desc)
        if ml_keyword_count >= 2:
            return True

    return False
