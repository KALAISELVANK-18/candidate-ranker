"""
Scoring Dimensions for Candidate Ranking.

Six scoring functions, each returning a float [0.0, 1.0]:
1. Title & Career Trajectory (25%)
2. Skill Match with Authenticity (15%)
3. Experience Band (10%)
4. Company Type (10%)
5. Location Fit (5%)
6. Behavioral Hireability (15%)

The 7th dimension (Semantic: 20%) is in semantic.py because it
requires batch processing and sklearn.
"""

import math
from datetime import datetime, date

from .config import (
    TIER_1_TITLE_PHRASES,
    TIER_2_TITLE_PHRASES,
    TIER_3_TITLE_PHRASES,
    NON_FIT_TITLE_PHRASES,
    MUST_HAVE_SKILL_GROUPS,
    NICE_TO_HAVE_SKILLS,
    CV_SPEECH_ROBOTICS_SKILLS,
    AI_ML_CAREER_KEYWORDS,
    CONSULTING_FIRMS,
    GENERIC_COMPANIES,
    INDIA_PREFERRED_CITIES,
    INDIA_ACCEPTABLE_CITIES,
    BEHAVIORAL_WEIGHTS,
    IDEAL_EXPERIENCE_CENTER,
    IDEAL_EXPERIENCE_SIGMA,
    REFERENCE_DATE,
)


# Pre-compute reference date
_REF_DATE = datetime.strptime(REFERENCE_DATE, "%Y-%m-%d").date()


# ============================================================================
# 1. TITLE & CAREER TRAJECTORY SCORE (weight: 0.25)
# ============================================================================

def score_title_career(candidate):
    """
    Score based on current title relevance and career trajectory toward AI/ML.

    This is the MOST important scorer because the JD explicitly says:
    - "A candidate who has all the AI keywords but title is Marketing Manager
       is not a fit"
    - "A candidate whose career history shows they built a recommendation system
       at a product company, they're a fit"

    Returns:
        float: Score between 0.0 and 1.0
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])

    current_title = profile.get("current_title", "").lower().strip()

    # --- Score the current title ---
    title_score = _classify_title(current_title)

    # --- Analyze career trajectory ---
    career_scores = []
    for job in career:
        job_title = job.get("title", "").lower().strip()
        job_desc = job.get("description", "").lower()

        # Title relevance of this job
        job_title_score = _classify_title(job_title)

        # ML keyword density in job description
        ml_keyword_count = sum(1 for kw in AI_ML_CAREER_KEYWORDS if kw in job_desc)
        desc_ml_score = min(ml_keyword_count / 6.0, 1.0)

        # Combined job score (title + description evidence)
        job_score = 0.4 * job_title_score + 0.6 * desc_ml_score
        career_scores.append(job_score)

    # Weight recent roles more heavily
    if career_scores:
        weights = [1.0 / (i + 1) for i in range(len(career_scores))]
        total_weight = sum(weights)
        career_score = sum(s * w for s, w in zip(career_scores, weights)) / total_weight
    else:
        career_score = 0.0

    # --- Career trajectory bonus ---
    # Progression toward ML (recent roles more ML-focused than earlier ones)
    trajectory_bonus = 0.0
    if len(career_scores) >= 2:
        recent_avg = sum(career_scores[:2]) / min(2, len(career_scores))
        older_avg = sum(career_scores[-2:]) / min(2, len(career_scores))
        if recent_avg > older_avg + 0.1:
            trajectory_bonus = 0.1  # Growing toward ML

    # --- Combine ---
    combined = 0.35 * title_score + 0.50 * career_score + 0.15 * trajectory_bonus

    # Synergy bonus: strong title AND strong career = extra credit
    if title_score >= 0.8 and career_score >= 0.5:
        combined = min(combined * 1.15, 1.0)

    # Strong career evidence can partially override a weak title
    if title_score < 0.3 and career_score >= 0.6:
        combined = max(combined, career_score * 0.65)

    return min(max(combined, 0.0), 1.0)


def _classify_title(title):
    """Classify a job title into relevance tiers."""
    title = title.lower().strip()

    # Tier 1: Direct AI/ML engineering roles
    if any(phrase in title for phrase in TIER_1_TITLE_PHRASES):
        return 1.0

    # Tier 2: Adjacent technical roles
    if any(phrase in title for phrase in TIER_2_TITLE_PHRASES):
        return 0.5

    # Tier 3: DevOps/Cloud adjacent
    if any(phrase in title for phrase in TIER_3_TITLE_PHRASES):
        return 0.25

    # Non-fit: Non-technical roles
    if any(phrase in title for phrase in NON_FIT_TITLE_PHRASES):
        return 0.02

    # Unknown title — slightly above non-fit
    return 0.15


# ============================================================================
# 2. SKILL MATCH SCORE (weight: 0.15)
# ============================================================================

def score_skill_match(candidate):
    """
    Score based on skill alignment with JD, with authenticity verification.

    Key innovation: Cross-validates skill claims against career history text.
    A candidate with "expert in FAISS" whose career is all accounting gets
    penalized (likely keyword stuffer).

    Returns:
        float: Score between 0.0 and 1.0
    """
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    skill_names_lower = [s.get("name", "").lower() for s in skills]

    # Concatenate all career descriptions for cross-validation
    career_text = " ".join(
        job.get("description", "").lower() for job in career
    )

    # --- Must-have skill groups ---
    must_have_score = 0.0
    for group_name, group_keywords in MUST_HAVE_SKILL_GROUPS.items():
        has_in_skills = any(
            any(kw in skill_name for kw in group_keywords)
            for skill_name in skill_names_lower
        )
        has_in_career = any(kw in career_text for kw in group_keywords)

        if has_in_skills and has_in_career:
            must_have_score += 1.0   # Strong: claimed AND evidenced
        elif has_in_career:
            must_have_score += 0.7   # Good: evidenced but not listed
        elif has_in_skills:
            must_have_score += 0.3   # Weak: claimed but not evidenced

    must_have_score /= len(MUST_HAVE_SKILL_GROUPS)

    # --- Nice-to-have skills ---
    nice_in_skills = sum(
        1 for sn in skill_names_lower
        if any(ns in sn for ns in NICE_TO_HAVE_SKILLS)
    )
    nice_in_career = sum(
        1 for ns in NICE_TO_HAVE_SKILLS if ns in career_text
    )
    nice_score = min((nice_in_skills * 0.7 + nice_in_career * 0.3) / 8.0, 1.0)

    # --- Skill Authenticity Check (UNIQUE feature) ---
    # Count AI-related skills claimed vs AI keywords in career text
    ai_skill_count = 0
    for sn in skill_names_lower:
        if any(ns in sn for ns in NICE_TO_HAVE_SKILLS):
            ai_skill_count += 1
        if any(
            any(kw in sn for kw in group_kws)
            for group_kws in MUST_HAVE_SKILL_GROUPS.values()
        ):
            ai_skill_count += 1

    ai_career_evidence = sum(1 for kw in AI_ML_CAREER_KEYWORDS if kw in career_text)

    authenticity = 1.0
    if ai_skill_count > 5 and ai_career_evidence < 3:
        authenticity = 0.35   # Many AI skills claimed, little career evidence
    elif ai_skill_count > 3 and ai_career_evidence < 1:
        authenticity = 0.20   # Very suspicious

    # --- CV/Speech/Robotics penalty ---
    # JD: "People whose primary expertise is CV, speech, or robotics
    #       without significant NLP/IR exposure"
    cv_speech_count = sum(
        1 for sn in skill_names_lower
        if any(cs in sn for cs in CV_SPEECH_ROBOTICS_SKILLS)
    )
    nlp_ir_count = sum(
        1 for sn in skill_names_lower
        if any(ns in sn for ns in [
            "nlp", "natural language", "information retrieval",
            "text mining", "search", "ranking", "retrieval",
            "semantic", "embedding",
        ])
    )

    cv_penalty = 1.0
    if cv_speech_count >= 3 and nlp_ir_count == 0:
        cv_penalty = 0.6   # Primarily CV/speech without NLP/IR

    # --- Proficiency bonus ---
    relevant_skills = [
        s for s in skills
        if any(ns in s.get("name", "").lower() for ns in NICE_TO_HAVE_SKILLS)
        or any(
            any(kw in s.get("name", "").lower() for kw in group_kws)
            for group_kws in MUST_HAVE_SKILL_GROUPS.values()
        )
    ]
    proficiency_bonus = 0.0
    if relevant_skills:
        prof_map = {"beginner": 0.2, "intermediate": 0.5, "advanced": 0.8, "expert": 1.0}
        avg_prof = sum(
            prof_map.get(s.get("proficiency", "beginner"), 0.2)
            for s in relevant_skills
        ) / len(relevant_skills)
        proficiency_bonus = avg_prof * 0.1

    # --- Combine ---
    raw_score = 0.50 * must_have_score + 0.30 * nice_score + 0.20 * proficiency_bonus
    final_score = raw_score * authenticity * cv_penalty

    return min(max(final_score, 0.0), 1.0)


# ============================================================================
# 3. EXPERIENCE BAND SCORE (weight: 0.10)
# ============================================================================

def score_experience(candidate):
    """
    Score based on years of experience using a Gaussian centered at the ideal.

    JD says: "5-9 years, ideal 6-8 years."
    We use a Gaussian centered at 7 years (IDEAL_EXPERIENCE_CENTER).

    Returns:
        float: Score between 0.0 and 1.0
    """
    yoe = candidate.get("profile", {}).get("years_of_experience", 0)

    # Gaussian scoring
    score = math.exp(
        -((yoe - IDEAL_EXPERIENCE_CENTER) ** 2)
        / (2 * IDEAL_EXPERIENCE_SIGMA ** 2)
    )

    # Bonus for being in the JD's stated sweet spot
    if 5.0 <= yoe <= 9.0:
        score = min(score * 1.1, 1.0)

    # Mild penalty for very junior (< 3 years)
    if yoe < 3.0:
        score *= 0.5

    # Mild penalty for very senior (likely not coding)
    if yoe > 15.0:
        score *= 0.7

    return min(max(score, 0.0), 1.0)


# ============================================================================
# 4. COMPANY TYPE SCORE (weight: 0.10)
# ============================================================================

def score_company_type(candidate):
    """
    Score based on product company vs consulting-only career.

    JD explicitly says: "People who have only worked at consulting firms
    (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini, etc.) in their
    entire career — we've had bad fit experiences."

    BUT: "If you're currently at one of these companies but have prior
    product-company experience, that's fine."

    Returns:
        float: Score between 0.0 and 1.0
    """
    career = candidate.get("career_history", [])

    if not career:
        return 0.0

    consulting_months = 0
    product_months = 0
    generic_months = 0
    consulting_jobs = 0
    product_jobs = 0
    total_jobs = len(career)

    for job in career:
        company = job.get("company", "").lower().strip()
        duration = job.get("duration_months", 0)

        if any(cf in company for cf in CONSULTING_FIRMS):
            consulting_months += duration
            consulting_jobs += 1
        elif any(gc in company for gc in GENERIC_COMPANIES):
            generic_months += duration
        else:
            product_months += duration
            product_jobs += 1

    total_months = consulting_months + product_months + generic_months

    # Entire career at consulting = heavy penalty
    if consulting_jobs == total_jobs and total_jobs > 0:
        return 0.05

    # Mostly consulting but some product experience
    if consulting_months > 0 and product_months > 0:
        product_ratio = product_months / max(total_months, 1)
        return 0.30 + 0.55 * product_ratio

    # All product company experience
    if product_jobs > 0 and consulting_jobs == 0:
        return min(0.60 + 0.40 * min(product_jobs / 3, 1.0), 1.0)

    # Mix with generic/unknown companies only
    if product_jobs == 0 and consulting_jobs == 0:
        return 0.40

    return 0.40


# ============================================================================
# 5. LOCATION SCORE (weight: 0.05)
# ============================================================================

def score_location(candidate):
    """
    Score based on location fit for Pune/Noida hybrid role.

    JD says: "Pune/Noida-preferred but flexible. Candidates in Hyderabad,
    Pune, Mumbai, Delhi NCR welcome. Outside India: case-by-case."

    Returns:
        float: Score between 0.0 and 1.0
    """
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    location = profile.get("location", "").lower().strip()
    country = profile.get("country", "").lower().strip()
    willing_to_relocate = signals.get("willing_to_relocate", False)

    # Preferred Indian cities (Pune, Noida, Delhi NCR)
    if any(city in location for city in INDIA_PREFERRED_CITIES):
        return 1.0

    # Acceptable Indian cities
    if any(city in location for city in INDIA_ACCEPTABLE_CITIES):
        return 0.85

    # In India but not in listed cities
    if country == "india":
        return 0.75 if willing_to_relocate else 0.60

    # Outside India but willing to relocate
    if willing_to_relocate:
        return 0.35

    # Outside India, not willing to relocate
    return 0.15


# ============================================================================
# 6. BEHAVIORAL HIREABILITY SCORE (weight: 0.15)
# ============================================================================

def score_behavioral(candidate):
    """
    Score based on behavioral engagement signals from the Redrob platform.

    Key insight from JD: "A perfect-on-paper candidate who hasn't logged in
    for 6 months and has a 5% recruiter response rate is, for hiring
    purposes, not actually available."

    Returns:
        float: Score between 0.0 and 1.0
    """
    signals = candidate.get("redrob_signals", {})
    dimension_scores = {}

    # --- Recruiter response rate (most important behavioral signal) ---
    dimension_scores["recruiter_response_rate"] = signals.get("recruiter_response_rate", 0)

    # --- Open to work flag ---
    dimension_scores["open_to_work"] = 1.0 if signals.get("open_to_work_flag", False) else 0.3

    # --- Recency of activity ---
    last_active = signals.get("last_active_date", "")
    try:
        last_date = datetime.strptime(last_active, "%Y-%m-%d").date()
        days_since = (_REF_DATE - last_date).days
        if days_since <= 30:
            dimension_scores["recency"] = 1.0
        elif days_since <= 90:
            dimension_scores["recency"] = 0.8
        elif days_since <= 180:
            dimension_scores["recency"] = 0.5
        elif days_since <= 365:
            dimension_scores["recency"] = 0.3
        else:
            dimension_scores["recency"] = 0.1
    except (ValueError, TypeError):
        dimension_scores["recency"] = 0.3

    # --- Profile completeness ---
    dimension_scores["profile_completeness"] = (
        signals.get("profile_completeness_score", 0) / 100.0
    )

    # --- Notice period (JD: "We'd love sub-30-day. Can buy out up to 30 days.") ---
    notice = signals.get("notice_period_days", 90)
    if notice <= 30:
        dimension_scores["notice_period"] = 1.0
    elif notice <= 60:
        dimension_scores["notice_period"] = 0.7
    elif notice <= 90:
        dimension_scores["notice_period"] = 0.4
    else:
        dimension_scores["notice_period"] = 0.15

    # --- GitHub activity ---
    github = signals.get("github_activity_score", -1)
    if github < 0:
        dimension_scores["github_activity"] = 0.2
    else:
        dimension_scores["github_activity"] = min(github / 70.0, 1.0)

    # --- Interview completion rate ---
    dimension_scores["interview_completion"] = signals.get("interview_completion_rate", 0.5)

    # --- Saved by recruiters (market demand signal) ---
    saved = signals.get("saved_by_recruiters_30d", 0)
    dimension_scores["saved_by_recruiters"] = min(saved / 15.0, 1.0)

    # --- Verification signals ---
    dimension_scores["verified_email"] = 1.0 if signals.get("verified_email", False) else 0.0
    dimension_scores["verified_phone"] = 1.0 if signals.get("verified_phone", False) else 0.0
    dimension_scores["linkedin_connected"] = (
        1.0 if signals.get("linkedin_connected", False) else 0.0
    )

    # --- Offer acceptance rate ---
    oar = signals.get("offer_acceptance_rate", -1)
    dimension_scores["offer_acceptance"] = 0.5 if oar < 0 else oar

    # --- Weighted composite ---
    composite = sum(
        dimension_scores.get(signal, 0) * weight
        for signal, weight in BEHAVIORAL_WEIGHTS.items()
    )

    return min(max(composite, 0.0), 1.0)
