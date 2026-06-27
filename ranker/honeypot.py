"""
Honeypot Detection Module.

Identifies ~80 candidates with subtly impossible profiles that the challenge
organizers planted as traps. Honeypot rate > 10% in top 100 = disqualification.

Detection strategy: Flag statistical anomalies in profiles that indicate
fabricated or impossible candidate records.
"""


def is_honeypot(candidate):
    """
    Detect if a candidate has a honeypot (impossible) profile.

    Checks for multiple anomaly signals and flags the candidate as a honeypot
    if the anomaly score exceeds the threshold.

    Args:
        candidate: A candidate dict from the JSONL data.

    Returns:
        bool: True if the candidate is likely a honeypot.
    """
    anomaly_score = 0
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    education = candidate.get("education", [])
    yoe = profile.get("years_of_experience", 0)

    # ---- Check 1: Expert proficiency with 0 or near-zero duration ----
    # "Expert in 10 skills with 0 years used" is explicitly called out
    expert_zero_duration = 0
    for s in skills:
        if s.get("proficiency") == "expert" and s.get("duration_months", 0) <= 1:
            expert_zero_duration += 1
    if expert_zero_duration >= 3:
        anomaly_score += 3
    elif expert_zero_duration >= 1:
        anomaly_score += 1

    # ---- Check 2: Career duration exceeds years of experience ----
    # "8 years of experience at a company founded 3 years ago"
    total_career_months = sum(j.get("duration_months", 0) for j in career)
    if yoe > 0:
        expected_max_months = yoe * 12 + 24  # Allow 2 years of overlap/rounding
        if total_career_months > expected_max_months * 1.5:
            anomaly_score += 2

    # ---- Check 3: Single role duration > total experience ----
    for job in career:
        job_duration = job.get("duration_months", 0)
        if yoe > 0 and job_duration > (yoe * 12 + 12):
            anomaly_score += 2

    # ---- Check 4: Too many expert skills for junior experience ----
    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    if expert_count >= 5 and yoe < 3:
        anomaly_score += 2
    elif expert_count >= 8 and yoe < 5:
        anomaly_score += 2

    # ---- Check 5: High endorsements on very short-duration skills ----
    suspicious_endorsements = 0
    for s in skills:
        endorsements = s.get("endorsements", 0)
        duration = s.get("duration_months", 0)
        if endorsements > 40 and duration < 3:
            suspicious_endorsements += 1
        elif endorsements > 50 and duration < 6:
            suspicious_endorsements += 1
    if suspicious_endorsements >= 2:
        anomaly_score += 2
    elif suspicious_endorsements >= 1:
        anomaly_score += 1

    # ---- Check 6: Impossible career timeline ----
    for job in career:
        start = job.get("start_date", "")
        end = job.get("end_date")
        if end and start and end < start:
            anomaly_score += 3  # End date before start date

    # ---- Check 7: Massive skill count with very low experience ----
    if len(skills) > 15 and yoe < 2:
        anomaly_score += 2

    # ---- Check 8: Education timeline anomalies ----
    for edu in education:
        start_year = edu.get("start_year", 0)
        end_year = edu.get("end_year", 0)
        if start_year > 0 and end_year > 0:
            if end_year < start_year:
                anomaly_score += 2  # Graduated before starting
            elif (end_year - start_year) > 10:
                anomaly_score += 1  # Unreasonably long education

    # ---- Check 9: Assessment scores without corresponding skills ----
    assessments = signals.get("skill_assessment_scores", {})
    skill_names = {s.get("name", "").lower() for s in skills}
    if assessments:
        assessed_skills_not_listed = 0
        for assessed_skill in assessments:
            if assessed_skill.lower() not in skill_names:
                assessed_skills_not_listed += 1
        if assessed_skills_not_listed >= 3:
            anomaly_score += 1

    # ---- Check 10: Contradictory signals ----
    # Profile completeness 100% but very sparse profile
    if signals.get("profile_completeness_score", 0) >= 99:
        if not profile.get("summary") or len(profile.get("summary", "")) < 20:
            anomaly_score += 1
        if not career:
            anomaly_score += 2

    # ---- Threshold: Flag as honeypot if anomaly score >= 3 ----
    return anomaly_score >= 3
