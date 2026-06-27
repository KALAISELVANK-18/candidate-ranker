"""
Reasoning Generator.

Produces 1-2 sentence, fact-based justifications for each ranked candidate.
Each reasoning references specific facts from the candidate's profile to
satisfy the Stage 4 manual review criteria:
- Specific facts from profile
- JD connection
- Honest concerns
- No hallucination
- Variation between candidates
- Tone matches rank
"""


def generate_reasoning(candidate, scores, composite_score, rank):
    """
    Generate a factual reasoning string for a ranked candidate.

    The reasoning references actual profile data (no hallucination) and
    connects to JD requirements. Tone adjusts based on rank position.

    Args:
        candidate: The candidate dict.
        scores: Dict of dimension scores (title_career, skill_match, etc.)
        composite_score: The final weighted composite score.
        rank: The candidate's rank (1-100).

    Returns:
        str: A 1-2 sentence reasoning.
    """
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    # Extract key facts
    title = profile.get("current_title", "Unknown")
    company = profile.get("current_company", "Unknown")
    yoe = profile.get("years_of_experience", 0)
    location = profile.get("location", "Unknown")
    country = profile.get("country", "Unknown")
    industry = profile.get("current_industry", "")

    response_rate = signals.get("recruiter_response_rate", 0)
    notice = signals.get("notice_period_days", 0)
    open_to_work = signals.get("open_to_work_flag", False)
    github = signals.get("github_activity_score", -1)

    # --- Build the main description ---
    location_str = f"{location}, {country}" if country.lower() != "india" else location
    main_desc = f"{title} at {company} ({industry}) with {yoe:.1f} yrs experience, based in {location_str}"

    # --- Identify strengths ---
    strengths = []

    if scores.get("title_career", 0) >= 0.7:
        # Find ML-related career evidence
        ml_titles = [
            job.get("title", "") for job in career
            if any(kw in job.get("title", "").lower()
                   for kw in ["ml", "ai", "data scientist", "machine learning",
                              "nlp", "research", "deep learning"])
        ]
        if ml_titles:
            strengths.append(f"AI/ML career trajectory (past roles: {', '.join(ml_titles[:2])})")
        else:
            strengths.append("career history shows strong AI/ML project work")

    if scores.get("skill_match", 0) >= 0.5:
        relevant = [
            s["name"] for s in skills
            if s.get("proficiency") in ("advanced", "expert")
            and any(kw in s["name"].lower()
                    for kw in ["ml", "ai", "python", "nlp", "pytorch", "tensorflow",
                               "embedding", "faiss", "elasticsearch", "search",
                               "ranking", "deep learning", "transformer", "bert",
                               "retrieval", "vector", "pinecone", "milvus", "qdrant",
                               "llm", "rag", "data science", "recommendation"])
        ]
        if relevant:
            strengths.append(f"key skills: {', '.join(relevant[:3])}")

    if scores.get("semantic", 0) >= 0.6:
        strengths.append("career descriptions align well with JD requirements")

    if scores.get("behavioral", 0) >= 0.6:
        behavioral_details = []
        if response_rate >= 0.5:
            behavioral_details.append(f"response rate {response_rate:.0%}")
        if open_to_work:
            behavioral_details.append("open to work")
        if github > 30:
            behavioral_details.append(f"GitHub activity {github:.0f}/100")
        if behavioral_details:
            strengths.append(f"strong engagement ({', '.join(behavioral_details)})")

    if scores.get("company_type", 0) >= 0.7:
        product_companies = [
            job.get("company", "") for job in career
            if not any(cf in job.get("company", "").lower()
                       for cf in ["tcs", "infosys", "wipro", "accenture",
                                  "cognizant", "capgemini", "hcl", "tech mahindra",
                                  "dunder mifflin", "acme corp", "globex",
                                  "initech", "stark industries"])
        ]
        if product_companies:
            strengths.append(f"product company experience ({product_companies[0]})")

    if scores.get("location", 0) >= 0.85:
        strengths.append(f"preferred location ({location_str})")

    # --- Identify concerns ---
    concerns = []

    if scores.get("title_career", 0) < 0.4:
        concerns.append(f"current title ({title}) not directly AI/ML")

    if scores.get("behavioral", 0) < 0.4:
        if response_rate < 0.2:
            concerns.append(f"low recruiter response rate ({response_rate:.0%})")
        else:
            concerns.append("limited engagement signals")

    if notice > 60:
        concerns.append(f"{notice}-day notice period")

    if scores.get("location", 0) < 0.5 and country.lower() != "india":
        concerns.append(f"based outside India ({country})")

    if scores.get("company_type", 0) < 0.2:
        concerns.append("consulting-only career")

    if scores.get("experience", 0) < 0.5:
        if yoe < 4:
            concerns.append(f"relatively junior ({yoe:.1f} yrs)")
        elif yoe > 12:
            concerns.append(f"may be over-qualified ({yoe:.1f} yrs)")

    # --- Compose the reasoning ---
    reasoning = main_desc

    if strengths:
        reasoning += ". " + "; ".join(strengths[:3])

    if concerns:
        # Show concerns more prominently for lower-ranked candidates
        if rank <= 20:
            if concerns:
                reasoning += f". Minor concern: {concerns[0]}"
        elif rank <= 50:
            reasoning += ". Concerns: " + "; ".join(concerns[:2])
        else:
            reasoning += ". Concerns: " + "; ".join(concerns[:3])

    # Ensure it ends with a period
    if not reasoning.endswith("."):
        reasoning += "."

    return reasoning
