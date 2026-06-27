"""
Configuration for the Redrob Intelligent Candidate Ranking System.
Encodes all JD requirements, scoring weights, thresholds, and constants.

This is the heart of the system — every requirement from the JD is translated
into structured data that the scoring engine uses.
"""

# ============================================================================
# Job Description Text (for semantic matching via TF-IDF + BM25)
# ============================================================================
JD_TEXT = """
Senior AI Engineer Founding Team at Redrob AI Series A AI-native talent
intelligence platform.

Own the intelligence layer of Redrob product including the ranking retrieval
and matching systems that decide what recruiters see when they search for
candidates and what candidates see when they search for roles.

Ship a v2 ranking system that demonstrably improves recruiter engagement
metrics using embeddings hybrid retrieval and LLM-based re-ranking.

Set up evaluation infrastructure with offline benchmarks online A/B testing
and recruiter feedback loops so we can keep improving without flying blind.

Drive long-term architecture of candidate JD matching at scale and mentor
the next round of hires growing the team from 4 to 12 engineers.

Must have production experience with embeddings-based retrieval systems such
as sentence-transformers OpenAI embeddings BGE E5 deployed to real users.
Handled embedding drift index refresh retrieval quality regression in production.

Must have production experience with vector databases or hybrid search
infrastructure such as Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch
FAISS. The specific tech does not matter the operational experience does.

Strong Python programming skills with focus on code quality.

Hands-on experience designing evaluation frameworks for ranking systems
including NDCG MRR MAP offline-to-online correlation A/B test interpretation.

Nice to have LLM fine-tuning experience with LoRA QLoRA PEFT.
Nice to have experience with learning-to-rank models XGBoost-based or neural.
Nice to have prior exposure to HR-tech recruiting tech or marketplace products.
Nice to have background in distributed systems or large-scale inference optimization.
Nice to have open-source contributions in AI ML space.

Ideal candidate has 6 to 8 years total experience of which 4 to 5 years in
applied ML AI roles at product companies not pure services.

Has shipped at least one end-to-end ranking search or recommendation system
to real users at meaningful scale.

Strong opinions about retrieval hybrid versus dense evaluation offline versus
online and LLM integration when to fine-tune versus prompt and can defend
them with reference to systems they actually built.

Located in or willing to relocate to Noida or Pune India.
Active on Redrob platform or has clear signal of being in the job market.

Data pipelines data engineering Spark Airflow SQL warehouse Snowflake
feature engineering machine learning deep learning neural network model
training model deployment MLOps inference prediction NLP natural language
processing transformer BERT GPT LLM text classification sentiment analysis
information extraction named entity recognition semantic search dense retrieval
bi-encoder cross-encoder re-ranking recommendation system collaborative
filtering content-based filtering knowledge graph RAG retrieval augmented
generation prompt engineering vector embeddings cosine similarity approximate
nearest neighbor ANN HNSW product quantization distributed training
model serving real-time inference batch processing streaming pipeline
Kafka Kubernetes Docker microservices API design system design
"""

# ============================================================================
# Scoring Weights (must sum to 1.0)
# ============================================================================
SCORING_WEIGHTS = {
    "title_career": 0.25,
    "semantic": 0.20,
    "skill_match": 0.15,
    "behavioral": 0.15,
    "experience": 0.10,
    "company_type": 0.10,
    "location": 0.05,
}

# ============================================================================
# Title Classification — Key Phrases for Fuzzy Matching
# ============================================================================

# Tier 1: Direct AI/ML/Data Science roles → score 0.9-1.0
TIER_1_TITLE_PHRASES = [
    "ml engineer", "ai engineer", "machine learning engineer",
    "machine learning", "data scientist", "nlp engineer",
    "research engineer", "applied scientist", "deep learning",
    "search engineer", "ranking engineer", "recommendation engineer",
    "recommendation system", "recommendation",
    "ir engineer", "information retrieval", "ml researcher",
    "ai researcher", "machine learning scientist",
    "applied ml", "applied ai",
    "computer scientist", "research scientist",
]

# Tier 2: Adjacent technical roles → score 0.4-0.6
TIER_2_TITLE_PHRASES = [
    "data engineer", "backend engineer", "software engineer",
    "full stack", "platform engineer", "analytics engineer",
    "data analyst", "bi engineer", "etl developer",
    "python developer", "python engineer",
    "java developer", ".net developer", "golang developer",
    "scala developer", "c++ developer",
]

# Tier 3: DevOps/Cloud adjacent → score 0.2-0.3
TIER_3_TITLE_PHRASES = [
    "devops", "sre", "site reliability", "cloud engineer",
    "infrastructure engineer",
]

# Non-fit roles → score 0.0-0.05
NON_FIT_TITLE_PHRASES = [
    "accountant", "hr manager", "human resources",
    "marketing manager", "marketing", "sales executive", "sales manager",
    "graphic designer", "content writer", "customer support",
    "civil engineer", "mechanical engineer", "operations manager",
    "business analyst", "project manager", "product manager",
    "recruiter", "teacher", "lawyer", "nurse", "doctor",
    "financial analyst", "consultant", "quality analyst",
    "test engineer", "manual tester", "ux designer", "ui designer",
    "network engineer", "system administrator", "database administrator",
    "electrical engineer", "chemical engineer",
]

# ============================================================================
# Skill Categories
# ============================================================================

# Must-have skill groups (from JD "Things you absolutely need")
MUST_HAVE_SKILL_GROUPS = {
    "embeddings_retrieval": [
        "sentence-transformers", "sentence transformers", "embeddings",
        "text embeddings", "bge", "e5", "openai embeddings",
        "embedding", "dense retrieval", "semantic search",
        "bert", "sbert", "bi-encoder", "cross-encoder",
        "word2vec", "doc2vec", "fasttext",
    ],
    "vector_db_search": [
        "pinecone", "weaviate", "qdrant", "milvus", "faiss",
        "elasticsearch", "opensearch", "vector database",
        "vector search", "hybrid search", "annoy", "scann",
        "chroma", "chromadb", "pgvector", "redis vector",
    ],
    "python": [
        "python",
    ],
    "eval_frameworks": [
        "ndcg", "mrr", "mean average precision", "a/b testing",
        "ab testing", "ranking evaluation", "information retrieval",
        "ir evaluation", "offline evaluation", "online evaluation",
        "precision", "recall", "f1 score",
    ],
}

# Nice-to-have skills (from JD "Things we'd like you to have")
NICE_TO_HAVE_SKILLS = [
    "lora", "qlora", "peft", "fine-tuning", "fine tuning",
    "finetuning", "xgboost", "lightgbm", "learning to rank",
    "learning-to-rank", "ltr", "catboost", "gradient boosting",
    "pytorch", "tensorflow", "keras", "jax", "transformers",
    "hugging face", "huggingface", "nlp", "natural language processing",
    "rag", "retrieval augmented generation", "langchain",
    "llm", "large language model", "gpt", "llama",
    "mlops", "ml ops", "kubeflow", "mlflow", "wandb",
    "weights & biases", "weights and biases",
    "distributed systems", "distributed training",
    "model serving", "triton", "tensorrt", "onnx",
    "docker", "kubernetes", "k8s",
    "spark", "pyspark", "apache spark",
    "recommendation system", "recommender system",
    "search ranking", "information retrieval",
    "deep learning", "neural network",
    "attention mechanism", "transformer",
    "scikit-learn", "sklearn", "pandas", "numpy",
    "airflow", "apache airflow",
    "sql", "postgresql", "mongodb",
    "aws", "gcp", "azure", "cloud",
    "data pipeline", "feature engineering",
    "statistical modeling", "bayesian",
]

# Skills that indicate CV/speech/robotics (JD says: "not a fit" if primary)
CV_SPEECH_ROBOTICS_SKILLS = [
    "computer vision", "image classification", "object detection",
    "image segmentation", "yolo", "opencv", "image processing",
    "speech recognition", "tts", "text to speech", "asr",
    "automatic speech recognition", "speech synthesis",
    "robotics", "ros", "robot operating system", "slam",
    "autonomous driving", "self-driving",
    "gans", "generative adversarial", "style transfer",
    "3d reconstruction", "point cloud",
]

# ============================================================================
# Career History Keywords for Cross-Validation
# ============================================================================
AI_ML_CAREER_KEYWORDS = [
    "machine learning", "deep learning", "neural network", "model training",
    "model deployment", "mlops", "data pipeline", "feature engineering",
    "embedding", "vector", "retrieval", "ranking", "recommendation",
    "search", "nlp", "natural language", "transformer", "bert", "gpt",
    "llm", "fine-tuning", "fine tuning", "inference", "prediction",
    "classification", "regression", "clustering", "anomaly detection",
    "sentiment", "text mining", "information extraction", "named entity",
    "a/b test", "evaluation", "precision", "recall", "accuracy",
    "pytorch", "tensorflow", "scikit-learn", "sklearn",
    "production ml", "real-time", "batch processing",
    "data science", "statistical model", "bayesian",
    "reinforcement learning", "reward model",
    "recommendation engine", "collaborative filtering",
    "content-based", "hybrid search", "semantic search",
    "dense retrieval", "sparse retrieval", "bm25",
    "re-ranking", "reranking", "learning to rank",
    "knowledge graph", "graph neural", "attention",
    "encoder", "decoder", "seq2seq",
]

# ============================================================================
# Company Classification
# ============================================================================

# Consulting/IT services firms (JD disqualifier if ENTIRE career)
CONSULTING_FIRMS = [
    "tcs", "tata consultancy", "infosys", "wipro",
    "accenture", "cognizant", "capgemini", "hcl",
    "tech mahindra", "l&t infotech", "lti", "ltimindtree",
    "mphasis", "mindtree", "hexaware", "cyient", "zensar",
    "persistent systems", "niit", "birlasoft",
    "mastech", "igate", "syntel", "virtusa",
    "ust global", "ust", "larsen & toubro",
    "dxc technology", "ntt data", "atos", "cgi",
    "deloitte", "pwc", "ey", "ernst & young", "kpmg",
    "mckinsey", "bain", "bcg", "boston consulting",
]

# Fictional/generic companies in the dataset (treat as neutral)
GENERIC_COMPANIES = [
    "dunder mifflin", "acme corp", "globex inc", "initech",
    "stark industries", "wayne enterprises", "umbrella corp",
    "cyberdyne systems", "soylent corp", "weyland-yutani",
    "oscorp", "lexcorp", "massive dynamic",
]

# ============================================================================
# Location Classification
# ============================================================================

# Preferred Indian cities (JD says Pune/Noida, Delhi NCR)
INDIA_PREFERRED_CITIES = [
    "pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram",
    "delhi ncr", "greater noida", "faridabad", "ghaziabad",
]

# Acceptable Indian cities
INDIA_ACCEPTABLE_CITIES = [
    "hyderabad", "mumbai", "bangalore", "bengaluru",
    "chennai", "kolkata", "ahmedabad", "jaipur",
    "chandigarh", "lucknow", "indore", "kochi",
    "trivandrum", "thiruvananthapuram", "coimbatore",
    "nagpur", "visakhapatnam", "bhubaneswar",
]

# ============================================================================
# Behavioral Signal Weights
# ============================================================================
BEHAVIORAL_WEIGHTS = {
    "recruiter_response_rate": 0.20,
    "open_to_work": 0.15,
    "recency": 0.15,
    "profile_completeness": 0.10,
    "notice_period": 0.10,
    "github_activity": 0.10,
    "interview_completion": 0.05,
    "saved_by_recruiters": 0.05,
    "verified_email": 0.03,
    "verified_phone": 0.03,
    "linkedin_connected": 0.02,
    "offer_acceptance": 0.02,
}

# ============================================================================
# Experience Band Parameters
# ============================================================================
IDEAL_EXPERIENCE_CENTER = 7.0   # years (JD sweet spot: 6-8)
IDEAL_EXPERIENCE_SIGMA = 3.0   # standard deviation for Gaussian
MIN_EXPERIENCE = 2.0           # hard filter minimum
MAX_EXPERIENCE = 25.0          # hard filter maximum

# ============================================================================
# Hard Filter Thresholds
# ============================================================================
MAX_INACTIVE_DAYS = 365        # Filter if inactive > 1 year AND low response
MIN_RESPONSE_RATE = 0.05       # Very low response rate threshold

# ============================================================================
# Reference Date (for computing recency)
# ============================================================================
REFERENCE_DATE = "2026-06-01"  # Approximate current date for calculations
