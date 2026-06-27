"""
Script to pre-download the Sentence-Transformers model weights.
This ensures the model can be loaded offline during Stage 3 sandbox reproduction
without requiring any network connection.
"""

import os
from pathlib import Path

# Set HF home directory to local workspace to keep it self-contained
os.environ["HF_HOME"] = str(Path(__file__).parent / "model" / "hf_cache")

try:
    from sentence_transformers import SentenceTransformer
    print("Downloading all-MiniLM-L6-v2...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Save the model to a local folder in the workspace
    model_path = Path(__file__).parent / "model" / "all-MiniLM-L6-v2"
    model.save(str(model_path))
    print(f"Model successfully saved offline to: {model_path}")
except ImportError:
    print("Error: sentence-transformers is not installed. Run 'pip install sentence-transformers' first.")
