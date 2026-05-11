import os
os.environ["OMP_NUM_THREADS"] = "1"

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("models/all-MiniLM-L6-v2")

def get_embedding(text: str):
    return model.encode(text).tolist()
