import os
from fastapi import APIRouter, HTTPException
from src.embaddings.embeddings import get_embedding
from src.vector_database.talent_collection import Talent_Collection

router = APIRouter(prefix="/jobs", tags=["jobs"])
chroma = Talent_Collection(r"data\chroma_db")

JOBS_DIR = os.path.join("src","data", "temp_data")
os.makedirs(JOBS_DIR, exist_ok=True)

@router.get("/rank/{job_id}")
async def rank_candidates(job_id: str, top_n: int = 10, threshold: float = 0.75):

    job_path = os.path.join(JOBS_DIR, f"{job_id}.md")
    print(job_path)
    if not os.path.exists(job_path):
        raise HTTPException(status_code=404, detail=f"Job profile not found: {job_path}")

    with open(job_path, "r", encoding="utf-8") as f:
        job_profile = f.read()

    if not job_profile.strip():
        raise HTTPException(status_code=400, detail="Job profile file is empty.")

    try:
        job_embedding = get_embedding(job_profile)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")

    ranked = chroma.rank_candidates(
        query_embedding=job_embedding,
        collection_name=job_id,
        n_results=top_n,
        threshold=threshold
    )

    if not ranked:
        return {"job_id": job_id, "total": 0, "candidates": []}

    return {"job_id": job_id, "total": len(ranked), "candidates": ranked}




collection = chroma._get_or_create_collection("job_001")
count = collection.count()
all_data = collection.get()
print(f"""
    "collection_name": job_001,
    "count": {count},
    "ids": {all_data["ids"]}
      """
)