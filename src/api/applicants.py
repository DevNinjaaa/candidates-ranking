import os
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.core.groq_manager import groq_api
from src.embaddings.embeddings import get_embedding
from src.pdf_parser.pdf_parser import OfflinePDFProcessor
from src.vector_database.talent_collection import Talent_Collection


router = APIRouter(prefix="/jobs", tags=["jobs"])
logger = logging.getLogger(__name__)

chroma = Talent_Collection(r"data\chroma_db")

class ApplicantInput(BaseModel):
    applicant_id: str
    job_id: str
    cv_path: str


@router.post("/add-applicant")
async def add_applicant(payload: ApplicantInput):

    # 1. Validate CV file exists on disk
    if not os.path.exists(payload.cv_path):
        raise HTTPException(status_code=400, detail=f"CV file not found: {payload.cv_path}")

    # 2. Process PDF → structured Markdown profile
    try:
        processor = OfflinePDFProcessor(job_uuid=payload.job_id)
        result = processor.process_file(payload.cv_path)
        merged_profile = result["merged_profile"]
    except ValueError as ve:
        # process_file raises ValueError for > 9 page PDFs
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        logger.error(f"[add_applicant] PDF processing failed: {e}")
        raise HTTPException(status_code=500, detail="CV processing failed.")

    if not merged_profile:
        raise HTTPException(status_code=500, detail="PDF processor returned empty profile.")

    # 3. Embed the profile
    try:
        embedding = get_embedding(merged_profile)
    except Exception as e:
        logger.error(f"[add_applicant] Embedding failed: {e}")
        raise HTTPException(status_code=500, detail="Embedding generation failed.")

    # 4. Add to the job's ChromaDB collection using applicant_id (not cv_id)
    #    so lookups stay consistent with your applicant_id across the system
    try:
        chroma.add_data_chroma(
            id=payload.applicant_id,
            embeddings=embedding,
            collection_name=payload.job_id
        )
    except Exception as e:
        logger.error(f"[add_applicant] ChromaDB insert failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to store applicant in vector database.")

    return {
        "status": "success",
        "applicant_id": payload.applicant_id,
        "job_id": payload.job_id,
        "cv_id": result["cv_id"],      
        "num_pages": result["num_pages"],
        "num_chunks": result["num_chunks"],
    }