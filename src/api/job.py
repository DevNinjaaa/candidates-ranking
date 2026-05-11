import os
from fastapi import APIRouter, HTTPException
from src.core.groq_manager import groq_api

router = APIRouter(prefix="/jobs", tags=["jobs"])

# Use the absolute path to ensure files land in your project data folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS_DIR = os.path.join(BASE_DIR,"data", "temp_data")
os.makedirs(JOBS_DIR, exist_ok=True)

# URL for your other internal service/endpoint
OTHER_API_URL = "http://localhost:8800/job_creation" 



from pydantic import BaseModel

class JobTestInput(BaseModel):
    job_id: str
    title: str = "Unknown Role"
    description: str = ""
    requirements: str = ""

@router.post("/test-job")
async def test_structure_job(payload: JobTestInput):
    if not payload.job_id or not payload.title or not payload.description or not payload.requirements:
        raise HTTPException(status_code=400, detail="insufficient data.")

    prompt = f"""You are an AI Recruitment specialist preparing a job for semantic CV matching.

Convert the job below into 3-4 dense, natural language paragraphs (NO markdown headers, NO bullet points).

Paragraph 1: Role summary and level.
Paragraph 2: Required technical skills, tools, and technologies — written as sentences.
Paragraph 3: Years of experience and educational background.
Paragraph 4: Core responsibilities and day-to-day work.

Title: {payload.title}
Description: {payload.description}
Requirements: {payload.requirements}

Return ONLY the paragraphs, no headings, no bullets, no preamble.
"""
    try:
        md_content = groq_api(prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail="Groq processing failed.")

    file_path = os.path.join(JOBS_DIR, f"{payload.job_id}.md")
    try:
        if md_content:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(md_content)
    except IOError:
        raise HTTPException(status_code=500, detail="Could not write to local storage.")

    return {
        "status": "success",
        "processed_job": payload.job_id,
        "saved_at": file_path
    }