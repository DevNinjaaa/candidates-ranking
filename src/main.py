from fastapi import FastAPI
import uvicorn


from src.api.job import router as jobs_router
from src.api.applicants import router as applicant_router
from src.api.rank import router as rank_router

app = FastAPI(
    title="Recruitment AI API",
    description="API for syncing jobs, structuring data with Groq, and RAG processing.",
    version="1.0.0"
)

app.include_router(jobs_router)
app.include_router(applicant_router)
app.include_router(rank_router)

@app.get("/")
async def health_check():
    return {
        "status": "online",
        "service": "Recruitment AI Orchestrator"
    }

if __name__ == "__main__":

    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)