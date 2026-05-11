from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class Job(BaseModel):
    job_id: str
    title: str
    description: str
    requirements: str


class EvaluationResult(BaseModel):
    """
    The result of a single CV evaluation.
    """
    job_id: str
    cv_file_name: str
    score: float = Field(..., ge=0.0, le=1.0, description="Matching score between 0 and 1")
    summary: str = Field(..., description="AI-generated justification for the score")
    processed_at: datetime = Field(default_factory=datetime.utcnow)
    
    # You can add specific feature breakdowns here
    skills_match: List[str] = []
    experience_years: Optional[float] = None

class BatchEvaluationResult(BaseModel):
    """
    The aggregated results for a full directory of CVs.
    """
    job_id: str
    total_evaluated: int
    candidates: List[EvaluationResult]
    failed_files: List[str] = []
    status: str = "completed"