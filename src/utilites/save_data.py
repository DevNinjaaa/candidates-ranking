from pathlib import Path

def save_job_data(job_id: str, content: str):
    """
    Saves job metadata to the local file system.
    Ensures directories exist before writing.
    """
    # 1. Define the directory and file path
    target_dir = Path(f"data/{job_id}")
    file_path = target_dir / "job.json"

    try:
        # Create the directory if it doesn't exist (parents=True handles 'data/' too)
        target_dir.mkdir(parents=True, exist_ok=True)

        # Use a context manager to write the file
        file_path.write_text(content, encoding="utf-8")
        
        print(f"Job {job_id} saved successfully at {file_path}")
        return str(file_path)

    except Exception as e:
        print(f"Failed to save job {job_id}: {e}")
        raise