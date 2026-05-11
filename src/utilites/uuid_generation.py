from ulid import ULID

def generate_job_id():
    return str(ULID())