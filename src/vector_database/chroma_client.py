from chromadb import PersistentClient

def create_client(path):
    return PersistentClient(path=path)