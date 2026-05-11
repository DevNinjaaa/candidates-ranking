import logging
from src.vector_database.chroma_client import create_client

logger = logging.getLogger(__name__)

class Talent_Collection:
    def __init__(self, path: str):
        self.path = path
        self.client = create_client(path)

    def _get_or_create_collection(self, collection_name: str):
        return self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_data_chroma(self, id: str, embeddings, collection_name: str):
        collection = self._get_or_create_collection(collection_name)
        collection.add(
            ids=id,
            embeddings=embeddings
        )
        logger.info(f"[add_data_chroma] Added {id} to collection '{collection_name}'")

    def get_candidates(self, query_embedding, collection_name: str, n_results: int, threshold: float = 0.75):
        collection = self._get_or_create_collection(collection_name)
        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["distances"]
            )

            if not results['distances'] or not results['ids'][0]:
                logger.warning(f"[get_candidates] No data returned from collection '{collection_name}'")
                return [], []

            ids = []
            distances_list = []

            for id_, dist in zip(results['ids'][0], results['distances'][0]):
                similarity = 1 - dist
                if similarity >= threshold:
                    ids.append(id_)
                    distances_list.append(dist)

            return ids, distances_list

        except Exception as e:
            logger.error(f"[get_candidates] Query failed: {e}")
            return [], []

    def rank_candidates(self, query_embedding, collection_name: str, n_results: int = 10, threshold: float = 0.75):
        collection = self._get_or_create_collection(collection_name)
        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["distances"]
            )

            if not results['distances'] or not results['ids'][0]:
                logger.warning(f"[rank_candidates] No data returned from collection '{collection_name}'")
                return []

            ranked = []
            for id_, dist in zip(results['ids'][0], results['distances'][0]):
                similarity = round(1 - dist, 4)
                if similarity >= threshold:
                    ranked.append({
                        "applicant_id": id_,
                        "similarity": similarity
                    })

            ranked.sort(key=lambda x: x["similarity"], reverse=True)
            logger.info(f"[rank_candidates] {len(ranked)} candidates above threshold {threshold}")
            return ranked

        except Exception as e:
            logger.error(f"[rank_candidates] Query failed: {e}")
            return []

    def delete_collection(self, collection_name: str):
        try:
            self.client.delete_collection(name=collection_name)
            logger.info(f"[delete_collection] Deleted collection '{collection_name}'")
        except Exception as e:
            logger.error(f"[delete_collection] Failed: {e}")

    def collection_count(self, collection_name: str) -> int:
        try:
            collection = self._get_or_create_collection(collection_name)
            return collection.count()
        except Exception as e:
            logger.error(f"[collection_count] Failed: {e}")
            return 0