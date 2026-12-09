import logging
import os
from functools import lru_cache

from .mock_mongodb import MockMongoDBService
from .mongodb import MongoDBService

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_storage() -> MongoDBService | MockMongoDBService:
    """Share one storage instance between the API and research workflow."""
    uri = os.getenv("MONGODB_URI", "").strip()
    if uri:
        try:
            return MongoDBService(uri)
        except Exception:
            logger.warning("Failed to initialize MongoDB. Using in-memory storage.")
    return MockMongoDBService()


def get_persistent_storage() -> MongoDBService | None:
    storage = get_storage()
    return storage if isinstance(storage, MongoDBService) else None
