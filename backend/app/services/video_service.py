import os
import shutil

class VideoService:
    """Service handling video ingestion, storage, and validation"""
    def __init__(self, storage_dir: str = "./data/raw"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)

    def save_upload(self, filename: str, content: bytes) -> str:
        filepath = os.path.join(self.storage_dir, filename)
        with open(filepath, "wb") as f:
            f.write(content)
        return filepath
