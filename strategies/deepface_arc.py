import cv2
import numpy as np

from core.database import load_database, query_database, save_database
from strategies.base import BaseStrategy

_THRESHOLD = 0.4
_INPUT_SIZE = (112, 112)


def _get_embedding(face_bgr: np.ndarray) -> np.ndarray | None:
    from deepface import DeepFace

    face_rgb = cv2.cvtColor(cv2.resize(face_bgr, _INPUT_SIZE), cv2.COLOR_BGR2RGB)
    try:
        result = DeepFace.represent(
            face_rgb,
            model_name="ArcFace",
            enforce_detection=False,
            detector_backend="skip",
        )
        return np.array(result[0]["embedding"])
    except Exception:
        return None


class DeepFaceArcStrategy(BaseStrategy):
    name = "ArcFace (DeepFace)"
    description = "Deep: ArcFace embeddings via the DeepFace library, cosine similarity matching."

    def build_database(self, train_data: dict[str, list[np.ndarray]], output_path: str):
        database: dict[str, list] = {}
        for name, crops in train_data.items():
            embeddings = [
                emb.tolist()
                for crop in crops
                if (emb := _get_embedding(crop)) is not None
            ]
            if embeddings:
                database[name] = embeddings
        save_database(database, output_path)

    def identify(self, face_crop: np.ndarray, db_path: str) -> tuple[str, float]:
        emb = _get_embedding(face_crop)
        if emb is None:
            return "Unknown", 0.0
        return query_database(emb, load_database(db_path), threshold=_THRESHOLD)
