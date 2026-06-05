from abc import ABC, abstractmethod

import numpy as np


class BaseStrategy(ABC):
    name: str
    description: str

    @abstractmethod
    def build_database(self, train_data: dict[str, list[np.ndarray]], output_path: str):
        """Build and persist a face database from labelled BGR face crops."""
        ...

    @abstractmethod
    def identify(self, face_crop: np.ndarray, db_path: str) -> tuple[str, float]:
        """Return (name, confidence) for a single BGR face crop."""
        ...
