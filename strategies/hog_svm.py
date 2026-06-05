import cv2
import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from core.database import load_database, save_database
from strategies.base import BaseStrategy

_FACE_SIZE = (64, 64)


def _extract_hog(face_bgr: np.ndarray) -> np.ndarray:
    face = cv2.resize(face_bgr, _FACE_SIZE)
    gray = rgb2gray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True,
    )


class HogSvmStrategy(BaseStrategy):
    name = "HOG/LBP + SVM"
    description = "Traditional: HOG features extracted per face, SVM classifier trained on known identities."

    def build_database(self, train_data: dict[str, list[np.ndarray]], output_path: str):
        X, y = [], []
        for name, crops in train_data.items():
            for crop in crops:
                X.append(_extract_hog(crop))
                y.append(name)

        le = LabelEncoder()
        y_enc = le.fit_transform(y)

        clf = SVC(kernel="rbf", probability=True, C=10.0, gamma="scale")
        clf.fit(np.array(X), y_enc)

        save_database({"clf": clf, "label_encoder": le}, output_path)

    def identify(self, face_crop: np.ndarray, db_path: str) -> tuple[str, float]:
        data = load_database(db_path)
        clf = data["clf"]
        le: LabelEncoder = data["label_encoder"]

        features = _extract_hog(face_crop).reshape(1, -1)
        probs = clf.predict_proba(features)[0]
        idx = int(np.argmax(probs))
        confidence = float(probs[idx])

        if confidence < 0.5:
            return "Unknown", 0.0

        return str(le.inverse_transform([idx])[0]), confidence
