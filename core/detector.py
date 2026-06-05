import cv2
import mediapipe as mp
import numpy as np


class FaceDetector:
    def __init__(self, min_confidence: float = 0.7):
        self._mp_face = mp.solutions.face_detection
        self._detector = self._mp_face.FaceDetection(
            model_selection=1,
            min_detection_confidence=min_confidence,
        )

    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        """
        Returns list of {'bbox': (x, y, w, h), 'crop': np.ndarray (BGR)}.
        """
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)

        faces = []
        if not results.detections:
            return faces

        for det in results.detections:
            bb = det.location_data.relative_bounding_box
            x = max(0, int(bb.xmin * w))
            y = max(0, int(bb.ymin * h))
            fw = min(int(bb.width * w), w - x)
            fh = min(int(bb.height * h), h - y)
            crop = image_bgr[y : y + fh, x : x + fw]
            if crop.size > 0:
                faces.append({"bbox": (x, y, fw, fh), "crop": crop})

        return faces

    def close(self):
        self._detector.close()
