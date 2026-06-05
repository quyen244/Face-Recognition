import pickle
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from core.database import load_database
from core.detector import FaceDetector
from core.evaluator import evaluate_strategy
from strategies.deepface_arc import DeepFaceArcStrategy
from strategies.facenet import FacenetStrategy
from strategies.hog_svm import HogSvmStrategy

EMB_DIR = Path("embeddings")

STRATEGIES = {
    "HOG/LBP + SVM": (HogSvmStrategy(), "hog_svm.pkl"),
    "FaceNet + Cosine": (FacenetStrategy(), "facenet.pkl"),
    "ArcFace (DeepFace)": (DeepFaceArcStrategy(), "deepface_arc.pkl"),
}

detector = FaceDetector()


def _db_ready(pkl_name: str) -> bool:
    return (EMB_DIR / pkl_name).exists()


def _annotate(image_bgr: np.ndarray, strategy_name: str) -> tuple[np.ndarray, list[list]]:
    strategy, pkl = STRATEGIES[strategy_name]
    db_path = str(EMB_DIR / pkl)

    if not _db_ready(pkl):
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), [["Run build_database.py first", ""]]

    faces = detector.detect(image_bgr)
    rows = []

    for face in faces:
        x, y, w, h = face["bbox"]
        crop = face["crop"]
        name, conf = strategy.identify(crop, db_path)

        color = (0, 200, 0) if name != "Unknown" else (0, 0, 220)
        cv2.rectangle(image_bgr, (x, y), (x + w, y + h), color, 2)
        label = f"{name} {conf:.0%}" if name != "Unknown" else "Unknown"
        cv2.putText(image_bgr, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        rows.append([name, f"{conf:.1%}"])

    if not rows:
        rows = [["No faces detected", ""]]

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), rows


def process_upload(image, strategy_name: str):
    if image is None:
        return None, []
    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    annotated, rows = _annotate(bgr, strategy_name)
    return annotated, rows


def process_webcam(frame, strategy_name: str):
    if frame is None:
        return None
    bgr = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
    annotated, _ = _annotate(bgr, strategy_name)
    return annotated


def run_evaluation():
    test_pkl = EMB_DIR / "test_data.pkl"
    if not test_pkl.exists():
        return [["Error", "Run scripts/build_database.py first", "", "", ""]]

    with open(test_pkl, "rb") as f:
        test_data = pickle.load(f)

    rows = []
    for strategy_name, (strategy, pkl) in STRATEGIES.items():
        db_path = str(EMB_DIR / pkl)
        if not _db_ready(pkl):
            rows.append([strategy_name, "N/A", "N/A", "N/A", "N/A"])
            continue
        m = evaluate_strategy(strategy, test_data, db_path)
        rows.append([
            strategy_name,
            f"{m['accuracy']}%",
            f"{m['precision']}%",
            f"{m['recall']}%",
            f"{m['f1']}%",
        ])
    return rows


# ── UI ────────────────────────────────────────────────────────────────────────

strategy_names = list(STRATEGIES.keys())

missing = [name for name, (_, pkl) in STRATEGIES.items() if not _db_ready(pkl)]
if missing:
    print(f"[WARNING] No databases found for: {missing}")
    print("  → Run:  python scripts/build_database.py")

with gr.Blocks(title="Face Recognition Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Face Recognition — Strategy Comparison")
    gr.Markdown(
        "Compare **HOG+SVM**, **FaceNet**, and **ArcFace** recognition strategies "
        "on the LFW public dataset. Select a strategy from the dropdown, then upload "
        "an image or use your webcam."
    )

    with gr.Tab("Image Upload"):
        strategy_upload = gr.Dropdown(
            strategy_names, value=strategy_names[0], label="Strategy"
        )
        with gr.Row():
            img_input = gr.Image(type="pil", label="Upload Image")
            img_output = gr.Image(label="Result")
        detections_table = gr.Dataframe(
            headers=["Name", "Confidence"], label="Detections"
        )
        gr.Button("Identify Faces").click(
            process_upload,
            inputs=[img_input, strategy_upload],
            outputs=[img_output, detections_table],
        )

    with gr.Tab("Webcam"):
        strategy_webcam = gr.Dropdown(
            strategy_names, value=strategy_names[0], label="Strategy"
        )
        with gr.Row():
            webcam_in = gr.Image(sources=["webcam"], streaming=True, label="Webcam Feed")
            webcam_out = gr.Image(label="Result")
        webcam_in.stream(
            fn=process_webcam,
            inputs=[webcam_in, strategy_webcam],
            outputs=webcam_out,
        )

    with gr.Tab("Metrics Comparison"):
        gr.Markdown(
            "Runs all 3 strategies against the held-out LFW test split and reports "
            "weighted accuracy, precision, recall, and F1."
        )
        eval_btn = gr.Button("Run Evaluation (takes several minutes)")
        metrics_table = gr.Dataframe(
            headers=["Strategy", "Accuracy", "Precision", "Recall", "F1"],
            label="Results",
        )
        eval_btn.click(run_evaluation, outputs=metrics_table)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
