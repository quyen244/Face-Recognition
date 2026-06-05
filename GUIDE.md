# Face Recognition Demo — Setup & Run Guide

## Prerequisites

| Tool | Version | Check |
|---|---|---|
| Python | 3.10+ | `python --version` |
| pip | latest | `pip --version` |
| Docker Desktop | any | `docker --version` |
| cloudflared | any | `cloudflared --version` |

> Docker and cloudflared are only needed for deployment. You can skip them to run locally.

---

## Step 1 — Clone / open the project

Open a terminal in the project root (the folder containing `app.py`).

```bash
cd "d:\Projects\Assignment\ComputerVision\Face Recognition"
```

---

## Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs: `mediapipe`, `deepface`, `scikit-learn`, `scikit-image`, `gradio`, and others.

> **Note:** `deepface` will also pull in TensorFlow (~500 MB). First install takes a few minutes.

---

## Step 3 — Build face databases (run once)

This script:
1. Downloads the **LFW dataset** (~200 MB) via scikit-learn on first run
2. Selects the top 50 people with the most photos
3. Splits them into train/test sets
4. Trains and saves a `.pkl` database for each of the 3 strategies

```bash
python scripts/build_database.py
```

Expected output:
```
Fetching LFW dataset via scikit-learn (first run downloads ~200 MB)...
Dataset: 50 people | 850 train | 170 test images

Building: HOG/LBP + SVM ...
  Saved → embeddings/hog_svm.pkl

Building: FaceNet + Cosine ...
  Saved → embeddings/facenet.pkl

Building: ArcFace (DeepFace) ...
  Saved → embeddings/deepface_arc.pkl

All databases ready. Run: python app.py
```

> **Time estimate:** HOG+SVM ~30 sec | FaceNet ~5–10 min | ArcFace ~5–10 min  
> Subsequent runs are instant (databases already exist). Use `--force` to rebuild.

After this step, `embeddings/` will contain:
```
embeddings/
├── hog_svm.pkl
├── facenet.pkl
├── deepface_arc.pkl
└── test_data.pkl
```

---

## Step 4 — Run the app locally

```bash
python app.py
```

Open your browser at **http://localhost:7860**

---

## How to use the app

### Tab 1 — Image Upload
1. Select a strategy from the dropdown (`HOG/LBP + SVM`, `FaceNet + Cosine`, or `ArcFace (DeepFace)`)
2. Upload any photo containing a face
3. Click **Identify Faces**
4. The result shows bounding boxes with predicted names and confidence scores

### Tab 2 — Webcam
1. Select a strategy from the dropdown
2. Allow browser camera access when prompted
3. Point the webcam at a face — results update in real time

### Tab 3 — Metrics Comparison
1. Click **Run Evaluation**
2. All 3 strategies are tested against the held-out LFW test split
3. A table shows Accuracy, Precision, Recall, and F1 for each strategy

> **Warning:** Evaluation runs all 3 strategies sequentially and takes **10–20 minutes**.

---

## Step 5 — Deploy with Docker (optional)

### 5a — Edit your tunnel name

Open `run_server.sh` and replace the placeholder:

```bash
TUNNEL_NAME="your-tunnel-name"   # <-- change this
```

### 5b — Build and start

```bash
# Make scripts executable (Git Bash / WSL on Windows)
chmod +x run_server.sh stop_server.sh

# Build image + start container + start Cloudflare Tunnel
./run_server.sh
```

To skip rebuilding the Docker image on subsequent runs:

```bash
./run_server.sh --no-build
```

### 5c — Stop everything

```bash
./stop_server.sh
```

### What Docker does

- Builds an image with all Python dependencies baked in
- Mounts `embeddings/` and `data/` as volumes (so databases persist outside the container)
- Starts Gradio on port 7860 inside the container, mapped to `localhost:7860`
- Starts a Cloudflare Tunnel for a public URL

---

## Troubleshooting

### `ModuleNotFoundError` on `mediapipe` / `deepface` / `gradio`
```bash
pip install -r requirements.txt
```

### `embeddings/hog_svm.pkl not found`
You haven't run the database builder yet:
```bash
python scripts/build_database.py
```

### DeepFace downloads models on first `identify` call
The first inference with FaceNet or ArcFace will download the model weights (~100–300 MB each) into `~/.deepface/`. This is expected — subsequent calls are fast.

### Webcam tab shows no output
- Allow camera permissions in your browser
- Some browsers block camera on `http://` — use Chrome or allow insecure camera in settings

### Docker container exits immediately
```bash
docker logs face-recognition-app
```
Most likely cause: embeddings are missing. Run `build_database.py` before `run_server.sh`.

---

## Project structure (reference)

```
face-recognition/
├── app.py                   # Gradio UI — entry point
├── requirements.txt
├── Dockerfile
├── run_server.sh            # Start Docker + Cloudflare Tunnel
├── stop_server.sh           # Stop all services
├── .gitattributes           # Git LFS tracking for .pkl files
├── core/
│   ├── detector.py          # MediaPipe face detection
│   ├── database.py          # .pkl load/save + cosine similarity
│   └── evaluator.py         # Accuracy/precision/recall/F1
├── strategies/
│   ├── base.py              # Abstract base class
│   ├── hog_svm.py           # Strategy 1: HOG features + SVM
│   ├── facenet.py           # Strategy 2: FaceNet512 embeddings
│   └── deepface_arc.py      # Strategy 3: ArcFace via DeepFace
└── scripts/
    └── build_database.py    # Download LFW + build all databases
```
