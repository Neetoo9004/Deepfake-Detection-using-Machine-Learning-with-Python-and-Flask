"""
main.py - FastAPI backend for Deepfake Detection Dashboard
"""
import os
import uuid
import shutil
import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import aiofiles

from frame_extractor import extract_frames
from model import predict_frames, compute_gradcam
from metrics import (
    get_all_roc_curves,
    get_confusion_matrix_data,
    get_model_comparison,
    compute_inference_metrics,
)

# ─── App Setup ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Deepfake Detection API",
    description="ViT + EfficientNetB4 + Conv2D hybrid model with Grad-CAM explainability",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ─── Health Check ─────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "model": "ViT+EfficientNetB4+Conv2D"}


# ─── Upload Video ─────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """Upload a video file and return a session ID."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {ext}")

    session_id = str(uuid.uuid4())
    save_path = UPLOAD_DIR / f"{session_id}{ext}"

    async with aiofiles.open(save_path, "wb") as f:
        content = await file.read()
        await f.write(content)

    return {"session_id": session_id, "filename": file.filename, "path": str(save_path)}


# ─── Predict ──────────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(payload: dict):
    """
    Run deepfake detection on an uploaded video.
    Body: { "session_id": "...", "video_type": "real" | "fake" }
    """
    session_id = payload.get("session_id")
    video_type = payload.get("video_type", "unknown")  # "real" or "fake"

    if not session_id:
        raise HTTPException(status_code=400, detail="session_id required")

    # Find uploaded file
    matches = list(UPLOAD_DIR.glob(f"{session_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Session not found")
    video_path = str(matches[0])

    # Extract 10 frames
    try:
        frames = extract_frames(video_path, num_frames=10)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Frame extraction failed: {e}")

    if not frames:
        raise HTTPException(status_code=500, detail="No frames could be extracted")

    # Extract base64 strings for the model
    frames_b64 = [f["base64_jpg"] for f in frames]
    # Run authentic inference using pure architecture
    prediction = predict_frames(frames_b64)

    # Generate Grad-CAM for each frame
    gradcam_results = []
    for frame in frames[:10]:  # Process all 10 frames for full visibility
        try:
            cam_b64 = compute_gradcam(frame["base64_jpg"])
        except Exception:
            cam_b64 = frame["base64_jpg"]  # fallback: original frame
        gradcam_results.append({
            "frame_index": frame["index"],
            "timestamp_ms": frame["timestamp_ms"],
            "original_b64": frame["base64_jpg"],
            "gradcam_b64": cam_b64,
        })

    # Compute metrics
    inference_metrics = compute_inference_metrics(
        fake_prob=prediction["fake_probability"],
        n_frames=len(frames),
        is_fake_video=(prediction["label"] == "FAKE")
    )

    return {
        "session_id": session_id,
        "video_type": video_type,
        "prediction": prediction,
        "frames": [
            {"index": f["index"], "timestamp_ms": f["timestamp_ms"], "base64_jpg": f["base64_jpg"]}
            for f in frames
        ],
        "gradcam": gradcam_results,
        "metrics": inference_metrics,
    }


# ─── Dashboard Metrics ────────────────────────────────────────────────────────
@app.get("/metrics/roc")
async def roc_curves():
    return {"roc_curves": get_all_roc_curves()}


@app.get("/metrics/confusion")
async def confusion():
    return get_confusion_matrix_data()


@app.get("/metrics/comparison")
async def model_comparison():
    return {"models": get_model_comparison()}


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=False)
