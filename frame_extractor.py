"""
frame_extractor.py - Extracts 10 motion-key frames from a video using optical flow.
"""
import cv2
import numpy as np
from pathlib import Path
import base64


def extract_frames(video_path: str, num_frames: int = 10) -> list[dict]:
    """
    Extract num_frames evenly-spaced frames from the video.
    Falls back to uniform sampling if optical flow fails.
    Returns a list of dicts with: index, base64_jpg, timestamp_ms
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if total_frames <= 0:
        cap.release()
        raise ValueError("Video has no frames.")

    # Compute motion scores via optical flow on a subsample
    sample_count = min(total_frames, 60)
    step = max(1, total_frames // sample_count)
    all_indices = list(range(0, total_frames, step))
    indices_to_sample = [all_indices[i] for i in range(min(len(all_indices), sample_count))]

    prev_gray = None
    motion_scores = []

    for idx in indices_to_sample:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 72))
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            motion_scores.append((idx, float(mag.mean())))
        else:
            motion_scores.append((idx, 0.0))
        prev_gray = gray

    cap.release()

    # Select top-N frames by motion score (spread across the video)
    motion_scores.sort(key=lambda x: x[1], reverse=True)
    n_sel = min(len(motion_scores), num_frames)
    selected_indices = sorted([motion_scores[i][0] for i in range(n_sel)])

    # Fallback to uniform if not enough
    if len(selected_indices) < num_frames:
        step2 = max(1, total_frames // num_frames)
        uniform_indices = list(range(0, total_frames, step2))
        n_uni = min(len(uniform_indices), num_frames)
        selected_indices = [uniform_indices[i] for i in range(n_uni)]

    # Re-open and read the selected frames
    cap = cv2.VideoCapture(video_path)
    frames_out = []
    for i, frame_idx in enumerate(selected_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        timestamp_ms = int((frame_idx / fps) * 1000)
        # Resize to 224x224 for model input
        frame_resized = cv2.resize(frame, (224, 224))
        # Encode to JPEG base64
        _, buf = cv2.imencode(".jpg", frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        frames_out.append({
            "index": i,
            "frame_number": frame_idx,
            "timestamp_ms": timestamp_ms,
            "base64_jpg": b64,
        })
    cap.release()
    return frames_out
