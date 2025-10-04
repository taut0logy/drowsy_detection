#!/usr/bin/env python3
"""
realtime_infer.py

Realtime inference script:
 - uses OpenCV to capture webcam frames
 - detects face and eyes using Haar cascades
 - crops eye patches, preprocesses them to 224x224, normalizes
 - runs a pretrained ViT model (saved by train_vit.py or TorchScript)
 - maintains a drowsiness score, triggers an alarm when threshold is reached

Usage:
python realtime_infer.py --model_path ./outputs/vit/best_model.pt --cascade_dir ./haarcascades --device cpu

Notes:
 - place haarcascade xml files (haarcascade_frontalface_default.xml and haarcascade_eye.xml)
   in the `cascade_dir` (or system default OpenCV dir).
 - model_path can be a checkpoint saved by our training script (it loads the state_dict),
   or a TorchScript model (then code will try to torch.jit.load it).
"""

import os
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image

import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import ViTForImageClassification

# ---------------------------
# Preprocessing util
# ---------------------------
def make_preprocessor(img_size=224):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
        ToTensorV2()
    ])

def preprocess_image(img_bgr, preprocessor, device):
    # input BGR numpy array from OpenCV
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    augmented = preprocessor(image=img_rgb)
    tensor = augmented["image"].unsqueeze(0).to(device)  # shape (1,3,H,W)
    return tensor

# ---------------------------
# Model loading
# ---------------------------
def load_model(model_path, device):
    """
    Load either:
     - checkpoint dict saved by train_vit.py (contains model_state_dict)
     - or TorchScript model saved by torch.jit.save
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    # Try loading as TorchScript first
    try:
        print("Trying torch.jit.load ...")
        jt = torch.jit.load(str(model_path), map_location=device)
        jt.eval()
        print("TorchScript model loaded.")
        return jt, "traced"
    except Exception:
        print("Not a TorchScript model. Trying state_dict checkpoint...")

    # Otherwise build ViT and load state dict
    print("Loading ViTForImageClassification and applying state_dict...")
    # Use same model id used in training
    model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224", num_labels=2)
    ckpt = torch.load(str(model_path), map_location=device)
    # ckpt may be a dict with model_state_dict or raw state_dict
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    print("Model loaded from checkpoint.")
    return model, "pt"

# ---------------------------
# Drowsiness scoring & main loop
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="path to model checkpoint or torchscript")
    parser.add_argument("--cascade_dir", type=str, default="./haarcascades", help="directory with Haar cascade xmls")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--alarm_sound", type=str, default=None, help="path to alarm wav (optional)")
    parser.add_argument("--threshold", type=int, default=15, help="drowsiness frames threshold")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Haar cascades
    face_xml = Path(args.cascade_dir) / "haarcascade_frontalface_default.xml"
    eye_xml = Path(args.cascade_dir) / "haarcascade_eye.xml"
    if not face_xml.exists() or not eye_xml.exists():
        # try OpenCV default path
        print("Haarcascade xml files not found in provided cascade_dir.")
        # try typical opencv data location
        opencv_dir = Path(cv2.__file__).parent / "data"
        face_xml = opencv_dir / "haarcascade_frontalface_default.xml"
        eye_xml = opencv_dir / "haarcascade_eye.xml"
    if not face_xml.exists() or not eye_xml.exists():
        raise FileNotFoundError("Could not find haarcascade xml files. Place them in --cascade_dir or ensure OpenCV data available.")
    face_cascade = cv2.CascadeClassifier(str(face_xml))
    eye_cascade = cv2.CascadeClassifier(str(eye_xml))

    # Preprocessor
    preproc = make_preprocessor(args.img_size)

    # Load model
    model, model_type = load_model(args.model_path, device)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    score = 0
    alarm_triggered = False
    last_alarm_time = 0
    ALARM_COOLDOWN = 5.0  # seconds between alarms (so it does not spam)

    print("Starting webcam. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame capture failed, exiting.")
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))

            pred_labels_for_frame = []  # collect predictions of eyes in this frame
            for (x, y, w, h) in faces:
                # draw face rect
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 1)
                face_roi_color = frame[y:y+h, x:x+w]
                face_roi_gray = gray[y:y+h, x:x+w]
                eyes = eye_cascade.detectMultiScale(face_roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 10))
                # If no eyes detected, you may skip or fallback to face crop center
                if len(eyes) == 0:
                    # optional fallback: crop top region as rough eye area
                    ey = int(h * 0.2)
                    eh = int(h * 0.25)
                    ex = int(w * 0.15)
                    ew = int(w * 0.7)
                    patch = face_roi_color[ey:ey+eh, ex:ex+ew]
                    if patch.shape[0] > 0 and patch.shape[1] > 0:
                        tensor = preprocess_image(patch, preproc, device)
                        with torch.no_grad():
                            if model_type == "traced":
                                logits = model(tensor)
                            else:
                                outputs = model(pixel_values=tensor)
                                logits = outputs.logits
                            pred = int(torch.argmax(logits, dim=1).item())  # 0=open,1=closed
                        pred_labels_for_frame.append(pred)
                        # display patch
                        cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0,255,0), 1)
                else:
                    # iterate eyes
                    for (ex, ey, ew, eh) in eyes:
                        eye_patch = face_roi_color[ey:ey+eh, ex:ex+ew]
                        if eye_patch.size == 0:
                            continue
                        tensor = preprocess_image(eye_patch, preproc, device)
                        with torch.no_grad():
                            if model_type == "traced":
                                logits = model(tensor)
                            else:
                                outputs = model(pixel_values=tensor)
                                logits = outputs.logits
                            pred = int(torch.argmax(logits, dim=1).item())  # 0=open,1=closed
                        pred_labels_for_frame.append(pred)
                        # draw eye rect (in original coords)
                        cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0,255,0) if pred==0 else (0,0,255), 1)

            # decide frame-level closed/open
            if len(pred_labels_for_frame) == 0:
                # if nothing detected, slightly decrease score (assume open)
                score = max(score - 1, 0)
            else:
                # majority vote: if majority closed -> closed
                closed_votes = sum(1 for p in pred_labels_for_frame if p == 1)
                open_votes = len(pred_labels_for_frame) - closed_votes
                if closed_votes > open_votes:
                    score += 1
                else:
                    score = max(score - 1, 0)

            # display score
            cv2.putText(frame, f"Score: {score}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

            # alarm trigger when threshold reached
            if score >= args.threshold:
                now = time.time()
                if not alarm_triggered or (now - last_alarm_time) > ALARM_COOLDOWN:
                    alarm_triggered = True
                    last_alarm_time = now
                    print("ALARM: Drowsiness detected!")
                    # Try to beep or play sound if provided
                    if args.alarm_sound and os.path.exists(args.alarm_sound):
                        # use OpenCV to play sound is not straightforward; use platform beep fallback
                        try:
                            import simpleaudio as sa
                            wave_obj = sa.WaveObject.from_wave_file(args.alarm_sound)
                            play_obj = wave_obj.play()
                        except Exception:
                            print("Couldn't play sound using simpleaudio.")
                    else:
                        # beep fallback
                        try:
                            if os.name == 'nt':
                                import winsound
                                winsound.Beep(2000, 700)
                            else:
                                print("\a")  # terminal bell
                        except Exception:
                            pass
                # keep showing red overlay
                cv2.rectangle(frame, (0,0), (frame.shape[1], frame.shape[0]), (0,0,255), 2)
            else:
                alarm_triggered = False

            cv2.imshow("Drowsiness Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
