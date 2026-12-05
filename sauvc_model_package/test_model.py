"""
Quick test script for SAUVC 2027 YOLOv8 model.
Runs on sample images, custom images/videos, or a live camera.

Usage:
    python3 test_model.py                     # Runs on included sample underwater images
    python3 test_model.py path/to/image.jpg   # Runs on a specific image or video
    python3 test_model.py 0                   # Runs live on webcam / camera
"""

import sys
import os
from ultralytics import YOLO

script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "best.pt")

if not os.path.exists(model_path):
    print(f"[!] Error: Could not find {model_path}")
    sys.exit(1)

model = YOLO(model_path)
print("[+] Model loaded successfully!")
print(f"[+] Classes: {model.names}")

# If argument provided, use it; otherwise test on bundled samples folder
if len(sys.argv) > 1:
    source = sys.argv[1]
    # Handle webcam integer index
    if source.isdigit():
        source = int(source)
else:
    sample_dir = os.path.join(script_dir, "samples")
    source = sample_dir if os.path.exists(sample_dir) else 0

print(f"[+] Running inference on source: {source}")
is_live = isinstance(source, int)
results = model.predict(source=source, conf=0.30, save=True, show=is_live, stream=True)

total_frames = 0
detected_frames = 0
for r in results:
    total_frames += 1
    dets = [f"{model.names[int(b.cls[0])]} ({float(b.conf[0]):.2f})" for b in r.boxes]
    if dets:
        detected_frames += 1
    if not is_live:
        print(f"  - {os.path.basename(r.path)}: {dets if dets else 'No objects detected'}")

print(f"\n[✓] Inference complete! Objects detected in {detected_frames}/{total_frames} frame(s).")
print("[+] Annotated images saved inside: runs/detect/predict/")
