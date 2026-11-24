# SAUVC 2027 YOLOv8 Detection Model Package

This package contains everything needed to test and run our trained underwater vision model for **SAUVC 2027**.

## 📦 What's Included:
- `best.pt`: Trained YOLOv8 nano model weights (~6.2 MB)
- `test_model.py`: Automatic test script for images, videos, and live cameras
- `samples/`: Bundled underwater test images (gate, flare, tubs, golf ball)

## 🏷️ Detected Competition Classes:
| Class ID | Name | Description |
|---|---|---|
| `0` | **blue_tub** | Blue target bucket / bin |
| `1` | **flare** | Orange / red obstacle flare marker |
| `2` | **gate** | Qualification gate frame |
| `3` | **golf** | Golf ball target |
| `4` | **pole** | Underwater vertical navigation pole |
| `5` | **red_tub** | Red target bucket / bin |
| `6` | **tubs** | Tub clusters / drop zone area |

---

## 🚀 How to Test (Step-by-Step):

### 1. Install YOLO (`ultralytics`)
```bash
pip install ultralytics
```

### 2. Run instant test (uses bundled sample images)
```bash
python3 test_model.py
```
This tests the model on the bundled underwater images and saves bounding-box annotated results in `runs/detect/predict/`.

### 3. Test your own image or video
```bash
python3 test_model.py path/to/your/image_or_video.mp4
```

### 4. Test live on webcam / USB camera
```bash
python3 test_model.py 0
```

### 5. Alternatively, run directly with YOLO CLI:
```bash
# Test sample image
yolo predict model=best.pt source=samples/gate_sample.jpg show=True

# Test live webcam
yolo predict model=best.pt source=0 show=True
```
