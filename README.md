# Real-Time Object Detection

[Open the Google Colab notebook](https://colab.research.google.com/github/Thomas-mina-robotics/real-time-object-detection/blob/main/Object_Detection_Colab.ipynb)

Python object detection for webcams, images, and videos. The desktop preview shows bounding boxes, class names, confidence scores, processing FPS, and counts by class in the current frame. Save annotated media and export detections to CSV from the same run.

## Run in VS Code

1. Install Python 3.11 or 3.12 and the VS Code Python extension. In a terminal, clone the repo and create a virtual environment:

```sh
git clone https://github.com/Thomas-mina-robotics/real-time-object-detection.git
cd real-time-object-detection
python -m venv .venv
```

2. Open this folder in VS Code. Use **Python: Select Interpreter** to pick the `.venv` interpreter and open a new terminal. If `python` is missing on macOS/Linux, use `python3` to create the environment.
3. Install the dependencies and launch the desktop app:

```sh
python -m pip install -r requirements.txt PySide6
python app.py
```

4. Select a confidence threshold and preset. Before choosing **Start camera** or **Open image or video**, enable **Save annotated media** or **Export detections to CSV** as needed. Camera `0` is the default. The first run downloads `yolo11n.pt` if it is missing.

## Run in Google Colab

1. Open the [Colab notebook](https://colab.research.google.com/github/Thomas-mina-robotics/real-time-object-detection/blob/main/Object_Detection_Colab.ipynb) and run the cells in order. A GPU runtime is optional.
2. Upload one image or short video. Choose a preset and the minimum confidence in the detection cell.
3. Run the last cell to download a ZIP containing the annotated media and CSV. Use the desktop app for continuous webcam capture.

## Performance presets

| Preset | YOLO input size | Frames processed |
| --- | ---: | --- |
| Light (default) | 320 | Every third frame |
| Balanced | 480 | Every frame |
| Detail | 640 | Every frame |

Start with **Light** on low-power devices. Lower resolution may miss small objects, and skipped frames can miss brief appearances. Use `--stride 1` to process every frame with the 320-pixel input. The FPS display measures processing speed. The class counts apply to the current frame.

## Command line and outputs

```sh
python detector.py --source "clip.mp4" --preset light --confidence 0.4 --device cpu --save --csv
python detector.py --source "image.jpg" --preset detail --save --csv
```

Use `--source 0` for a camera and Ctrl+C to stop. Use `--help` to list the options.

Each run saves in a separate subfolder under `runs/` or your chosen folder. Images are JPEG. Video exports are silent MP4, with AVI as a codec fallback. For recorded clips, skipping frames reduces the output frame rate to keep the approximate duration. The CSV has one row per detection, with the source frame index (starting at 0), elapsed time, class, confidence from 0 to 1, and box coordinates in source pixels.

## Tests and model

```sh
python -m pip install pytest
python -m pytest -q
```

Tests use fixed detection outputs to check class counts, box coordinates, frame sampling, and OpenCV and Pandas exports. The pretrained [YOLO11n](https://docs.ultralytics.com/models/yolo11/) detection checkpoint uses COCO classes including `cell phone`, `cup`, and `laptop`. See the [Ultralytics license information](https://www.ultralytics.com/license).
