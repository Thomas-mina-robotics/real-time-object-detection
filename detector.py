"""YOLO object detection shared by the desktop app and the command line."""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

if TYPE_CHECKING:
    from numpy.typing import NDArray

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PRESETS = {"light": (320, 3), "balanced": (480, 1), "detail": (640, 1)}
CSV_COLUMNS = ["frame", "time_s", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]


@dataclass(frozen=True)
class Detection:
    class_id: int
    name: str
    confidence: float
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class FrameResult:
    index: int
    time_s: float
    fps: float
    counts: Counter[str]
    image: NDArray


@dataclass(frozen=True)
class Options:
    source: int | str
    confidence: float = 0.35
    preset: str = "light"
    stride: int | None = None
    device: str = "auto"
    save: bool = False
    csv: bool = False
    output: Path = Path("runs")

    def __post_init__(self):
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError("Confidence must be greater than 0 and at most 1.")
        if self.preset not in PRESETS:
            raise ValueError("Unknown processing preset.")
        if self.stride is not None and self.stride < 1:
            raise ValueError("Frame stride must be at least 1.")


@dataclass(frozen=True)
class RunResult:
    frames: int
    output: Path | None


def parse_source(value: str) -> int | str:
    return int(value) if value.isascii() and value.isdecimal() else value


def count_detections(detections: list[Detection]) -> Counter[str]:
    return Counter(detection.name for detection in detections)


class CsvExport:
    def __init__(self, path: Path):
        self.path = path
        self.rows = []

    def append(self, index: int, time_s: float, detections: list[Detection]):
        self.rows.extend(
            (index, round(time_s, 4), item.class_id, item.name, round(item.confidence, 6), *item.box)
            for item in detections
        )
        if len(self.rows) >= 1024:
            self.flush()

    def flush(self):
        import pandas as pd

        first_write = not self.path.exists()
        if first_write or self.rows:
            pd.DataFrame(self.rows, columns=CSV_COLUMNS).to_csv(
                self.path, mode="a", header=first_write, index=False, encoding="utf-8"
            )
            self.rows.clear()


def get_detections(model, frame, confidence, size, device):
    result = model.predict(frame, conf=confidence, imgsz=size, device=device, verbose=False)[0]
    if result.boxes is None:
        return []
    height, width = frame.shape[:2]
    detections = []
    for left, top, right, bottom, score, class_number in result.boxes.data.cpu().tolist():
        box = (
            min(max(round(left), 0), width - 1), min(max(round(top), 0), height - 1),
            min(max(round(right), 0), width - 1), min(max(round(bottom), 0), height - 1),
        )
        class_id = int(class_number)
        detections.append(Detection(class_id, result.names[class_id], score, box))
    return detections


def annotate(frame, detections, fps):
    import cv2

    height, width = frame.shape[:2]
    scale = min(1.5, max(0.4, width / 1250))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        color = tuple(90 + (detection.class_id * step) % 150 for step in (43, 71, 97))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.name} {detection.confidence:.0%}"
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, 1)
        left = max(0, min(x1, width - text_w - 8))
        top = max(0, y1 - text_h - baseline - 8)
        cv2.rectangle(frame, (left, top), (left + text_w + 8, top + text_h + baseline + 8), color, -1)
        cv2.putText(frame, label, (left + 4, top + text_h + 3), font, scale, (12, 16, 20), 1, cv2.LINE_AA)

    summary = f"{fps:.1f} FPS | {len(detections)} objects"
    (text_w, text_h), baseline = cv2.getTextSize(summary, font, scale, 1)
    bottom = height - 1
    top = max(0, bottom - text_h - baseline - 10)
    cv2.rectangle(frame, (0, top), (text_w + 12, bottom), (24, 32, 40), -1)
    cv2.putText(frame, summary, (6, max(text_h, bottom - baseline - 4)), font, scale, (248, 248, 248), 1, cv2.LINE_AA)
    return frame


def open_writer(directory, frame, fps):
    import cv2

    height, width = frame.shape[:2]
    size = (width + width % 2, height + height % 2)
    for name, codec in (("annotated.mp4", "mp4v"), ("annotated.avi", "MJPG")):
        writer = cv2.VideoWriter(str(directory / name), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, size
        writer.release()
        (directory / name).unlink(missing_ok=True)
    raise RuntimeError("OpenCV could not create an MP4 or AVI video on this system.")


def run_detection(
    options: Options,
    on_frame: Callable[[FrameResult], None] | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    *,
    model=None,
) -> RunResult:
    import cv2
    import numpy as np

    source = options.source
    camera = isinstance(source, int)
    path = None if camera else Path(source)
    if path is not None and not path.is_file():
        raise ValueError(f"Input file does not exist: {path}")
    image_input = path is not None and path.suffix.lower() in IMAGE_TYPES
    size, default_stride = PRESETS[options.preset]
    stride = options.stride or default_stride
    device = options.device
    if model is None:
        import torch
        from ultralytics import YOLO

        if device == "auto":
            device = "0" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and options.preset == "light":
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        model = YOLO("yolo11n.pt")
    if should_stop():
        return RunResult(0, None)

    capture = writer = csv_export = directory = None
    processed = 0
    try:
        if image_input:
            # imdecode also handles Windows paths with non-ASCII characters.
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Could not decode image: {path}")
            source_fps = 1.0
        else:
            capture = cv2.VideoCapture(source)
            if not capture.isOpened():
                raise ValueError(f"Could not open {'camera' if camera else 'video'}: {source}")
            if camera and options.preset == "light":
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            source_fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(source_fps) or source_fps <= 0:
                source_fps = 25.0

        index = 0
        start = previous = perf_counter()
        fps = 0.0
        camera_origin = last_saved_frame = None
        written = 0
        while not should_stop():
            if capture is not None:
                ok, frame = capture.read()
                if not ok:
                    if camera and not should_stop():
                        raise RuntimeError(f"Camera {source} stopped sending frames.")
                    break
            if index % stride != 0:
                index += 1
                continue
            captured_at = perf_counter()
            detections = get_detections(model, frame, options.confidence, size, device)
            now = perf_counter()
            sample_fps = 1 / max(now - previous, 0.000001)
            fps = sample_fps if not processed else 0.8 * fps + 0.2 * sample_fps
            previous = now
            time_s = captured_at - start if camera else index / source_fps
            counts = count_detections(detections)
            annotate(frame, detections, fps)

            if directory is None and (options.save or options.csv):
                directory = options.output / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
                directory.mkdir(parents=True, exist_ok=False)
                if options.csv:
                    csv_export = CsvExport(directory / "detections.csv")
            if csv_export is not None:
                csv_export.append(index, time_s, detections)
            if options.save and image_input:
                ok, encoded = cv2.imencode(".jpg", frame)
                if not ok:
                    raise RuntimeError("Could not encode the annotated image.")
                encoded.tofile(directory / "annotated.jpg")
            elif options.save:
                output_fps = min(30.0, source_fps / stride) if camera else source_fps / stride
                if writer is None:
                    writer, (out_width, out_height) = open_writer(directory, frame, output_fps)
                    camera_origin = captured_at
                height, width = frame.shape[:2]
                if (width, height) == (out_width, out_height):
                    output_frame = frame
                elif width + width % 2 == out_width and height + height % 2 == out_height:
                    output_frame = cv2.copyMakeBorder(frame, 0, out_height - height, 0, out_width - width, cv2.BORDER_CONSTANT)
                else:
                    output_frame = cv2.resize(frame, (out_width, out_height))
                if camera:
                    target = round((captured_at - camera_origin) * output_fps)
                    while last_saved_frame is not None and written < target:
                        writer.write(last_saved_frame)
                        written += 1
                    if written <= target:
                        writer.write(output_frame)
                        written += 1
                    last_saved_frame = output_frame
                else:
                    writer.write(output_frame)

            if on_frame is not None:
                on_frame(FrameResult(index, time_s, fps, counts, frame))
            processed += 1
            if image_input:
                break
            index += 1
        if not processed and not should_stop():
            raise ValueError("No frames could be decoded from the selected input.")
        return RunResult(processed, directory)
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if csv_export is not None:
            csv_export.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=parse_source, required=True, help="Camera index, image, or video path")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--preset", choices=PRESETS, default="light")
    parser.add_argument("--stride", type=int, help="Process every Nth frame (1 keeps all frames)")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or CUDA index such as 0")
    parser.add_argument("--save", action="store_true", help="Save annotated image or silent video")
    parser.add_argument("--csv", action="store_true", help="Export one CSV row per detection")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    last_report = -float("inf")

    def report(frame):
        nonlocal last_report
        now = perf_counter()
        if now - last_report >= 1:
            summary = ", ".join(f"{name}: {count}" for name, count in frame.counts.most_common())
            print(f"Frame {frame.index} | {frame.fps:.1f} FPS | {summary or 'No detections'}", flush=True)
            last_report = now

    try:
        result = run_detection(Options(**vars(args)), on_frame=report)
    except KeyboardInterrupt:
        print("Stopped. Any saved results are under the chosen output folder.")
        return 130
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        parser.exit(1, f"Error: {error}" + chr(10))
    print(f"Processed {result.frames} frame(s).")
    if result.output:
        print(f"Results: {result.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
