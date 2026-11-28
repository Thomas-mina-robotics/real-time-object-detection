"""Exercise the pipeline with deterministic boxes and real OpenCV file I/O."""

from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from detector import CSV_COLUMNS, CsvExport, Detection, Options, count_detections, parse_source, run_detection


class StubModel:
    def __init__(self):
        self.calls = []

    def predict(self, frame, **options):
        self.calls.append(options)
        coordinates = [[-2, 8, 200, 100, 0.9, 0], [20, 20, 48, 45, 0.8, 0]]
        boxes = SimpleNamespace(data=SimpleNamespace(cpu=lambda: np.array(coordinates)))
        return [SimpleNamespace(boxes=boxes, names={0: "cup"})]


def test_options_and_type_counts():
    assert parse_source("0") == 0
    assert parse_source("clips/cup.mp4") == "clips/cup.mp4"
    box = (0, 0, 15, 15)
    counts = count_detections([Detection(0, "cup", 0.9, box), Detection(0, "cup", 0.8, box), Detection(2, "laptop", 0.7, box)])
    assert counts == {"cup": 2, "laptop": 1}
    for settings in ({"confidence": 0}, {"confidence": float("nan")}, {"stride": 0}):
        with pytest.raises(ValueError):
            Options(0, **settings)


def test_empty_csv_keeps_one_header(tmp_path):
    path = tmp_path / "empty.csv"
    exporter = CsvExport(path)
    exporter.flush()
    exporter.flush()
    table = pd.read_csv(path)
    assert list(table.columns) == CSV_COLUMNS
    assert table.empty


def test_image_renders_and_exports(tmp_path):
    image = tmp_path / "source.png"
    assert cv2.imwrite(str(image), np.zeros((64, 96, 3), dtype=np.uint8))
    model = StubModel()
    previews = []
    options = Options(str(image), confidence=0.5, save=True, csv=True, output=tmp_path / "runs")
    result = run_detection(options, previews.append, model=model)
    assert result.frames == 1
    assert model.calls == [{"conf": 0.5, "imgsz": 320, "device": "auto", "verbose": False}]
    assert previews[0].counts == {"cup": 2}
    assert cv2.imread(str(result.output / "annotated.jpg")).any()
    table = pd.read_csv(result.output / "detections.csv")
    assert list(table["class_name"]) == ["cup", "cup"]
    assert table.iloc[0][["x1", "y1", "x2", "y2"]].tolist() == [0, 8, 95, 63]


def test_video_stride_and_output_rate(tmp_path):
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 12, (96, 64))
    assert writer.isOpened()
    try:
        for level in range(9):
            writer.write(np.full((64, 96, 3), level, dtype=np.uint8))
    finally:
        writer.release()
    model = StubModel()
    previews = []
    options = Options(str(video), stride=3, save=True, csv=True, output=tmp_path / "runs")
    result = run_detection(options, previews.append, model=model)
    assert result.frames == 3
    assert [frame.index for frame in previews] == [0, 3, 6]
    assert [frame.time_s for frame in previews] == pytest.approx([0.0, 0.25, 0.5])
    exported = next(result.output.glob("annotated.*"))
    capture = cv2.VideoCapture(str(exported))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(4)
        assert round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    finally:
        capture.release()
    table = pd.read_csv(result.output / "detections.csv")
    assert list(table["frame"]) == [0, 0, 3, 3, 6, 6]
