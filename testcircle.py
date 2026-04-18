from pathlib import Path
import json
import math
import shutil

import cv2
import numpy as np
from ultralytics import YOLO


# =========================
# 可调参数区
# =========================
MODEL_PATH = Path("runs/detect/runs/train/circle_model/weights/best.pt")
TEST_IMAGES_DIR = Path("test_images")

RESULT_ROOT = Path("result")
YOLO_RAW_DIR = RESULT_ROOT / "yoloraw"
ELLIPSE_RAY_DIR = RESULT_ROOT / "ellipse_ray_result"
COMPARE_DIR = RESULT_ROOT / "compare"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# YOLO 推理参数
YOLO_CONF = 0.25
YOLO_IMGSZ = 640

# ROI 外扩比例：在 YOLO 检测框四周各外扩一定比例，给边缘搜索留余量
ROI_EXPAND_RATIO = 0.18

# 图像预处理参数
USE_CLAHE = True
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
GAUSSIAN_KERNEL_SIZE = (5, 5)
CANNY_LOW_THRESHOLD = 50
CANNY_HIGH_THRESHOLD = 150
MORPH_CLOSE_KERNEL_SIZE = 3

# 多射线边缘搜索参数
RAY_COUNT = 36
RAY_STEP = 1.0
RAY_START_RADIUS_MIN = 8
RAY_START_RADIUS_RATIO = 0.06
EDGE_NEIGHBOR_RADIUS = 1
EDGE_NEIGHBOR_MIN_PIXELS = 1

# 椭圆拟合与异常过滤参数
MIN_FIT_POINTS = 12
MIN_AXIS_LENGTH = 5.0
MAX_AXIS_RATIO = 5.0
MAX_AXIS_SCALE_IN_ROI = 1.25
MAX_CENTER_SHIFT_RATIO = 0.45

# 绘制参数
DRAW_RAY_POINTS = True
DRAW_SKIPPED_DETECTIONS = True
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 0.7
TEXT_THICKNESS = 2


def ensure_output_dirs():
    """创建结果输出目录。"""
    YOLO_RAW_DIR.mkdir(parents=True, exist_ok=True)
    ELLIPSE_RAY_DIR.mkdir(parents=True, exist_ok=True)
    COMPARE_DIR.mkdir(parents=True, exist_ok=True)


def clear_result_dir():
    """清空 result 目录，确保每次测试输出互不干扰。"""
    if not RESULT_ROOT.exists():
        return

    for child in RESULT_ROOT.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def list_images(image_dir):
    """列出待批量处理的图片。"""
    if not image_dir.exists():
        raise FileNotFoundError(f"测试图片目录不存在: {image_dir}")

    image_paths = [
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(image_paths)


def read_image(image_path):
    """读取图片；使用 imdecode 兼容 Windows 中文路径。"""
    data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片: {image_path}")
    return image


def write_image(image_path, image):
    """保存图片；使用 imencode 兼容 Windows 中文路径。"""
    image_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(image_path.suffix, image)
    if not ok:
        raise ValueError(f"无法编码图片: {image_path}")
    buffer.tofile(str(image_path))


def clip_box(x1, y1, x2, y2, image_width, image_height):
    """将框坐标限制在图像范围内。"""
    x1 = max(0, min(int(round(x1)), image_width - 1))
    y1 = max(0, min(int(round(y1)), image_height - 1))
    x2 = max(0, min(int(round(x2)), image_width - 1))
    y2 = max(0, min(int(round(y2)), image_height - 1))

    if x2 <= x1:
        x2 = min(image_width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(image_height - 1, y1 + 1)

    return x1, y1, x2, y2


def expand_box(box, image_shape, expand_ratio):
    """按比例外扩 YOLO 检测框，并裁剪到图像范围内。"""
    image_height, image_width = image_shape[:2]
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = int(round(box_width * expand_ratio))
    pad_y = int(round(box_height * expand_ratio))

    return clip_box(
        x1 - pad_x,
        y1 - pad_y,
        x2 + pad_x,
        y2 + pad_y,
        image_width,
        image_height,
    )


def get_yolo_detections(yolo_result, image_shape):
    """从 Ultralytics 结果中取出检测框、类别和置信度。"""
    image_height, image_width = image_shape[:2]
    names = yolo_result.names if hasattr(yolo_result, "names") else {}
    detections = []

    if yolo_result.boxes is None:
        return detections

    for box in yolo_result.boxes:
        xyxy = box.xyxy[0].detach().cpu().numpy()
        conf = float(box.conf[0].detach().cpu().item()) if box.conf is not None else 0.0
        cls_id = int(box.cls[0].detach().cpu().item()) if box.cls is not None else -1
        cls_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)

        clipped_box = clip_box(
            xyxy[0],
            xyxy[1],
            xyxy[2],
            xyxy[3],
            image_width,
            image_height,
        )

        detections.append(
            {
                "box": clipped_box,
                "conf": conf,
                "cls_id": cls_id,
                "cls_name": cls_name,
            }
        )

    return detections


def preprocess_roi(roi):
    """ROI 转灰度、增强、去噪，并提取 Canny 边缘。"""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    if USE_CLAHE:
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE,
        )
        gray = clahe.apply(gray)

    denoised = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL_SIZE, 0)
    edges = cv2.Canny(denoised, CANNY_LOW_THRESHOLD, CANNY_HIGH_THRESHOLD)

    if MORPH_CLOSE_KERNEL_SIZE and MORPH_CLOSE_KERNEL_SIZE > 1:
        kernel = np.ones(
            (MORPH_CLOSE_KERNEL_SIZE, MORPH_CLOSE_KERNEL_SIZE),
            dtype=np.uint8,
        )
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return gray, denoised, edges


def max_distance_to_border(center, direction, width, height):
    """计算从中心沿某个方向走到 ROI 边界前的最大距离。"""
    cx, cy = center
    dx, dy = direction
    distances = []

    if dx > 1e-6:
        distances.append((width - 1 - cx) / dx)
    elif dx < -1e-6:
        distances.append((0 - cx) / dx)

    if dy > 1e-6:
        distances.append((height - 1 - cy) / dy)
    elif dy < -1e-6:
        distances.append((0 - cy) / dy)

    positive_distances = [distance for distance in distances if distance > 0]
    if not positive_distances:
        return 0.0

    return min(positive_distances)


def nearest_edge_in_window(edges, x, y):
    """在射线采样点附近的小窗口内寻找最近的边缘像素。"""
    height, width = edges.shape[:2]
    x0 = max(0, x - EDGE_NEIGHBOR_RADIUS)
    y0 = max(0, y - EDGE_NEIGHBOR_RADIUS)
    x1 = min(width - 1, x + EDGE_NEIGHBOR_RADIUS)
    y1 = min(height - 1, y + EDGE_NEIGHBOR_RADIUS)

    patch = edges[y0 : y1 + 1, x0 : x1 + 1]
    edge_pixels = np.argwhere(patch > 0)
    if len(edge_pixels) < EDGE_NEIGHBOR_MIN_PIXELS:
        return None

    # 取距离射线采样点最近的边缘像素，降低整数取样造成的漏检。
    rows = edge_pixels[:, 0] + y0
    cols = edge_pixels[:, 1] + x0
    distances = (cols - x) ** 2 + (rows - y) ** 2
    best_index = int(np.argmin(distances))
    return int(cols[best_index]), int(rows[best_index])


def find_edge_point_on_ray(edges, center, angle):
    """从初始中心沿单条射线向外搜索第一个可信边缘点。"""
    height, width = edges.shape[:2]
    dx = math.cos(angle)
    dy = math.sin(angle)
    max_radius = max_distance_to_border(center, (dx, dy), width, height)
    start_radius = max(RAY_START_RADIUS_MIN, min(width, height) * RAY_START_RADIUS_RATIO)

    if max_radius <= start_radius:
        return None

    radius = start_radius
    while radius < max_radius:
        x = int(round(center[0] + radius * dx))
        y = int(round(center[1] + radius * dy))

        if 0 <= x < width and 0 <= y < height:
            edge_point = nearest_edge_in_window(edges, x, y)
            if edge_point is not None:
                return edge_point

        radius += RAY_STEP

    return None


def collect_ray_edge_points(edges, center):
    """以 YOLO 框中心为初始中心，向 360 度发射多条射线并收集边缘点。"""
    points = []
    used_points = set()

    for index in range(RAY_COUNT):
        angle = 2.0 * math.pi * index / RAY_COUNT
        point = find_edge_point_on_ray(edges, center, angle)
        if point is None or point in used_points:
            continue

        used_points.add(point)
        points.append(point)

    return points


def is_valid_ellipse(ellipse, roi_shape, initial_center):
    """过滤明显异常的椭圆拟合结果。"""
    roi_height, roi_width = roi_shape[:2]
    (cx, cy), (axis_a, axis_b), angle = ellipse
    values = [cx, cy, axis_a, axis_b, angle]

    if not all(math.isfinite(float(value)) for value in values):
        return False, "non_finite"

    if not (0 <= cx < roi_width and 0 <= cy < roi_height):
        return False, "center_out_of_roi"

    long_axis = max(axis_a, axis_b)
    short_axis = min(axis_a, axis_b)
    if short_axis < MIN_AXIS_LENGTH or long_axis < MIN_AXIS_LENGTH:
        return False, "axis_too_small"

    if long_axis / max(short_axis, 1e-6) > MAX_AXIS_RATIO:
        return False, "axis_ratio_too_large"

    if long_axis > max(roi_width, roi_height) * MAX_AXIS_SCALE_IN_ROI:
        return False, "axis_too_large"

    center_shift = math.hypot(cx - initial_center[0], cy - initial_center[1])
    if center_shift > max(roi_width, roi_height) * MAX_CENTER_SHIFT_RATIO:
        return False, "center_shift_too_large"

    return True, "ok"


def fit_ellipse_from_points(points, roi_shape, initial_center):
    """用射线边缘点拟合椭圆。"""
    if len(points) < MIN_FIT_POINTS:
        return None, f"few_points:{len(points)}"

    fit_points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

    try:
        ellipse = cv2.fitEllipse(fit_points)
    except cv2.error:
        return None, "fit_exception"

    is_valid, reason = is_valid_ellipse(ellipse, roi_shape, initial_center)
    if not is_valid:
        return None, reason

    return ellipse, "ok"


def locate_pipe_mouth_ellipse(image, detection):
    """在单个 YOLO 检测框 ROI 内定位水管口椭圆中心。"""
    box = detection["box"]
    roi_box = expand_box(box, image.shape, ROI_EXPAND_RATIO)
    rx1, ry1, rx2, ry2 = roi_box
    roi = image[ry1:ry2, rx1:rx2]

    if roi.size == 0:
        return None, "empty_roi"

    x1, y1, x2, y2 = box
    initial_center_original = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    initial_center_roi = (
        initial_center_original[0] - rx1,
        initial_center_original[1] - ry1,
    )

    _, _, edges = preprocess_roi(roi)
    edge_points_roi = collect_ray_edge_points(edges, initial_center_roi)
    ellipse_roi, reason = fit_ellipse_from_points(
        edge_points_roi,
        roi.shape,
        initial_center_roi,
    )

    if ellipse_roi is None:
        return (
            {
                "roi_box": roi_box,
                "edge_points": [
                    (int(point[0] + rx1), int(point[1] + ry1))
                    for point in edge_points_roi
                ],
            },
            reason,
        )

    (cx, cy), axes, angle = ellipse_roi
    ellipse_original = ((cx + rx1, cy + ry1), axes, angle)
    edge_points_original = [
        (int(point[0] + rx1), int(point[1] + ry1)) for point in edge_points_roi
    ]

    return (
        {
            "roi_box": roi_box,
            "ellipse": ellipse_original,
            "center": (float(cx + rx1), float(cy + ry1)),
            "axes": (float(axes[0]), float(axes[1])),
            "angle": float(angle),
            "edge_points": edge_points_original,
        },
        "ok",
    )


def draw_label(image, text, origin, text_color=(255, 255, 255), bg_color=(0, 0, 0)):
    """画带背景的英文/数字标签，保证在复杂背景上可读。"""
    x, y = int(origin[0]), int(origin[1])
    text_size, baseline = cv2.getTextSize(text, FONT, TEXT_SCALE, TEXT_THICKNESS)
    text_width, text_height = text_size

    x = max(0, min(x, image.shape[1] - text_width - 6))
    y = max(text_height + baseline + 6, min(y, image.shape[0] - baseline - 4))

    cv2.rectangle(
        image,
        (x, y - text_height - baseline - 6),
        (x + text_width + 6, y + baseline + 2),
        bg_color,
        thickness=-1,
    )
    cv2.putText(
        image,
        text,
        (x + 3, y - 3),
        FONT,
        TEXT_SCALE,
        text_color,
        TEXT_THICKNESS,
        cv2.LINE_AA,
    )


def draw_yolo_detection(image, detection):
    """把 YOLO 原始检测框画到图像上。"""
    x1, y1, x2, y2 = detection["box"]
    label = f'{detection["cls_name"]} {detection["conf"]:.2f}'
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 255), 3)
    draw_label(image, label, (x1, y1 - 6), bg_color=(0, 90, 120))


def draw_skipped_detection(image, detection, reason):
    """调试用：拟合失败时只标记检测框和失败原因，不画中心。"""
    x1, y1, x2, y2 = detection["box"]
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 160, 255), 2)
    draw_label(
        image,
        f"skip {reason}",
        (x1, y2 + 28),
        text_color=(255, 255, 255),
        bg_color=(0, 90, 140),
    )


def draw_ellipse_result(image, detection, result):
    """把拟合椭圆、修正中心点和坐标文字画回原图。"""
    x1, y1, x2, y2 = detection["box"]
    rx1, ry1, rx2, ry2 = result["roi_box"]
    cx, cy = result["center"]

    # YOLO 框和外扩 ROI 框只做参考，真正结果是绿色椭圆和红色中心点。
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 255), 2)
    cv2.rectangle(image, (rx1, ry1), (rx2, ry2), (255, 180, 0), 1)

    cv2.ellipse(image, result["ellipse"], (0, 255, 0), 3, cv2.LINE_AA)
    cv2.drawMarker(
        image,
        (int(round(cx)), int(round(cy))),
        (0, 0, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=28,
        thickness=3,
        line_type=cv2.LINE_AA,
    )
    cv2.circle(image, (int(round(cx)), int(round(cy))), 5, (0, 0, 255), -1)

    if DRAW_RAY_POINTS:
        for point in result["edge_points"]:
            cv2.circle(image, point, 3, (0, 255, 255), -1)

    draw_label(
        image,
        f"center=({cx:.1f}, {cy:.1f})",
        (int(round(cx)) + 12, int(round(cy)) - 12),
        text_color=(255, 255, 255),
        bg_color=(0, 120, 0),
    )


def make_compare_image(yolo_image, ellipse_image):
    """生成左右对比图：左侧 YOLO 原框，右侧射线椭圆结果。"""
    height = max(yolo_image.shape[0], ellipse_image.shape[0])
    width_left = yolo_image.shape[1]
    width_right = ellipse_image.shape[1]
    header_height = 48

    compare = np.full(
        (height + header_height, width_left + width_right, 3),
        245,
        dtype=np.uint8,
    )
    compare[header_height : header_height + yolo_image.shape[0], :width_left] = yolo_image
    compare[
        header_height : header_height + ellipse_image.shape[0],
        width_left : width_left + width_right,
    ] = ellipse_image

    cv2.putText(
        compare,
        "YOLO raw",
        (24, 32),
        FONT,
        1.0,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        compare,
        "Ellipse ray result",
        (width_left + 24, 32),
        FONT,
        1.0,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.line(compare, (width_left, 0), (width_left, height + header_height), (30, 30, 30), 2)
    return compare


def serialize_detection(detection):
    """把检测信息整理成 JSON 可保存的格式。"""
    return {
        "box": [int(value) for value in detection["box"]],
        "conf": round(float(detection["conf"]), 6),
        "cls_id": int(detection["cls_id"]),
        "cls_name": detection["cls_name"],
    }


def serialize_ellipse_result(result):
    """把椭圆结果整理成 JSON 可保存的格式。"""
    if result is None or "ellipse" not in result:
        return None

    cx, cy = result["center"]
    axis_a, axis_b = result["axes"]
    return {
        "center": [round(float(cx), 3), round(float(cy), 3)],
        "axes": [round(float(axis_a), 3), round(float(axis_b), 3)],
        "angle": round(float(result["angle"]), 3),
        "roi_box": [int(value) for value in result["roi_box"]],
        "edge_point_count": len(result["edge_points"]),
    }


def save_json(path, data):
    """保存 JSON 结果，方便后续分析中心坐标。"""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def process_one_image(model, image_path):
    """处理单张图片：YOLO 检测、ROI 射线搜索、椭圆拟合、绘图保存。"""
    image = read_image(image_path)
    yolo_result = model.predict(
        source=str(image_path),
        conf=YOLO_CONF,
        imgsz=YOLO_IMGSZ,
        verbose=False,
    )[0]

    detections = get_yolo_detections(yolo_result, image.shape)
    yolo_image = image.copy()
    ellipse_image = image.copy()

    image_record = {
        "image": image_path.name,
        "detections": [],
        "success_count": 0,
        "skip_count": 0,
    }

    for detection_index, detection in enumerate(detections):
        draw_yolo_detection(yolo_image, detection)
        ellipse_result, reason = locate_pipe_mouth_ellipse(image, detection)

        detection_record = {
            "index": detection_index,
            "yolo": serialize_detection(detection),
            "status": reason,
            "ellipse": serialize_ellipse_result(ellipse_result),
        }

        if reason == "ok":
            draw_ellipse_result(ellipse_image, detection, ellipse_result)
            image_record["success_count"] += 1
        else:
            if DRAW_SKIPPED_DETECTIONS:
                draw_skipped_detection(ellipse_image, detection, reason)
            image_record["skip_count"] += 1

        image_record["detections"].append(detection_record)

    compare_image = make_compare_image(yolo_image, ellipse_image)

    write_image(YOLO_RAW_DIR / image_path.name, yolo_image)
    write_image(ELLIPSE_RAY_DIR / image_path.name, ellipse_image)
    write_image(COMPARE_DIR / image_path.name, compare_image)

    return image_record


def main():
    """批量处理 test_images 文件夹中的图片。"""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO 权重不存在: {MODEL_PATH}")

    clear_result_dir()
    ensure_output_dirs()
    image_paths = list_images(TEST_IMAGES_DIR)
    if not image_paths:
        raise FileNotFoundError(f"没有在 {TEST_IMAGES_DIR} 中找到测试图片")

    model = YOLO(str(MODEL_PATH))
    all_records = []

    for image_path in image_paths:
        record = process_one_image(model, image_path)
        all_records.append(record)
        print(
            f'{image_path.name}: YOLO={len(record["detections"])} '
            f'成功={record["success_count"]} 跳过={record["skip_count"]}'
        )

    save_json(YOLO_RAW_DIR / "yoloraw.json", all_records)
    save_json(ELLIPSE_RAY_DIR / "ellipse_ray_result.json", all_records)
    save_json(COMPARE_DIR / "compare.json", all_records)

    print("批量处理完成。")
    print(f"YOLO 原始检测框: {YOLO_RAW_DIR}")
    print(f"射线椭圆结果: {ELLIPSE_RAY_DIR}")
    print(f"左右对比结果: {COMPARE_DIR}")


if __name__ == "__main__":
    main()
