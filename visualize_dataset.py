#!/usr/bin/env python3
"""
visualize_dataset.py

Script trực quan hóa (visualize) ngẫu nhiên các ảnh và Bounding Box YOLO
trong dataset đã tiền xử lý để kiểm tra xem tọa độ BBox có khớp với vật thể không.

Cách sử dụng:
    python visualize_dataset.py --data_dir dataset_processed --num_samples 6 --split train
"""

import argparse
import random
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import yaml

CLASS_COLORS = [
    (0, 0, 255),    # 0: fire_only - Đỏ
    (0, 255, 255),  # 1: over_flow - Vàng
    (255, 0, 0),    # 2: pot_fire  - Xanh dương
]


def load_yaml_names(data_dir: Path):
    """Đọc tên các lớp từ file data.yaml."""
    yaml_path = data_dir / "data.yaml"
    if yaml_path.exists():
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            return data.get("names", ["fire_only", "over_flow", "pot_fire"])
    return ["fire_only", "over_flow", "pot_fire"]


def draw_yolo_bboxes(img_path: Path, lbl_path: Path, class_names: list):
    """Vẽ bounding box lên ảnh OpenCV."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    h, w = img.shape[:2]

    if lbl_path.exists():
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])

                # Đổi từ tọa độ chuẩn hóa YOLO 0-1 sang tọa độ Pixel
                x1 = int((xc - bw / 2.0) * w)
                y1 = int((yc - bh / 2.0) * h)
                x2 = int((xc + bw / 2.0) * w)
                y2 = int((yc + bh / 2.0) * h)

                color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
                cls_name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)

                # Vẽ khung chữ nhật và nhãn
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    img,
                    cls_name,
                    (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description="Trực quan hóa Bounding Box Dataset YOLO")
    parser.add_argument("--data_dir", type=str, default="dataset_processed", help="Thư mục dataset")
    parser.add_argument("--split", type=str, default="train", help="Tập dữ liệu (train/valid/test)")
    parser.add_argument("--num_samples", type=int, default=6, help="Số lượng ảnh mẫu hiển thị")
    parser.add_argument("--only_overflow", action="store_true", help="Chỉ hiển thị các ảnh có nhãn over_flow")
    args = parser.parse_args()

    data_path = Path(args.data_dir)
    img_dir = data_path / args.split / "images"
    lbl_dir = data_path / args.split / "labels"

    class_names = load_yaml_names(data_path)
    img_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.webp"))

    if not img_files:
        print(f"Không tìm thấy ảnh trong {img_dir}")
        return

    # Lọc ảnh chứa nhãn over_flow nếu yêu cầu
    selected_files = []
    if args.only_overflow:
        for img_p in img_files:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if lbl_p.exists():
                with open(lbl_p, "r", encoding="utf-8") as f:
                    content = f.read()
                    if " 1 " in content or content.startswith("1 "):
                        selected_files.append(img_p)
    else:
        selected_files = img_files

    if not selected_files:
        print("Không tìm thấy ảnh thỏa mãn điều kiện lọc.")
        return

    samples = random.sample(selected_files, min(len(selected_files), args.num_samples))

    rows = 2
    cols = (len(samples) + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(15, 8))
    axes = axes.flatten() if isinstance(axes, (list, tuple, object)) else [axes]

    for i, img_path in enumerate(samples):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        vis_img = draw_yolo_bboxes(img_path, lbl_path, class_names)

        if vis_img is not None:
            axes[i].imshow(vis_img)
            axes[i].set_title(img_path.name[:25], fontsize=9)
            axes[i].axis("off")

    for j in range(len(samples), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    output_preview = data_path / "visualization_preview.png"
    plt.savefig(output_preview, bbox_inches="tight")
    print(f"Đã lưu ảnh trực quan hóa tại: {output_preview.resolve()}")
    plt.show()


if __name__ == "__main__":
    main()
