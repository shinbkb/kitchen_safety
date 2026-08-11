"""
Định nghĩa các cấu trúc dữ liệu chính (Data Classes) cho việc xử lý bounding box và mẫu dữ liệu.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np


@dataclass
class BBox:
    """Biểu diễn Bounding Box dạng YOLO chuẩn hóa (tọa độ từ 0.0 đến 1.0)."""
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def is_valid(self, eps: float = 1e-4) -> bool:
        """Kiểm tra tọa độ và kích thước bounding box có hợp lệ hay không."""
        valid_coords = (-eps <= self.x_center <= 1.0 + eps) and (-eps <= self.y_center <= 1.0 + eps)
        valid_dims = (0.0 < self.width <= 1.0 + eps) and (0.0 < self.height <= 1.0 + eps)
        return valid_coords and valid_dims

    def clamp(self) -> BBox:
        """Ép tọa độ về chính xác khoảng [0.0, 1.0] để tránh lỗi làm tròn số thực."""
        x_min = max(0.0, self.x_center - self.width / 2.0)
        y_min = max(0.0, self.y_center - self.height / 2.0)
        x_max = min(1.0, self.x_center + self.width / 2.0)
        y_max = min(1.0, self.y_center + self.height / 2.0)

        w = max(1e-5, x_max - x_min)
        h = max(1e-5, y_max - y_min)
        xc = (x_min + x_max) / 2.0
        yc = (y_min + y_max) / 2.0

        return BBox(
            class_id=int(self.class_id),
            x_center=round(float(xc), 6),
            y_center=round(float(yc), 6),
            width=round(float(w), 6),
            height=round(float(h), 6),
        )

    def to_yolo_line(self) -> str:
        """Chuyển đổi thông tin BBox thành chuỗi định dạng dòng trong file nhãn YOLO."""
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"


@dataclass
class ImageSample:
    """Lưu trữ thông tin ảnh, đường dẫn nhãn và danh sách bounding box."""
    image_path: Path
    label_path: Path
    bboxes: List[BBox] = field(default_factory=list)
    image: Optional[np.ndarray] = None


@dataclass
class DatasetStats:
    """Lưu trữ thông tin thống kê số lượng ảnh và nhãn cho từng split."""
    split: str
    total_images: int = 0
    total_bboxes: int = 0
    class_counts: Dict[int, int] = field(default_factory=dict)
