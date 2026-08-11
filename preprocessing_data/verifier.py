"""
Mô-đun kiểm tra và làm sạch dữ liệu ảnh, nhãn YOLO.
"""

import logging
from pathlib import Path
from typing import List
import cv2

from .data_types import BBox, ImageSample

logger = logging.getLogger("DatasetPreprocessor")


class DataVerifier:
    """Mô-đun đọc, kiểm tra tính hợp lệ của ảnh và làm sạch bounding box YOLO."""

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    @classmethod
    def verify_and_load_split(cls, split_dir: Path) -> List[ImageSample]:
        """
        Quét thư mục split, kiểm tra ảnh không bị lỗi và đọc danh sách bounding box hợp lệ.

        Args:
            split_dir: Đường dẫn thư mục tập dữ liệu (train, valid hoặc test).

        Returns:
            Danh sách các đối tượng ImageSample đã qua kiểm tra.
        """
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"

        if not img_dir.exists():
            logger.warning(f"Không tìm thấy thư mục ảnh: {img_dir}")
            return []

        image_files = [p for p in img_dir.iterdir() if p.suffix.lower() in cls.SUPPORTED_EXTENSIONS]
        verified_samples: List[ImageSample] = []
        corrupted_count, cleaned_count = 0, 0

        for img_path in image_files:
            # Kiểm tra ảnh có đọc được bằng OpenCV hay không
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                logger.warning(f"Bỏ qua ảnh lỗi/không đọc được: {img_path.name}")
                corrupted_count += 1
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            bboxes: List[BBox] = []

            # Đọc file nhãn nếu tồn tại
            if lbl_path.exists():
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) != 5:
                            logger.warning(f"Bỏ qua dòng nhãn sai định dạng trong {lbl_path.name}: '{line.strip()}'")
                            continue

                        try:
                            cls_id = int(parts[0])
                            xc, yc, w, h = map(float, parts[1:])
                            box = BBox(cls_id, xc, yc, w, h)

                            if not box.is_valid():
                                cleaned_count += 1
                                box = box.clamp()

                            bboxes.append(box)
                        except ValueError:
                            continue

            verified_samples.append(
                ImageSample(image_path=img_path, label_path=lbl_path, bboxes=bboxes, image=img)
            )

        logger.info(
            f"Tập '{split_dir.name}': Đã xác minh {len(verified_samples)} ảnh hợp lệ, "
            f"bỏ qua {corrupted_count} ảnh lỗi, hiệu chỉnh {cleaned_count} bounding box."
        )
        return verified_samples
