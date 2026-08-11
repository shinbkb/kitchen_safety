"""
Mô-đun tăng cường dữ liệu (Augmentation) an toàn cho Bounding Box YOLO bằng Albumentations.
"""

import logging
from typing import List, Tuple
import albumentations as A
import cv2
import numpy as np

from .data_types import BBox

logger = logging.getLogger("DatasetPreprocessor")


class YOLOAugmentor:
    """Mô-đun biến đổi ảnh và cập nhật chính xác vị trí Bounding Box YOLO."""

    def __init__(self, min_visibility: float = 0.3):
        self.min_visibility = min_visibility
        self.pipeline = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                A.OneOf(
                    [
                        A.MotionBlur(blur_limit=5, p=1.0),
                        A.GaussianBlur(blur_limit=5, p=1.0),
                        A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                    ],
                    p=0.3,
                ),
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.1,
                    rotate_limit=15,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(114, 114, 114),
                    p=0.4,
                ),
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
                min_visibility=self.min_visibility,
                min_area=10.0,
            ),
        )

    def augment(
        self, image: np.ndarray, bboxes: List[BBox], num_augments: int = 1
    ) -> List[Tuple[np.ndarray, List[BBox]]]:
        """
        Tạo các bản sao tăng cường của ảnh và bounding box tương ứng.

        Args:
            image: Ảnh BGR đầu vào.
            bboxes: Danh sách bounding box ban đầu.
            num_augments: Số bản sao tăng cường cần tạo.

        Returns:
            Danh sách các cặp (ảnh_đã_biến_đổi, danh_sách_bbox_mới).
        """
        if not bboxes:
            return []

        alb_bboxes = [[b.x_center, b.y_center, b.width, b.height] for b in bboxes]
        class_labels = [b.class_id for b in bboxes]
        results: List[Tuple[np.ndarray, List[BBox]]] = []

        for _ in range(num_augments):
            try:
                transformed = self.pipeline(image=image, bboxes=alb_bboxes, class_labels=class_labels)
                aug_boxes = [
                    BBox(cid, box[0], box[1], box[2], box[3]).clamp()
                    for box, cid in zip(transformed["bboxes"], transformed["class_labels"])
                ]
                valid_boxes = [b for b in aug_boxes if b.is_valid()]
                if valid_boxes:
                    results.append((transformed["image"], valid_boxes))
            except Exception as e:
                logger.debug(f"Lỗi khi thực hiện augmentation: {e}")
                continue

        return results
