"""
Mô-đun khử trùng lặp ảnh sử dụng Perceptual Hashing (dHash).
"""

import logging
from pathlib import Path
from typing import Dict, List
import cv2
import numpy as np

from .data_types import ImageSample

logger = logging.getLogger("DatasetPreprocessor")


class ImageDeduplicator:
    """Mô-đun phát hiện và loại bỏ các ảnh trùng lặp hoặc gần giống nhau."""

    @staticmethod
    def compute_dhash(image: np.ndarray, hash_size: int = 8) -> int:
        """
        Tính toán chuỗi mã băm dHash (Difference Hash) cho ảnh OpenCV.

        Args:
            image: Ảnh đầu vào BGR.
            hash_size: Kích thước lưới băm.

        Returns:
            Số nguyên biểu diễn dHash của ảnh.
        """
        resized = cv2.resize(image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if len(resized.shape) == 3 else resized
        diff = gray[:, 1:] > gray[:, :-1]
        return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

    @classmethod
    def filter_duplicates(cls, samples: List[ImageSample], max_distance: int = 2) -> List[ImageSample]:
        """
        Lọc bỏ các ảnh trùng lặp dựa trên khoảng cách Hamming của mã băm dHash.

        Args:
            samples: Danh sách mẫu ảnh.
            max_distance: Ngưỡng khoảng cách Hamming tối đa để coi là ảnh trùng.

        Returns:
            Danh sách các mẫu ảnh duy nhất đã được lọc.
        """
        hashes: Dict[int, Path] = {}
        unique_samples: List[ImageSample] = []
        dup_count = 0

        for sample in samples:
            if sample.image is None:
                continue
            h = cls.compute_dhash(sample.image)
            is_dup = any(bin(h ^ existing).count("1") <= max_distance for existing in hashes)

            if is_dup:
                dup_count += 1
            else:
                hashes[h] = sample.image_path
                unique_samples.append(sample)

        if dup_count > 0:
            logger.info(f"Đã loại bỏ {dup_count} ảnh trùng lặp/gần giống nhau.")
        return unique_samples
