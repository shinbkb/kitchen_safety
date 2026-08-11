"""
Mô-đun tính toán và in bảng báo cáo thống kê dữ liệu.
"""

import logging
from typing import Dict, List

from .data_types import DatasetStats, ImageSample

logger = logging.getLogger("DatasetPreprocessor")

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False


class StatisticsReporter:
    """Mô-đun tổng hợp và in thống kê số lượng ảnh, bounding box từng lớp."""

    @staticmethod
    def calculate_stats(split_name: str, samples: List[ImageSample], class_names: Dict[int, str]) -> DatasetStats:
        """
        Tính toán số lượng ảnh và số lượng nhãn theo từng lớp.

        Args:
            split_name: Tên tập dữ liệu (train/valid/test).
            samples: Danh sách mẫu ảnh.
            class_names: Dictionary ánh xạ ID lớp sang tên lớp.

        Returns:
            Đối tượng DatasetStats chứa thông tin thống kê.
        """
        stats = DatasetStats(
            split=split_name,
            total_images=len(samples),
            total_bboxes=0,
            class_counts={cid: 0 for cid in class_names},
        )
        for sample in samples:
            stats.total_bboxes += len(sample.bboxes)
            for box in sample.bboxes:
                stats.class_counts[box.class_id] = stats.class_counts.get(box.class_id, 0) + 1
        return stats

    @classmethod
    def print_comparison_table(
        cls,
        before_stats: List[DatasetStats],
        after_stats: List[DatasetStats],
        class_names: Dict[int, str],
    ):
        """In bảng so sánh thống kê dữ liệu TRƯỚC và SAU khi xử lý."""
        headers = ["Split", "Metric"] + [class_names[cid] for cid in sorted(class_names.keys())] + ["Total BBoxes", "Total Images"]
        rows = []

        before_dict = {s.split: s for s in before_stats}
        after_dict = {s.split: s for s in after_stats}

        for split in ["train", "valid", "test"]:
            if split in before_dict:
                b = before_dict[split]
                rows.append([split, "TRƯỚC"] + [b.class_counts.get(cid, 0) for cid in sorted(class_names.keys())] + [b.total_bboxes, b.total_images])

            if split in after_dict:
                a = after_dict[split]
                rows.append([split, "SAU"] + [a.class_counts.get(cid, 0) for cid in sorted(class_names.keys())] + [a.total_bboxes, a.total_images])
                rows.append(["---"] * len(headers))

        logger.info("\n" + "=" * 70)
        logger.info("BẢNG TỔNG HỢP THỐNG KÊ TIỀN XỬ LÝ & AUGMENTATION DATASET")
        logger.info("=" * 70)

        if HAS_TABULATE:
            logger.info("\n" + tabulate(rows, headers=headers, tablefmt="grid"))
        else:
            fmt_str = "{:<8} {:<8} " + " ".join(["{:<12}"] * len(class_names)) + " {:<14} {:<12}"
            logger.info(fmt_str.format(*headers))
            logger.info("-" * 70)
            for row in rows:
                if row[0] != "---":
                    logger.info(fmt_str.format(*[str(x) for x in row]))
        logger.info("=" * 70)
