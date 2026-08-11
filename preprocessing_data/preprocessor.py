"""
Mô-đun điều phối chính (Main Pipeline) tiền xử lý dữ liệu YOLO.
"""

import logging
from pathlib import Path
import shutil
from typing import Dict, List, Optional
import cv2
from tqdm import tqdm
import yaml

from .data_types import BBox, DatasetStats, ImageSample
from .verifier import DataVerifier
from .deduplicator import ImageDeduplicator
from .augmentor import YOLOAugmentor
from .resizer import ImageResizer
from .reporter import StatisticsReporter

logger = logging.getLogger("DatasetPreprocessor")


class YOLODatasetPreprocessor:
    """Lớp điều phối toàn bộ quy trình đọc, làm sạch, tăng cường dữ liệu và ghi kết quả."""

    def __init__(
        self,
        data_dir: Path,
        output_dir: Path,
        target_class: str = "over_flow",
        aug_factor: int = 3,
        img_size: int = 640,
        letterbox: bool = True,
        dedup: bool = False,
        min_visibility: float = 0.3,
    ):
        self.data_dir = data_dir.resolve()
        self.output_dir = output_dir.resolve()
        self.target_class_name = target_class
        self.aug_factor = aug_factor
        self.img_size = img_size
        self.letterbox = letterbox
        self.dedup = dedup
        self.min_visibility = min_visibility

        self.yaml_path = self.data_dir / "data.yaml"
        self.class_names: Dict[int, str] = {}
        self.target_class_id: Optional[int] = None

        self._load_yaml_config()
        self.augmentor = YOLOAugmentor(min_visibility=self.min_visibility)

    def _load_yaml_config(self):
        """Đọc file data.yaml để lấy danh sách tên lớp và xác định ID lớp cần oversampling."""
        if not self.yaml_path.exists():
            raise FileNotFoundError(f"Không tìm thấy data.yaml tại {self.yaml_path}")

        with open(self.yaml_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)

        raw_names = yaml_data.get("names", [])
        if isinstance(raw_names, list):
            self.class_names = {idx: name for idx, name in enumerate(raw_names)}
        elif isinstance(raw_names, dict):
            self.class_names = {int(k): v for k, v in raw_names.items()}

        # Tìm ID của lớp cần tăng cường dữ liệu
        for cid, name in self.class_names.items():
            if name.lower() == self.target_class_name.lower():
                self.target_class_id = cid
                break

        if self.target_class_id is None:
            raise ValueError(f"Không tìm thấy lớp '{self.target_class_name}' trong data.yaml: {self.class_names}")

        logger.info(f"Đã tải cấu hình dataset. Các lớp: {self.class_names}. Lớp mục tiêu oversampling: '{self.target_class_name}' (ID={self.target_class_id})")

    def run(self):
        """Thực thi pipeline tiền xử lý end-to-end."""
        logger.info(f"Bắt đầu tiền xử lý dữ liệu từ '{self.data_dir}' tới '{self.output_dir}'")

        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)

        before_stats, after_stats = [], []
        splits = ["train", "valid", "test"]

        for split in splits:
            split_dir = self.data_dir / split
            if not split_dir.exists():
                continue

            out_img_dir = self.output_dir / split / "images"
            out_lbl_dir = self.output_dir / split / "labels"
            out_img_dir.mkdir(parents=True, exist_ok=True)
            out_lbl_dir.mkdir(parents=True, exist_ok=True)

            # 1. Xác minh dữ liệu
            samples = DataVerifier.verify_and_load_split(split_dir)
            before_stats.append(StatisticsReporter.calculate_stats(split, samples, self.class_names))

            # 2. Khử trùng lặp ảnh (nếu bật tùy chọn)
            if self.dedup and split == "train":
                samples = ImageDeduplicator.filter_duplicates(samples)

            # 3. Tiến hành Resize & Offline Augmentation
            processed_samples: List[ImageSample] = []
            for sample in tqdm(samples, desc=f"Đang xử lý tập {split}"):
                if sample.image is None:
                    continue

                # Resize / Letterbox ảnh chính
                resized_img, resized_boxes = ImageResizer.process(
                    sample.image, sample.bboxes, target_size=self.img_size, letterbox=self.letterbox
                )

                out_img_path = out_img_dir / f"{sample.image_path.stem}_proc.jpg"
                out_lbl_path = out_lbl_dir / f"{sample.image_path.stem}_proc.txt"
                self._save_sample(out_img_path, out_lbl_path, resized_img, resized_boxes)
                processed_samples.append(ImageSample(out_img_path, out_lbl_path, resized_boxes))

                # 4. Tăng cường dữ liệu offline tập trung riêng cho ảnh chứa lớp over_flow (chỉ áp dụng tập train)
                has_target = any(b.class_id == self.target_class_id for b in sample.bboxes)
                if split == "train" and has_target and self.aug_factor > 1:
                    aug_results = self.augmentor.augment(
                        image=sample.image, bboxes=sample.bboxes, num_augments=self.aug_factor - 1
                    )
                    for idx, (aug_img, aug_boxes) in enumerate(aug_results, start=1):
                        aug_img_proc, aug_boxes_proc = ImageResizer.process(
                            aug_img, aug_boxes, target_size=self.img_size, letterbox=self.letterbox
                        )
                        aug_img_path = out_img_dir / f"{sample.image_path.stem}_aug{idx}.jpg"
                        aug_lbl_path = out_lbl_dir / f"{sample.image_path.stem}_aug{idx}.txt"
                        self._save_sample(aug_img_path, aug_lbl_path, aug_img_proc, aug_boxes_proc)
                        processed_samples.append(ImageSample(aug_img_path, aug_lbl_path, aug_boxes_proc))

            after_stats.append(StatisticsReporter.calculate_stats(split, processed_samples, self.class_names))

        # Lưu file data.yaml mới và in bảng thống kê
        self._save_output_yaml()
        StatisticsReporter.print_comparison_table(before_stats, after_stats, self.class_names)
        logger.info(f"Hoàn thành tiền xử lý! Dữ liệu đã lưu tại: '{self.output_dir}'")

    @staticmethod
    def _save_sample(img_path: Path, lbl_path: Path, image: cv2.Mat, bboxes: List[BBox]):
        """Lưu file ảnh và file nhãn dạng TXT chuẩn YOLO."""
        cv2.imwrite(str(img_path), image)
        with open(lbl_path, "w", encoding="utf-8") as f:
            for b in bboxes:
                f.write(b.to_yolo_line() + "\n")

    def _save_output_yaml(self):
        """Tạo file data.yaml mới trong thư mục output."""
        yaml_content = {
            "path": str(self.output_dir),
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
            "nc": len(self.class_names),
            "names": [self.class_names[i] for i in sorted(self.class_names.keys())],
        }
        with open(self.output_dir / "data.yaml", "w", encoding="utf-8") as f:
            yaml.dump(yaml_content, f, sort_keys=False, default_flow_style=False)
