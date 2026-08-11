#!/usr/bin/env python3
"""
preprocess_dataset.py

Script dòng lệnh tự động tiền xử lý dữ liệu, kiểm tra tính hợp lệ, khử trùng lặp,
tăng cường dữ liệu (offline augmentation) để cân bằng lớp nhãn 'over_flow'
và chuẩn hóa kích thước cho bài toán phát hiện vật thể (YOLOv8/v11, RF-DETR).

Ví dụ chạy script:
    python preprocess_dataset.py --data_dir C:\\project\\kitchen_safety\\data --output_dir C:\\project\\kitchen_safety\\dataset_processed --target_class over_flow --aug_factor 3 --img_size 640
"""

import argparse
import logging
from pathlib import Path
import sys

from preprocessing_data import YOLODatasetPreprocessor


def setup_logging(verbose: bool = False):
    """Cấu hình định dạng log đầu ra trực quan hỗ trợ UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    log_level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )




def main():
    parser = argparse.ArgumentParser(
        description="Tự động tiền xử lý và tăng cường dữ liệu YOLO Kitchen Safety"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=r"C:\project\kitchen_safety\data",
        help="Đường dẫn tới thư mục dataset gốc từ Roboflow",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"C:\project\kitchen_safety\dataset_processed",
        help="Đường dẫn tới thư mục kết quả sau khi xử lý",
    )
    parser.add_argument(
        "--target_class",
        type=str,
        default="over_flow",
        help="Tên lớp nhãn cần oversampling (mặc định: over_flow)",
    )
    parser.add_argument(
        "--aug_factor",
        type=int,
        default=3,
        help="Hệ số nhân bản dữ liệu augmentation cho lớp mục tiêu",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=640,
        help="Kích thước độ phân giải ảnh vuông mục tiêu (mặc định: 640)",
    )
    parser.add_argument(
        "--letterbox",
        action="store_true",
        default=True,
        help="Sử dụng Letterbox padding giữ nguyên tỷ lệ khung hình ảnh",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        default=False,
        help="Bật tính năng lọc ảnh trùng lặp bằng Perceptual Hashing",
    )
    parser.add_argument(
        "--min_visibility",
        type=float,
        default=0.3,
        help="Tỷ lệ hiển thị Bounding Box tối thiểu sau khi biến đổi",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Hiển thị log chi tiết ở mức DEBUG",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    # Khởi tạo và chạy pipeline tiền xử lý
    preprocessor = YOLODatasetPreprocessor(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        target_class=args.target_class,
        aug_factor=args.aug_factor,
        img_size=args.img_size,
        letterbox=args.letterbox,
        dedup=args.dedup,
        min_visibility=args.min_visibility,
    )
    preprocessor.run()


if __name__ == "__main__":
    main()
