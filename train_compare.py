#!/usr/bin/env python3
"""
train_compare.py

Script so sánh thử nghiệm A/B (A/B Benchmark Training):
- Mô hình A: Huấn luyện trên Dataset Gốc (data/data.yaml)
- Mô hình B: Huấn luyện trên Dataset Đã Tiền Xử Lý (dataset_processed/data.yaml)

Đánh giá sự cải thiện của chỉ số Recall và mAP@50 cho lớp 'over_flow' (Tràn nồi).

Cách sử dụng:
    python train_compare.py --epochs 30 --img_size 640
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import pandas as pd


def train_and_eval(data_yaml: Path, project_name: str, epochs: int, img_size: int):
    """Huấn luyện mô hình YOLOv8n và trả về các chỉ số đánh giá."""
    print(f"\n==================================================")
    print(f"BẮT ĐẦU HUẤN LUYỆN: {project_name}")
    print(f"Config: {data_yaml}")
    print(f"==================================================\n")

    model = YOLO("yolov8n.pt")  # Sử dụng mô hình YOLOv8 Nano nhẹ cho chạy thử

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=img_size,
        batch=16,
        project="runs_compare",
        name=project_name,
        exist_ok=True,
        verbose=False,
    )

    # Đánh giá trên tập validation / test
    val_results = model.val(data=str(data_yaml), imgsz=img_size)

    # Lấy thông số cho lớp over_flow (Index 1)
    class_names = val_results.names
    overflow_idx = None
    for idx, name in class_names.items():
        if name.lower() == "over_flow":
            overflow_idx = idx
            break

    # Tính toán chỉ số tổng thể & chi tiết từng lớp
    metrics = {
        "mAP50_all": float(val_results.box.map50),
        "mAP50_95_all": float(val_results.box.map),
        "Precision_all": float(val_results.box.mp),
        "Recall_all": float(val_results.box.mr),
    }

    if overflow_idx is not None and len(val_results.box.p) > overflow_idx:
        metrics["over_flow_Precision"] = float(val_results.box.p[overflow_idx])
        metrics["over_flow_Recall"] = float(val_results.box.r[overflow_idx])
        metrics["over_flow_mAP50"] = float(val_results.box.map50s[overflow_idx])
    else:
        metrics["over_flow_Precision"] = 0.0
        metrics["over_flow_Recall"] = 0.0
        metrics["over_flow_mAP50"] = 0.0

    return metrics


def main():
    parser = argparse.ArgumentParser(description="A/B Testing Dataset Preprocessing Performance")
    parser.add_argument("--epochs", type=int, default=30, help="Số epochs huấn luyện thử nghiệm")
    parser.add_argument("--img_size", type=int, default=640, help="Kích thước ảnh huấn luyện")
    args = parser.parse_args()

    raw_yaml = Path("data/data.yaml").resolve()
    proc_yaml = Path("dataset_processed/data.yaml").resolve()

    if not raw_yaml.exists() or not proc_yaml.exists():
        print("Lỗi: Không tìm thấy file data.yaml của tập gốc hoặc tập đã xử lý.")
        return

    # 1. Huấn luyện Baseline trên Dataset Gốc
    metrics_raw = train_and_eval(raw_yaml, "model_A_RAW", epochs=args.epochs, img_size=args.img_size)

    # 2. Huấn luyện trên Dataset Đã Tiền Xử Lý & Oversampling
    metrics_proc = train_and_eval(proc_yaml, "model_B_PROCESSED", epochs=args.epochs, img_size=args.img_size)

    # 3. Tổng hợp bảng so sánh kết quả
    df = pd.DataFrame([metrics_raw, metrics_proc], index=["Mô hình A (Dataset Gốc)", "Mô hình B (Đã Tiền Xử Lý)"])

    print("\n" + "=" * 70)
    print("BẢNG SO SÁNH KẾT QUẢ A/B TESTING (BEFORE vs AFTER PREPROCESSING)")
    print("=" * 70)
    print(df[["over_flow_Recall", "over_flow_mAP50", "over_flow_Precision", "mAP50_all"]].to_string())
    print("=" * 70)

    # Đánh giá mức độ cải thiện
    recall_diff = (metrics_proc["over_flow_Recall"] - metrics_raw["over_flow_Recall"]) * 100
    map_diff = (metrics_proc["over_flow_mAP50"] - metrics_raw["over_flow_mAP50"]) * 100

    print(f"\n[KẾT LUẬN MLOPS]:")
    print(f"- Recall lớp 'over_flow' thay đổi: {recall_diff:+.2f}%")
    print(f"- mAP@50 lớp 'over_flow' thay đổi: {map_diff:+.2f}%")

    if recall_diff > 0:
        print("=> XÁC NHẬN: Việc tiền xử lý và oversampling đã giúp mô hình giảm False Negatives (bớt bỏ sót nhãn tràn nồi)!")
    else:
        print("=> GỢI Ý: Hãy tăng hệ số --aug_factor (ví dụ từ 3 lên 8 hoặc 10) để cải thiện hơn nữa.")


if __name__ == "__main__":
    main()
