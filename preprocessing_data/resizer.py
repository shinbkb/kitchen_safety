"""
Mô-đun chuẩn hóa kích thước ảnh và điều chỉnh tọa độ Bounding Box YOLO.
"""

from typing import List, Tuple
import cv2
import numpy as np

from .data_types import BBox


class ImageResizer:
    """Mô-đun thay đổi kích thước ảnh (Direct Resize hoặc Letterbox Padding)."""

    @staticmethod
    def process(
        image: np.ndarray, bboxes: List[BBox], target_size: int = 640, letterbox: bool = True
    ) -> Tuple[np.ndarray, List[BBox]]:
        """
        Resize hoặc thêm padding letterbox cho ảnh và cập nhật tọa độ chuẩn hóa YOLO.

        Args:
            image: Ảnh đầu vào BGR.
            bboxes: Danh sách Bounding Box.
            target_size: Độ phân giải ảnh vuông mục tiêu.
            letterbox: Nếu True, giữ nguyên tỷ lệ khung hình và thêm lề đen/xám.

        Returns:
            Cặp (ảnh_đã_resize, danh_sách_bbox_đã_Cập_nhat).
        """
        h_orig, w_orig = image.shape[:2]

        if not letterbox:
            # Resize trực tiếp không giữ tỷ lệ (tọa độ chuẩn hóa YOLO 0-1 giữ nguyên)
            resized_img = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            return resized_img, [b.clamp() for b in bboxes]

        # Letterbox Padding giữ tỷ lệ khung hình
        scale = min(target_size / h_orig, target_size / w_orig)
        w_new, h_new = int(round(w_orig * scale)), int(round(h_orig * scale))
        resized_content = cv2.resize(image, (w_new, h_new), interpolation=cv2.INTER_LINEAR)

        pad_w, pad_h = (target_size - w_new) / 2.0, (target_size - h_new) / 2.0
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

        canvas = cv2.copyMakeBorder(
            resized_content, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        canvas = cv2.resize(canvas, (target_size, target_size))

        # Tính toán lại tọa độ BBox chuẩn hóa theo ảnh mới có padding
        updated_bboxes: List[BBox] = []
        for b in bboxes:
            px_c, py_c = b.x_center * w_orig, b.y_center * h_orig
            pw, ph = b.width * w_orig, b.height * h_orig

            px_c_new = px_c * scale + pad_w
            py_c_new = py_c * scale + pad_h
            pw_new, ph_new = pw * scale, ph * scale

            new_box = BBox(
                class_id=b.class_id,
                x_center=px_c_new / target_size,
                y_center=py_c_new / target_size,
                width=pw_new / target_size,
                height=ph_new / target_size,
            ).clamp()

            if new_box.is_valid():
                updated_bboxes.append(new_box)

        return canvas, updated_bboxes
