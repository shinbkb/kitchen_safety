import os
import cv2
import random

video_path = 'fire_only.mp4'
output_dir = './dataset_fireonly'
os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Lỗi: Không thể mở file video '{video_path}'. Kiểm tra lại đường dẫn!")
    exit(1)

count = 0
frame_rate = 15 # Lấy 1 frame mỗi 15 frames
frames = []

# 1. Đọc video và gom các khung hình thỏa điều kiện vào danh sách
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    if count % frame_rate == 0:
        frames.append(frame)
    count += 1

cap.release()

# 2. Xáo trộn danh sách khung hình ngẫu nhiên (shuffle)
random.shuffle(frames)

# 3. Lưu ảnh đã xáo trộn với tên crop_0.jpg, crop_1.jpg,...
for idx, frame in enumerate(frames):
    output_path = os.path.join(output_dir, f"crop_{idx}.jpg")
    cv2.imwrite(output_path, frame)

print(f"Đã hoàn thành! Đã xáo trộn và lưu {len(frames)} frames vào '{output_dir}'.")