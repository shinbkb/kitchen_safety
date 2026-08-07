import os
import glob
import cv2
import numpy as np
import random

# 1. Cấu hình thư mục đầu ra và định dạng tìm kiếm
output_dir = './dataset_pot_fire'
os.makedirs(output_dir, exist_ok=True)

# Lấy tất cả các file pot_fire*.mp4
video_files = sorted(glob.glob('pot_fire*.mp4'))

if not video_files:
    print("Lỗi: Không tìm thấy bất kỳ file video 'pot_fire*.mp4' nào trong thư mục!")
    exit(1)

print(f"Tìm thấy {len(video_files)} video pot_fire: {video_files}")

def apply_augmentations(image):
    """Áp dụng ngẫu nhiên các phương pháp augmentation:
    - Làm mờ (Blur)
    - Tăng/giảm sáng và tương phản (Brightness & Contrast)
    - Thêm nhiễu (Gaussian Noise)
    - Zoom / Cắt xới & Resize
    - Lật ngang (Horizontal Flip)
    """
    aug = image.copy()
    h, w = aug.shape[:2]
    
    # 1. Tăng / giảm độ sáng và độ tương phản
    if random.random() > 0.3:
        alpha = random.uniform(0.75, 1.35)  # Contrast
        beta = random.randint(-35, 35)      # Brightness
        aug = cv2.convertScaleAbs(aug, alpha=alpha, beta=beta)

    # 2. Làm mờ (Blur)
    if random.random() > 0.4:
        blur_type = random.choice(['gaussian', 'median'])
        ksize = random.choice([3, 5, 7])
        if blur_type == 'gaussian':
            aug = cv2.GaussianBlur(aug, (ksize, ksize), 0)
        else:
            aug = cv2.medianBlur(aug, ksize)

    # 3. Thêm nhiễu Gaussian (Noise)
    if random.random() > 0.5:
        sigma = random.uniform(5, 20)
        gauss = np.random.normal(0, sigma, (h, w, 3)).astype('float32')
        noisy = aug.astype('float32') + gauss
        aug = np.clip(noisy, 0, 255).astype('uint8')

    # 4. Zoom nhẹ (Crop trung tâm & Resize lại kích thước cũ)
    if random.random() > 0.4:
        zoom_factor = random.uniform(1.05, 1.25)
        crop_h, crop_w = int(h / zoom_factor), int(w / zoom_factor)
        start_y = random.randint(0, h - crop_h)
        start_x = random.randint(0, w - crop_w)
        cropped = aug[start_y:start_y + crop_h, start_x:start_x + crop_w]
        aug = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    # 5. Lật ngang (Horizontal Flip)
    if random.random() > 0.5:
        aug = cv2.flip(aug, 1)

    return aug

all_processed_frames = []

# 2. Duyệt qua từng video để trích xuất và biến đổi ảnh
for v_path in video_files:
    cap = cv2.VideoCapture(v_path)
    if not cap.isOpened():
        print(f"Bỏ qua file không mở được: {v_path}")
        continue
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    
    # Mặc định lấy ~2 khung hình mỗi giây
    frame_step = max(1, int(fps / 2))
    
    count = 0
    vid_frames_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if count % frame_step == 0:
            # 1. Lưu frame gốc
            all_processed_frames.append(frame)
            
            # 2. Tạo 1 frame augmented từ frame gốc
            aug_frame = apply_augmentations(frame)
            all_processed_frames.append(aug_frame)
            
            vid_frames_count += 2
            
        count += 1
        
    cap.release()
    print(f"Đã xử lý {v_path}: lấy được {vid_frames_count} ảnh (gốc + augmented)")

# 3. Tạo thêm 100 ảnh augmented ngẫu nhiên từ danh sách các frame gốc
original_only = [all_processed_frames[i] for i in range(0, len(all_processed_frames), 2)]
extra_count = 100
print(f"\nĐang tạo thêm {extra_count} ảnh augmented ngẫu nhiên...")
for _ in range(extra_count):
    base_frame = random.choice(original_only)
    extra_aug = apply_augmentations(base_frame)
    all_processed_frames.append(extra_aug)

# 4. Xáo trộn ngẫu nhiên tất cả các ảnh thu được
print(f"\nTổng cộng thu được {len(all_processed_frames)} ảnh. Đang xáo trộn (shuffle)...")
random.shuffle(all_processed_frames)

# 5. Lưu ảnh vào thư mục dataset_pot_fire
print(f"Đang lưu ảnh vào thư mục '{output_dir}'...")
for idx, frame in enumerate(all_processed_frames):
    out_path = os.path.join(output_dir, f"pot_fire_{idx}.jpg")
    cv2.imwrite(out_path, frame)

print(f"\nHOÀN THÀNH! Đã lưu tổng cộng {len(all_processed_frames)} ảnh vào '{output_dir}'.")
