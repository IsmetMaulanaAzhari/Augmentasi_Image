import os
import cv2
import imgaug.augmenters as iaa
import matplotlib.pyplot as plt
import math

folder_path = r"C:\Kuliah\Semester 6\Pembelajaran Mesin\train\cats"

base_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(base_dir, "hasil_augmentasi")
os.makedirs(output_dir, exist_ok=True)

allowed_ext = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
all_files = sorted(os.listdir(folder_path))
image_files = [f for f in all_files if f.lower().endswith(allowed_ext)]

if not image_files:
    raise FileNotFoundError(f"Tidak ada file gambar di folder: {folder_path}")

num_original_images = min(50, len(image_files))
selected_files = image_files[:num_original_images]

print(f"Menemukan {len(image_files)} gambar. Memproses {num_original_images} gambar pertama...")
print(f"Hasil augmentasi akan disimpan di: {output_dir}")

images_original = []
for file_name in selected_files:
    image_path = os.path.join(folder_path, file_name)
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        print(f"Gagal membaca file, dilewati: {image_path}")
        continue
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)  
    images_original.append((file_name, image_rgb))

if not images_original:
    raise RuntimeError("Semua file gagal dibaca oleh OpenCV.")

augmenter = iaa.Sequential([
    iaa.Fliplr(0.5),
    iaa.Affine(
        rotate=(-25, 25), 
        scale={"x": (0.8, 1.2), "y": (0.8, 1.2)}
    ),
    iaa.Multiply((0.7, 1.3)), 
    iaa.Sometimes(0.3, iaa.AdditiveGaussianNoise(scale=(0, 0.05*255)))
], random_order=True)

aug_per_image = 1

images_to_show = []

for idx, (file_name, image) in enumerate(images_original, start=1):
    images_aug = augmenter(images=[image] * aug_per_image)

    aug_image = images_aug[0]
    images_to_show.append((file_name, aug_image))

    name_wo_ext, ext = os.path.splitext(file_name)
    output_name = f"{name_wo_ext}_aug{ext if ext else '.jpg'}"
    output_path = os.path.join(output_dir, output_name)
    saved = cv2.imwrite(output_path, cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))
    if not saved:
        print(f"Gagal menyimpan: {output_path}")

total_show = len(images_to_show)
if total_show == 0:
    raise RuntimeError("Tidak ada gambar augmentasi untuk ditampilkan.")

cols = 10
rows = math.ceil(total_show / cols)
fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.3 * rows))

if hasattr(axes, "ravel"):
    axes = axes.ravel()
else:
    axes = [axes]

for i, (file_name, aug_img) in enumerate(images_to_show):
    axes[i].imshow(aug_img)
    axes[i].set_title(f"{i + 1}: {file_name}", fontsize=8)
    axes[i].axis('off')

for j in range(total_show, len(axes)):
    axes[j].axis('off')

plt.tight_layout()
plt.show()

print(f"Selesai: {total_show} gambar sudah diaugmentasi dan disimpan ke folder output.")