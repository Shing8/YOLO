import os
import shutil
from sklearn.model_selection import train_test_split
import glob


def organize_yolo_data(source_dir, target_dir="data", train_ratio=0.8, val_ratio=0.2):
    """
    将原始数据整理为 YOLO 格式
    """
    # 创建目标目录结构
    dirs = ['images/train', 'images/val', 'labels/train', 'labels/val']
    for dir_name in dirs:
        os.makedirs(os.path.join(target_dir, dir_name), exist_ok=True)

    # 查找所有图片和标注文件
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_files.extend(glob.glob(os.path.join(source_dir, ext)))

    print(f"找到 {len(image_files)} 张图片")

    # 划分训练集和验证集
    train_files, val_files = train_test_split(
        image_files, train_size=train_ratio, test_size=val_ratio, random_state=42
    )

    # 复制文件
    copied_count = 0
    for file_list, split_name in [(train_files, 'train'), (val_files, 'val')]:
        for image_path in file_list:
            # 获取文件名（不含扩展名）
            base_name = os.path.splitext(os.path.basename(image_path))[0]

            # 复制图片
            dest_image_path = os.path.join(target_dir, 'images', split_name, os.path.basename(image_path))
            shutil.copy2(image_path, dest_image_path)

            # 查找并复制对应的标注文件
            label_extensions = ['.txt']
            label_copied = False

            for ext in label_extensions:
                source_label_path = os.path.join(source_dir, base_name + ext)
                if os.path.exists(source_label_path):
                    dest_label_path = os.path.join(target_dir, 'labels', split_name, base_name + ext)
                    shutil.copy2(source_label_path, dest_label_path)
                    label_copied = True
                    break

            if not label_copied:
                print(f"警告: 找不到 {base_name} 的标注文件")

            copied_count += 1

    print(f"整理完成! 共处理 {copied_count} 个文件")
    print(f"训练集: {len(train_files)} 张图片")
    print(f"验证集: {len(val_files)} 张图片")


if __name__ == "__main__":
    # 请修改为您的原始数据目录
    SOURCE_DIR = r"E:\YOLO已标注数据集和txt"
    TARGET_DIR = "data"

    organize_yolo_data(SOURCE_DIR, TARGET_DIR)

    # 自动创建 dataset.yaml
    from auto_create_yaml import auto_create_dataset_yaml

    auto_create_dataset_yaml(TARGET_DIR)
