import os
import yaml
from pathlib import Path


def auto_create_dataset_yaml(data_root="data"):
    """
    自动检测数据目录结构并创建 dataset.yaml
    """
    data_path = Path(data_root)

    if not data_path.exists():
        print(f"错误: 数据目录不存在 - {data_path}")
        return None

    # 检查目录结构
    train_images_dir = data_path / "images" / "train"
    val_images_dir = data_path / "images" / "val"
    train_labels_dir = data_path / "labels" / "train"
    val_labels_dir = data_path / "labels" / "val"

    # 验证必要的目录是否存在
    required_dirs = [train_images_dir, val_images_dir]
    missing_dirs = [str(d) for d in required_dirs if not d.exists()]

    if missing_dirs:
        print("错误: 以下必要目录不存在:")
        for dir_path in missing_dirs:
            print(f"  - {dir_path}")
        print("\n请确保数据按以下结构组织:")
        print("data/")
        print("├── images/")
        print("│   ├── train/")
        print("│   └── val/")
        print("└── labels/")
        print("    ├── train/")
        print("    └── val/")
        return None

    # 自动检测类别
    classes = auto_detect_classes(train_labels_dir)
    if not classes:
        print("警告: 无法自动检测类别，使用默认类别")
        classes = {
            0: 'hat',
            1: 'nohat'
        }

    # 统计数据量
    train_images = len(list(train_images_dir.glob("*.jpg"))) + len(list(train_images_dir.glob("*.png")))
    val_images = len(list(val_images_dir.glob("*.jpg"))) + len(list(val_images_dir.glob("*.png")))
    train_labels = len(list(train_labels_dir.glob("*.txt")))
    val_labels = len(list(val_labels_dir.glob("*.txt")))

    print("=== 数据统计 ===")
    print(f"训练集图片: {train_images} 张")
    print(f"训练集标注: {train_labels} 个")
    print(f"验证集图片: {val_images} 张")
    print(f"验证集标注: {val_labels} 个")
    print(f"类别数量: {len(classes)}")
    print(f"类别: {classes}")

    # 创建 YAML 内容
    yaml_content = {
        'path': str(data_path.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(classes),
        'names': classes
    }

    # 写入文件
    yaml_path = data_path / "dataset.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(yaml_content, f, default_flow_style=False, allow_unicode=True)

    print(f"\n✓ dataset.yaml 已创建: {yaml_path}")
    return yaml_path


def auto_detect_classes(labels_dir):
    """
    从标注文件自动检测类别
    """
    classes = {}

    for label_file in labels_dir.glob("*.txt"):
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 1:
                        class_id = int(parts[0])
                        if class_id not in classes:
                            # 暂时使用数字作为类别名，您需要手动修改为有意义的名称
                            classes[class_id] = f'class_{class_id}'
        except Exception as e:
            print(f"警告: 读取标注文件 {label_file} 时出错: {e}")

    # 按类别ID排序
    sorted_classes = {k: classes[k] for k in sorted(classes.keys())}
    return sorted_classes


if __name__ == "__main__":
    yaml_path = auto_create_dataset_yaml("data")

    if yaml_path:
        print("\n下一步:")
        print("1. 检查自动生成的类别名称是否正确")
        print("2. 如果需要，手动编辑 dataset.yaml 文件修改类别名称")
        print("3. 运行: python train_model.py --data dataset.yaml")
    else:
        print("\n请先按照正确的目录结构组织数据")
