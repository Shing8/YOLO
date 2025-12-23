import os
import subprocess
import sys

def check_requirements():
    """检查必要的包是否已安装"""
    try:
        import ultralytics
        import torch
        print("✓ 必要的包已安装")
        return True
    except ImportError as e:
        print(f"✗ 缺少必要的包: {e}")
        print("请运行: pip install ultralytics torch torchvision")
        return False

def main():
    print("=== 食品加工异常行为检测模型训练测试 ===\n")

    # 检查环境
    if not check_requirements():
        return

    # 获取数据集路径 - 修复默认路径
    data_yaml = input("请输入dataset.yaml文件的路径 (直接回车使用默认路径 'data/dataset.yaml'): ").strip()
    if not data_yaml:
        data_yaml = "data/dataset.yaml"  # 修改这里！

    if not os.path.exists(data_yaml):
        print(f"错误: {data_yaml} 不存在")
        print("请确保数据已按照YOLO格式组织好")
        return

    # 选择操作
    print("\n请选择操作:")
    print("1. 快速训练 (YOLOv8n, 50轮)")
    print("2. 完整训练 (YOLOv8s, 100轮)")
    print("3. 测试现有模型")
    print("4. 训练并测试")

    choice = input("请输入选择 (1-4): ").strip()

    if choice == "1":
        # 快速训练
        print("\n开始快速训练...")
        cmd = f"python train_model.py --data {data_yaml} --model n --epochs 50 --batch 8"
        subprocess.run(cmd.split())

    elif choice == "2":
        # 完整训练
        print("\n开始完整训练...")
        cmd = f"python train_model.py --data {data_yaml} --model s --epochs 100 --batch 16"
        subprocess.run(cmd.split())

    elif choice == "3":
        # 测试现有模型
        model_path = input("请输入模型路径 (.pt文件): ").strip()
        if not model_path or not os.path.exists(model_path):
            print("模型文件不存在")
            return

        # 测试选项
        test_image = input("测试单张图片路径 (直接回车跳过): ").strip()
        test_folder = input("测试图片文件夹路径 (直接回车跳过): ").strip()

        cmd = f"python test_model.py --model {model_path}"
        if test_image:
            cmd += f" --image {test_image}"
        if test_folder:
            cmd += f" --folder {test_folder}"
        if os.path.exists(data_yaml):
            cmd += f" --data {data_yaml}"

        subprocess.run(cmd.split())

    elif choice == "4":
        # 训练并测试
        print("\n开始训练并测试...")

        # 先训练
        model_size = input("选择模型大小 (n/s/m/l/x, 默认n): ").strip() or "n"
        epochs = input("训练轮数 (默认50): ").strip() or "50"

        cmd_train = f"python train_model.py --data {data_yaml} --model {model_size} --epochs {epochs}"
        result = subprocess.run(cmd_train.split())

        if result.returncode == 0:
            # 训练成功，进行测试
            model_path = f"food_processing_train/train_{model_size}/weights/best.pt"
            if os.path.exists(model_path):
                print(f"\n训练完成，开始测试模型: {model_path}")

                cmd_test = f"python test_model.py --model {model_path} --data {data_yaml}"
                subprocess.run(cmd_test.split())
            else:
                print("错误: 找不到训练好的模型文件")
        else:
            print("训练过程出现错误")

    else:
        print("无效的选择")

if __name__ == "__main__":
    main()  # 移除重复的 main() 调用
