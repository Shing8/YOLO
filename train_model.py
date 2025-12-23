# 放在train_model.py第一行
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)  # 强制Windows单进程模式
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["YOLO_WORKERS"] = "0"  # 全局强制YOLO所有加载器workers=0
os.environ["PYTHONWARNINGS"] = "ignore"

import torch
from ultralytics import YOLO
import argparse


class FoodProcessingTrainer:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {self.device}")

    def train(self, data_yaml, model_size='n', epochs=50, imgsz=640, batch=16):
        """
        训练YOLO模型
        """
        # 加载预训练模型
        model_name = f'yolov8{model_size}.pt'
        print(f"加载预训练模型: {model_name}")
        model = YOLO(model_name)

        # 训练参数
        train_args = {
            'data': data_yaml,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch,
            'device': self.device,
            'workers': 0,  # 仅保留这一行，控制所有加载器的workers
            'patience': 10,
            'save': True,
            'exist_ok': True,
            'project': 'food_processing_train',
            'name': f'train_{model_size}',
            'verbose': True,
            'resume': 'food_processing_train/train_s/last.pt'
        }

        # 开始训练
        print("开始训练...")
        results = model.train(**train_args)

        # 保存最佳模型路径
        best_model_path = os.path.join('food_processing_train', f'train_{model_size}', 'weights', 'best.pt')

        return results, best_model_path


def main():
    parser = argparse.ArgumentParser(description='训练食品加工异常行为检测模型')
    parser.add_argument('--data', type=str, required=True, help='./datatest/dataset.yaml')
    parser.add_argument('--model', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'],
                        help='模型大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--imgsz', type=int, default=640, help='图像尺寸')
    parser.add_argument('--batch', type=int, default=16, help='批次大小')

    args = parser.parse_args()

    # 检查数据文件是否存在
    if not os.path.exists(args.data):
        print(f"错误: 数据文件 {args.data} 不存在")
        return

    trainer = FoodProcessingTrainer()
    results, model_path = trainer.train(
        data_yaml=args.data,
        model_size=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch
    )

    print(f"训练完成! 最佳模型保存在: {model_path}")


if __name__ == "__main__":
    main()
