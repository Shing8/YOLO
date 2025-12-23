# final_train.py 从头训练版本
import os
import multiprocessing

# 1. 强制禁用多进程+适配Windows
multiprocessing.set_start_method('spawn', force=True)
os.environ["YOLO_WORKERS"] = "0"          # 全局workers=0
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 指定GPU
os.environ["PYTHONWARNINGS"] = "ignore"   # 忽略警告
os.environ["TORCH_USE_CUDA_DSA"] = "0"    # 禁用CUDA调试，减少内存占用

# 2. 导入YOLO并训练
from ultralytics import YOLO

# 加载官方预训练权重（从头训练）
model = YOLO('yolov8s.pt')

# 训练参数（去掉resume=True，从头训练）
results = model.train(
    data='data/dataset.yaml',  # 数据集相对路径
    epochs=50,                 # 总轮次
    batch=1,                   # 极致降低显存占用
    imgsz=640,                 # 图片尺寸
    device='cuda',             # 强制用GPU
    workers=0,                 # 单进程加载数据
    project='food_processing_train',
    name='train_s',
    exist_ok=True,
    patience=10,
    verbose=True
)