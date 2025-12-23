from flask import Flask, request, render_template, jsonify, send_from_directory
from ultralytics import YOLO
import cv2
import os
import uuid
import numpy as np
import torch  # 新增：导入torch处理CUDA张量

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = "application/json;charset=utf-8"

# 核心配置（和本地测试完全对齐）
MODEL_PATH = 'food_processing_train/train_s/weights/best.pt'
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
DETECT_CONF = 0.25  # 和本地测试一致
DETECT_IMGSZ = 640
CLS_MAP = {0: 'nohat', 1: 'hat'}  # 替换为你的实际类别

# 创建文件夹
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# 加载模型（强制使用CPU，避免CUDA张量问题）
model = YOLO(MODEL_PATH)
model.to('cpu')  # 关键：强制模型在CPU上运行，避免CUDA张量错误
print(f"✅ 模型加载成功，类别：{model.names}")
print(f"✅ 模型运行设备：CPU（避免CUDA张量转换错误）")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def detect_image(image_path, output_path):
    try:
        # 1. 推理
        results = model(
            source=image_path,
            imgsz=DETECT_IMGSZ,
            conf=DETECT_CONF,
            save=False,
            device='cpu'
        )
        result = results[0]
        img_original = cv2.imread(image_path)
        h_original, w_original, _ = img_original.shape

        # 2. 处理检测框
        boxes_original = []
        if result.boxes is not None:
            for box in result.boxes:
                xywhn = box.xywhn[0].cpu().numpy() if box.xywhn.device.type == 'cuda' else box.xywhn[0].numpy()
                x1, y1, w, h = xywhn * np.array([w_original, h_original, w_original, h_original])
                x1, y1 = x1 - (w / 2), y1 - (h / 2)
                x2, y2 = x1 + w, y1 + h
                cls_id = int(box.cls[0].cpu().numpy() if box.cls.device.type == 'cuda' else box.cls[0].numpy())
                conf = round(float(box.conf[0].cpu().numpy() if box.conf.device.type == 'cuda' else box.conf[0].numpy()), 2)

                boxes_original.append({
                    "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                    "cls": cls_id, "conf": conf, "cls_name": CLS_MAP.get(cls_id, f"类别{cls_id}")
                })

        # 3. 在原始图片上绘制检测框（和本地测试完全一致）
        #for box in boxes_original:
        #    # 绿色框，加粗显示（和本地测试效果一致）
        #    cv2.rectangle(img_original, (box["x1"], box["y1"]), (box["x2"], box["y2"]), (0, 255, 0), 2)
            # 类别标签（避免遮挡）
        #    label = f"{box['cls_name']} {box['conf']}"
        #    cv2.putText(img_original, label, (box["x1"], box["y1"] - 10),
        #                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 4. 保存检测结果图片
        cv2.imwrite(output_path, img_original)

        return boxes_original, "检测成功"
    except Exception as e:
        print(f"❌ 检测出错：{str(e)}")
        return [], f"检测失败：{str(e)}"


# 前端页面路由（保证页面能正常显示）
@app.route('/')
def index():
    return render_template('index.html')


# 检测接口（修复500错误，返回正确结果）
@app.route('/api/detect', methods=['POST'])
def api_detect():
    try:
        if 'file' not in request.files:
            return jsonify({"code": 400, "msg": "请上传图片文件"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"code": 400, "msg": "文件名为空"}), 400

        if not allowed_file(file.filename):
            return jsonify({"code": 400, "msg": "仅支持png/jpg/jpeg格式"}), 400

        # 生成唯一文件名，避免冲突
        file_ext = file.filename.rsplit('.', 1)[1].lower()
        file_name = f"{uuid.uuid4()}.{file_ext}"
        upload_path = os.path.join(UPLOAD_FOLDER, file_name)
        result_path = os.path.join(RESULT_FOLDER, file_name)

        # 保存上传的图片
        file.save(upload_path)

        # 调用检测函数（修复后无CUDA错误）
        boxes, msg = detect_image(upload_path, result_path)

        # 返回结果（保证前端能接收到）
        return jsonify({
            "code": 200 if boxes else 500,
            "msg": msg,
            "data": {
                "result_url": f"/static/results/{file_name}",  # 检测后图片URL
                "boxes": boxes,  # 检测框坐标
                "target_count": len(boxes),  # 目标数量
                "original_image_path": upload_path
            }
        })
    except Exception as e:
        print(f"❌ 接口出错：{str(e)}")
        return jsonify({"code": 500, "msg": f"服务器错误：{str(e)}"}), 500


# 静态文件访问（保证检测后图片能显示）
@app.route('/static/results/<filename>')
def get_result(filename):
    return send_from_directory(RESULT_FOLDER, filename)


if __name__ == '__main__':
    # 关闭debug模式避免重复加载模型，保证页面稳定
    app.run(debug=False, host='0.0.0.0', port=5000)