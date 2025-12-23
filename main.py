import os
import cv2
import glob
import json
import numpy as np


##将labelme_json 标注转yolov5_txt
def convert(size, box):
    """
    convert [xmin, xmax, ymin, ymax] to [x_centre, y_centre, w, h]
    """
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)


class_names = ["nohat", "hat"]  # 使用时替换为自己的类别即可

# 标注文件路径，根据需要修改
json_dir = r"E:\YOLO已标注数据集和txt"
# 保存YOLO文件路径，根据需要修改
txt_dir = r"E:\YOLO已标注数据集和txt-yolo"
os.makedirs(txt_dir, exist_ok=True)

json_paths = glob.glob(json_dir + "/*.json")

for json_path in json_paths:
    with open(json_path, "r") as f:
        json_data = json.load(f)

    # 可以通过OpenCV或者直接读取JSON属性方法来完成文件的保存
    # img_path = os.path.join(json_dir, json_path.replace("json", "jpg"))
    # img = cv2.imread(img_path)
    # h, w = img.shape[:2]

    h = json_data["imageHeight"]
    w = json_data["imageWidth"]

    tag = os.path.basename(json_path)
    out_file = open(os.path.join(txt_dir, tag.replace("json", "txt")), "w")

    label_infos = json_data["shapes"]
    for label_info in label_infos:
        label = label_info["label"]
        label = label.replace(" ", "")
        label = label.lower()

        points = label_info["points"]

        if label not in class_names:
            print(f"警告：文件 {json_path} 中发现未知标签 {label}（原始标签：{label_info['label']}），已跳过")
            continue

        if len(points) >= 3:
            points = np.array(points)
            xmin, xmax = max(0, min(points[:, 0])), min(w, max(points[:, 0]))
            ymin, ymax = max(0, min(points[:, 1])), min(h, max(points[:, 1]))
        elif len(points) == 2:
            x1, y1 = points[0]
            x2, y2 = points[1]
            xmin, xmax = min(x1, x2), max(x1, x2)
            ymin, ymax = min(y1, y2), max(y1, y2)
        else:
            continue

        bbox = [xmin, xmax, ymin, ymax]
        bbox_ = convert((w, h), bbox)
        cls_id = class_names.index(label)
        out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bbox_]) + '\n')

    out_file.close()

