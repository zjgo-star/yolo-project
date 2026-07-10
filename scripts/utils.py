"""
YOLO 项目共用工具函数
---------------------
本文件提供一些在多个脚本中复用的函数，避免代码重复。
"""

import cv2
import matplotlib
# 解决 matplotlib 中文显示问题（Windows 用 Microsoft YaHei）
matplotlib.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
import matplotlib.pyplot as plt
from pathlib import Path


# 画框用的颜色列表（BGR 格式，OpenCV 用）
COLORS = [
    (255, 0, 0),     # 蓝色
    (0, 255, 0),     # 绿色
    (0, 0, 255),     # 红色
    (255, 255, 0),   # 青色
    (255, 0, 255),   # 品红
    (0, 255, 255),   # 黄色
    (128, 0, 128),   # 紫色
    (255, 165, 0),   # 橙色
    (128, 128, 0),   # 橄榄色
    (0, 128, 128),   # 蓝绿色
]


def draw_boxes(image, results, conf_threshold=0.5):
    """
    在图片上画出 YOLO 检测结果

    参数:
        image: OpenCV 图片（numpy array, BGR 格式）
        results: YOLO model() 的返回结果
        conf_threshold: 只显示置信度高于此值的框（0~1）

    返回:
        画好框的图片
    """
    # 复制原图，避免修改原始图片
    img = image.copy()

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            # 获取置信度
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue

            # 获取边界框坐标（xyxy 格式：左上角x, 左上角y, 右下角x, 右下角y）
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # 获取类别 ID 和名称
            class_id = int(box.cls[0])
            class_name = result.names[class_id]

            # 选一个颜色（不同类别不同颜色）
            color = COLORS[class_id % len(COLORS)]

            # 画矩形框
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # 准备标签文字
            label = f"{class_name} {conf:.2f}"

            # 计算文字大小（用于画背景框）
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)

            # 在框上方画标签背景
            cv2.rectangle(img, (x1, y1 - text_h - 5), (x1 + text_w, y1), color, -1)

            # 写文字（白色）
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return img


def show_image(img, title="检测结果", figsize=(12, 8)):
    """
    用 matplotlib 显示图片（BGR → RGB 自动转换）

    参数:
        img: OpenCV 图片（BGR 格式）
        title: 图片标题
        figsize: 图片大小（宽, 高）
    """
    # OpenCV 用 BGR，matplotlib 用 RGB，需要转换
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=figsize)
    plt.imshow(img_rgb)
    plt.title(title, fontsize=14)
    plt.axis("off")  # 不显示坐标轴
    plt.tight_layout()
    plt.show()


def ensure_dir(path):
    """确保目录存在，不存在则创建"""
    Path(path).mkdir(parents=True, exist_ok=True)
