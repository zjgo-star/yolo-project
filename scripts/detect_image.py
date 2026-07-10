"""
图片检测脚本 — 用 YOLOv8 检测图片中的物体

用法:
    python scripts/detect_image.py --image path/to/image.jpg
    python scripts/detect_image.py --image path/to/image.jpg --conf 0.3
    python scripts/detect_image.py --image path/to/image.jpg --output results.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

# 把 scripts 目录加入路径，以便导入 utils
sys.path.insert(0, str(Path(__file__).parent))
from utils import draw_boxes, show_image, ensure_dir


def main():
    # ---- 解析命令行参数 ----
    parser = argparse.ArgumentParser(description="用 YOLOv8 检测图片中的物体")
    parser.add_argument("--image", type=str, required=True, help="输入图片路径")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="模型文件（默认 yolov8n.pt）")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值（0~1，默认 0.5）")
    parser.add_argument("--output", type=str, default=None, help="输出图片路径（默认自动保存到 outputs/ 目录）")
    args = parser.parse_args()

    # ---- 检查图片是否存在 ----
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"❌ 图片不存在: {args.image}")
        sys.exit(1)

    # ---- 加载模型 ----
    print(f"📦 加载模型: {args.model}")
    model = YOLO(args.model)

    # ---- 进行检测 ----
    print(f"🔍 检测图片: {args.image}")
    results = model(args.image, conf=args.conf)

    # ---- 读取原图并画框 ----
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"❌ 无法读取图片: {args.image}")
        sys.exit(1)

    img_result = draw_boxes(img, results, conf_threshold=args.conf)

    # ---- 统计检测结果 ----
    total_boxes = 0
    for r in results:
        if r.boxes is not None:
            total_boxes += len(r.boxes)

    print(f"✅ 检测到 {total_boxes} 个物体")
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                class_name = r.names[int(box.cls[0])]
                conf = float(box.conf[0])
                print(f"   - {class_name}: 置信度 {conf:.2%}")

    # ---- 保存结果 ----
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path("outputs") / image_path.name
    ensure_dir(output_path.parent)
    cv2.imwrite(str(output_path), img_result)
    print(f"💾 结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
