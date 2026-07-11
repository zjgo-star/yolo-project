"""
自定义 YOLOv8 训练脚本

用法:
    python scripts/train_custom.py
    python scripts/train_custom.py --epochs 100 --batch 8
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser(description="训练自定义 YOLOv8 水果检测器")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="预训练模型")
    parser.add_argument("--data", type=str, default="dataset.yaml", help="数据集配置文件")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图片尺寸")
    parser.add_argument("--batch", type=int, default=8, help="批次大小")
    args = parser.parse_args()

    # 加载预训练模型
    print(f">>> 加载模型: {args.model}")
    model = YOLO(args.model)

    # 开始训练
    print(f">>> 开始训练...")
    print(f"   数据集: {args.data}")
    print(f"   训练轮数: {args.epochs}")
    print(f"   图片尺寸: {args.imgsz}")
    print(f"   批次大小: {args.batch}")

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        # 训练结果自动保存到 runs/detect/train/
    )

    print(f"\n>>> 训练完成！结果保存在 runs/detect/train/ 目录下")


if __name__ == "__main__":
    main()
