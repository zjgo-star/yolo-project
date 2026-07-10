"""
视频检测脚本 — 用 YOLOv8 检测视频中的物体

用法:
    python scripts/detect_video.py --video path/to/video.mp4
    python scripts/detect_video.py --video path/to/video.mp4 --conf 0.3
    python scripts/detect_video.py --video path/to/video.mp4 --output result.mp4
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from utils import draw_boxes, ensure_dir


def main():
    # ---- 解析命令行参数 ----
    parser = argparse.ArgumentParser(description="用 YOLOv8 检测视频中的物体")
    parser.add_argument("--video", type=str, required=True, help="输入视频路径")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="模型文件（默认 yolov8n.pt）")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值（0~1，默认 0.5）")
    parser.add_argument("--output", type=str, default=None, help="输出视频路径（默认自动生成）")
    args = parser.parse_args()

    # ---- 检查视频是否存在 ----
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"❌ 视频不存在: {args.video}")
        sys.exit(1)

    # ---- 加载模型 ----
    print(f"📦 加载模型: {args.model}")
    model = YOLO(args.model)

    # ---- 打开视频 ----
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {args.video}")
        sys.exit(1)

    # ---- 获取视频信息 ----
    fps = int(cap.get(cv2.CAP_PROP_FPS))       # 原视频帧率
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"🎬 视频信息: {width}x{height}, {fps} FPS, {total_frames} 帧")

    # ---- 输出路径 ----
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path("outputs") / video_path.name
    ensure_dir(output_path.parent)

    # ---- 创建输出视频 ----
    # 优先用 H.264（avc1）编码，兼容性最好；不支持则回退 mp4v
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not out.isOpened():
        # 如果 avc1 不可用，回退到 mp4v
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    # ---- 逐帧检测 ----
    frame_count = 0
    start_time = time.time()

    print("🔍 开始检测...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break  # 视频读完了

        frame_count += 1

        # 每隔一帧检测一次（跳帧加速，可选；设为 1 则每帧都检测）
        results = model(frame, conf=args.conf, verbose=False)

        # 画框
        frame_with_boxes = draw_boxes(frame, results, conf_threshold=args.conf)

        # 写入输出视频
        out.write(frame_with_boxes)

        # 进度提示
        if frame_count % 50 == 0 or frame_count == total_frames:
            elapsed = time.time() - start_time
            speed = frame_count / elapsed if elapsed > 0 else 0
            print(f"  进度: {frame_count}/{total_frames} 帧 | {speed:.1f} FPS")

    # ---- 收尾 ----
    cap.release()
    out.release()
    elapsed = time.time() - start_time
    print(f"✅ 检测完成！")
    print(f"   总帧数: {frame_count}")
    print(f"   耗时: {elapsed:.1f} 秒")
    print(f"   平均速度: {frame_count / elapsed:.1f} FPS")
    print(f"💾 结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
