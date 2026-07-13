"""
真假检测器对比脚本
------------------
用 v1.0 假检测模型和 Phase 6 真检测模型对同一组图片推理，
并排可视化对比效果。

用法:
    python scripts/compare_models.py
    python scripts/compare_models.py --images data/real/images/test
    python scripts/compare_models.py --conf 0.3
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
from ultralytics import YOLO

# 把 scripts 目录加入路径，以便导入 utils
sys.path.insert(0, str(Path(__file__).parent))
from utils import COLORS

PROJECT_ROOT = Path(__file__).parent.parent

# v1.0 模型路径（假检测）
V1_MODEL_PATH = PROJECT_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"


def find_best_v6_model():
    """自动找 Phase 6 最新的 best.pt"""
    runs_dir = PROJECT_ROOT / "runs" / "detect"
    if not runs_dir.exists():
        return None

    train_dirs = sorted(runs_dir.glob("train*"), key=lambda p: p.stat().st_mtime)
    # 排除 v1.0 的 train 目录（第一个 train 是 v1.0）
    for d in reversed(train_dirs):
        pt = d / "weights" / "best.pt"
        if pt.exists():
            return pt
    return None


def draw_predictions(img, results, conf_threshold, model_label):
    """在图片上画检测框"""
    img_out = img.copy()
    box_count = 0

    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            name = r.names.get(cls_id, f"cls_{cls_id}")
            color = COLORS[cls_id % len(COLORS)]
            cv2.rectangle(img_out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img_out, f"{name} {conf:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            box_count += 1

    return img_out, box_count


def main():
    parser = argparse.ArgumentParser(description="真假检测器对比")
    parser.add_argument("--images", type=str, default="data/real/images/test",
                        help="测试图片目录")
    parser.add_argument("--conf", type=float, default=0.4,
                        help="置信度阈值（0~1）")
    parser.add_argument("--output", type=str, default=None,
                        help="输出目录（默认 outputs/compare/）")
    parser.add_argument("--v1-model", type=str, default=str(V1_MODEL_PATH),
                        help="v1.0 假检测模型路径")
    parser.add_argument("--v6-model", type=str, default=None,
                        help="Phase 6 真检测模型路径（默认自动找最新）")
    args = parser.parse_args()

    # ---- 检查文件 ----
    v1_path = Path(args.v1_model)
    if not v1_path.exists():
        # 尝试找 v1.0 的模型
        alt = PROJECT_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"
        if alt.exists():
            v1_path = alt
        else:
            print(f"❌ v1.0 模型不存在: {args.v1_model}")
            print("   请确保 v1.0 训练结果在 runs/detect/train/weights/best.pt")
            sys.exit(1)

    v6_path = Path(args.v6_model) if args.v6_model else find_best_v6_model()
    if not v6_path or not v6_path.exists():
        print(f"❌ Phase 6 模型不存在")
        print("   请先训练 Phase 6 模型（运行 notebook 或 train_custom.py）")
        sys.exit(1)

    img_dir = Path(args.images)
    if not img_dir.exists():
        print(f"❌ 图片目录不存在: {args.images}")
        sys.exit(1)

    # ---- 加载模型 ----
    print(f"📦 v1.0 假检测: {v1_path}")
    print(f"📦 Phase 6 真检测: {v6_path}")
    model_v1 = YOLO(str(v1_path))
    model_v6 = YOLO(str(v6_path))

    # ---- 收集图片 ----
    img_files = sorted(img_dir.glob("*"))
    img_files = [f for f in img_files if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
    n = min(len(img_files), 6)  # 最多展示 6 张
    img_files = img_files[:n]

    if not img_files:
        print(f"❌ 目录中没有图片: {args.images}")
        sys.exit(1)

    print(f"🔍 对比 {len(img_files)} 张图片...")

    # ---- 逐张对比 ----
    output_dir = Path(args.output) if args.output else PROJECT_ROOT / "outputs" / "compare"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(img_files), 3, figsize=(16, 4 * len(img_files)))
    if len(img_files) == 1:
        axes = [axes]  # 单行时统一格式

    stats = {"v1_total": 0, "v6_total": 0}

    for row, img_path in enumerate(img_files):
        img_orig = cv2.imread(str(img_path))
        if img_orig is None:
            continue

        # 第1列: 原图
        axes[row][0].imshow(cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB))
        axes[row][0].set_title(f"原图: {img_path.name}", fontsize=10)
        axes[row][0].axis("off")

        # 第2列: v1.0 假检测
        r1 = model_v1(str(img_path), conf=args.conf, verbose=False)
        img_v1, n1 = draw_predictions(img_orig, r1, args.conf, "v1.0")
        axes[row][1].imshow(cv2.cvtColor(img_v1, cv2.COLOR_BGR2RGB))
        axes[row][1].set_title(f"v1.0 假检测 ← {n1} 个框", fontsize=10, color="gray")
        axes[row][1].axis("off")
        stats["v1_total"] += n1

        # 第3列: Phase 6 真检测
        r2 = model_v6(str(img_path), conf=args.conf, verbose=False)
        img_v6, n2 = draw_predictions(img_orig, r2, args.conf, "Phase 6")
        axes[row][2].imshow(cv2.cvtColor(img_v6, cv2.COLOR_BGR2RGB))
        axes[row][2].set_title(f"Phase 6 真检测 → {n2} 个框", fontsize=10, color="green")
        axes[row][2].axis("off")
        stats["v6_total"] += n2

        # 保存单张对比图
        fig_single = plt.figure(figsize=(16, 5))
        gs = fig_single.add_gridspec(1, 3)
        for col, (img_data, title) in enumerate([
            (cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB), "原图"),
            (cv2.cvtColor(img_v1, cv2.COLOR_BGR2RGB), f"v1.0 假检测 ({n1} 框)"),
            (cv2.cvtColor(img_v6, cv2.COLOR_BGR2RGB), f"Phase 6 真检测 ({n2} 框)"),
        ]):
            ax = fig_single.add_subplot(gs[col])
            ax.imshow(img_data)
            ax.set_title(title, fontsize=11)
            ax.axis("off")
        fig_single.savefig(output_dir / f"compare_{img_path.stem}.png",
                           bbox_inches="tight", dpi=100)
        plt.close(fig_single)

    plt.suptitle("真假检测器对比 — v1.0（整图框）vs Phase 6（精确框）", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "compare_summary.png", bbox_inches="tight", dpi=120)
    plt.show()

    # ---- 统计总结 ----
    print(f"\n{'='*50}")
    print(f"📊 统计对比 ({len(img_files)} 张图片):")
    print(f"  v1.0 假检测: 共 {stats['v1_total']} 个框, 平均 {stats['v1_total']/len(img_files):.1f} 框/图")
    print(f"  Phase 6 真检测: 共 {stats['v6_total']} 个框, 平均 {stats['v6_total']/len(img_files):.1f} 框/图")
    print(f"\n💾 对比图已保存到: {output_dir}/")
    print(f"\n💡 如果你的 v1.0 模型只输出 0 个框——这说明假检测模型在")
    print(f"   真实场景中完全失效了，而这正是 Phase 6 的意义所在！")


if __name__ == "__main__":
    main()
