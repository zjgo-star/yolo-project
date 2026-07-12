"""
数据准备脚本：将分类数据集转为 YOLO 检测格式
------------------------------------------------
数据集来源: https://www.kaggle.com/datasets/shreyapmaher/fruits-dataset-images

使用前:
  1. 下载数据集并解压
  2. 确保目录结构为: data/raw dataset/archive/images/<9个水果文件夹>
  3. 运行本脚本

输入: data/raw dataset/archive/images/ 下 9 个文件夹（每个文件夹一类水果）
输出:
  data/custom/images/train/   训练图片
  data/custom/images/val/     验证图片
  data/custom/labels/train/   YOLO 标注文件
  data/custom/labels/val/     YOLO 标注文件
  dataset.yaml                数据集配置
"""

import os
import shutil
import random
from pathlib import Path

# ---- 配置 ----
PROJECT_ROOT = Path(__file__).parent.parent

# 源数据路径
SRC_DIR = PROJECT_ROOT / "data" / "raw dataset" / "archive" / "images"

# 文件夹名 → 类别名映射（去掉末尾的 " fruit"）
FOLDER_TO_CLASS = {}
for folder in sorted(os.listdir(SRC_DIR)):
    folder_path = SRC_DIR / folder
    if folder_path.is_dir():
        # "apple fruit" → "apple"
        clean_name = folder.replace(" fruit", "")
        FOLDER_TO_CLASS[folder] = clean_name

CLASS_NAMES = sorted(set(FOLDER_TO_CLASS.values()))
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
TRAIN_SPLIT = 0.8  # 80% 训练，20% 验证

# 输出路径
TRAIN_IMG = PROJECT_ROOT / "data" / "custom" / "images" / "train"
VAL_IMG = PROJECT_ROOT / "data" / "custom" / "images" / "val"
TRAIN_LBL = PROJECT_ROOT / "data" / "custom" / "labels" / "train"
VAL_LBL = PROJECT_ROOT / "data" / "custom" / "labels" / "val"

os.chdir(PROJECT_ROOT)


def main():
    # 1. 清空旧数据
    for d in [TRAIN_IMG, VAL_IMG, TRAIN_LBL, VAL_LBL]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    print(f"类别数: {len(CLASS_NAMES)}")
    print(f"类别名: {CLASS_NAMES}")
    print()

    total_train = 0
    total_val = 0

    for folder, class_name in sorted(FOLDER_TO_CLASS.items()):
        class_id = CLASS_TO_ID[class_name]
        folder_path = SRC_DIR / folder

        # 收集该文件夹下所有图片
        images = list(folder_path.glob("*.png")) + list(folder_path.glob("*.jpg")) + list(folder_path.glob("*.jpeg"))
        if not images:
            print(f"  [跳过] {folder}: 无图片")
            continue

        # 打乱
        random.seed(42)
        images.sort()
        random.shuffle(images)

        # 划分
        n_train = int(len(images) * TRAIN_SPLIT)

        print(f"  {class_name}: {len(images)} 张 -> 训练 {n_train} / 验证 {len(images) - n_train}")

        for i, img_path in enumerate(images):
            is_train = i < n_train
            dest_img_dir = TRAIN_IMG if is_train else VAL_IMG
            dest_lbl_dir = TRAIN_LBL if is_train else VAL_LBL

            if is_train:
                total_train += 1
            else:
                total_val += 1

            # 复制图片（加类别前缀，防止不同文件夹同名覆盖）
            dest_img = dest_img_dir / f"{class_name}_{img_path.name}"
            shutil.copy2(img_path, dest_img)

            # 生成 YOLO 标注文件
            cx, cy, w, h = 0.5, 0.5, 0.9, 0.9
            lbl_file = dest_lbl_dir / f"{class_name}_{img_path.stem}.txt"
            with open(lbl_file, "w") as f:
                f.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    # 2. 生成 dataset.yaml
    yaml_path = PROJECT_ROOT / "dataset.yaml"
    content = f"# YOLOv8 水果检测数据集\n"
    content += f"path: .\n"
    content += f"train: data/custom/images/train\n"
    content += f"val: data/custom/images/val\n"
    content += f"\nnc: {len(CLASS_NAMES)}\n"
    content += f"names:\n"
    for i, name in enumerate(CLASS_NAMES):
        content += f"  {i}: {name}\n"

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"\n>>> 完成！")
    print(f"   训练集: {total_train} 张")
    print(f"   验证集: {total_val} 张")


if __name__ == "__main__":
    main()
