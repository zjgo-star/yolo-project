"""
真实检测数据准备脚本
---------------------
将 makesense.ai 导出的 YOLO 标注，自动划分为训练集/验证集/测试集。

数据来源:
    Fruits-360 数据集：https://www.kaggle.com/datasets/moltean/fruits
    使用其 fruits-360_multi/ 分支（544 张真实场景多水果图片）
    从中筛选出包含 apple/cherry/tomato/strawberry 的 211 张用于手动标注

用法:
    python scripts/prepare_real_data.py

输入:
    data/real/to_annotate/         原始图片（211 张）
    data/real/from_makesense/labels/  makesense.ai 导出的 YOLO 标注

输出:
    data/real/images/train/        训练图片
    data/real/images/val/          验证图片
    data/real/images/test/         测试图片
    data/real/labels/train/        YOLO 标注
    data/real/labels/val/          YOLO 标注
    data/real/labels/test/         YOLO 标注
    dataset_real.yaml              数据集配置
"""

import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# ---- 配置 ----
PROJECT_ROOT = Path(__file__).parent.parent

SRC_IMAGES = PROJECT_ROOT / "data" / "real" / "to_annotate"
SRC_LABELS = PROJECT_ROOT / "data" / "real" / "from_makesense" / "labels"

# 输出目录
OUT_IMG_TRAIN = PROJECT_ROOT / "data" / "real" / "images" / "train"
OUT_IMG_VAL   = PROJECT_ROOT / "data" / "real" / "images" / "val"
OUT_IMG_TEST  = PROJECT_ROOT / "data" / "real" / "images" / "test"
OUT_LBL_TRAIN = PROJECT_ROOT / "data" / "real" / "labels" / "train"
OUT_LBL_VAL   = PROJECT_ROOT / "data" / "real" / "labels" / "val"
OUT_LBL_TEST  = PROJECT_ROOT / "data" / "real" / "labels" / "test"

# 划分比例
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# 类别名（必须和 makesense.ai 标注时的顺序一致！）
CLASS_NAMES = ["apple", "cherry", "tomato", "strawberry"]

# 随机种子（保证可复现）
SEED = 42


def get_class_distribution(label_path):
    """
    读取一个 YOLO 标注文件，返回各类别的框数量。
    用于分层抽样，确保每类在 train/val/test 中分布均匀。
    """
    counts = defaultdict(int)
    with open(label_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cls_id = int(line.split()[0])
            counts[cls_id] += 1
    return dict(counts)


def clear_and_create(*dirs):
    """清空并重建目录"""
    for d in dirs:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)


def main():
    os.chdir(PROJECT_ROOT)

    # ---- 1. 收集有标注的图片 ----
    labeled_images = []
    no_label_images = []

    for img_file in sorted(os.listdir(SRC_IMAGES)):
        name = Path(img_file).stem
        label_file = SRC_LABELS / f"{name}.txt"
        if label_file.exists():
            labeled_images.append((img_file, name, label_file))
        else:
            no_label_images.append(img_file)

    print(f"图片总数: {len(labeled_images) + len(no_label_images)}")
    print(f"有标注:   {len(labeled_images)} 张")
    print(f"无标注:   {len(no_label_images)} 张（没有四类目标水果，跳过）")
    print()

    # ---- 2. 分层抽样：按类别分布分组 ----
    # 每张图按其包含的主要类别分组，确保每类在 train/val/test 中都有代表
    img_by_dominant_class = defaultdict(list)
    for img_file, name, label_file in labeled_images:
        dist = get_class_distribution(label_file)
        if not dist:
            continue
        # 主导类别 = 框最多的那个类
        dominant = max(dist, key=dist.get)
        img_by_dominant_class[dominant].append((img_file, name, label_file))

    # ---- 3. 划分 ----
    random.seed(SEED)
    train_set, val_set, test_set = [], [], []

    for cls_id, images in img_by_dominant_class.items():
        random.shuffle(images)
        n = len(images)
        n_train = max(1, int(n * TRAIN_RATIO))
        n_val = max(1, int(n * VAL_RATIO))
        # 确保每个类至少各有一张
        n_val = max(1, min(n_val, n - n_train - 1)) if n >= 3 else (1 if n == 2 else 0)

        train_set.extend(images[:n_train])
        val_set.extend(images[n_train:n_train + n_val])
        test_set.extend(images[n_train + n_val:])

    # 打乱每个集合内部顺序（避免同类别扎堆）
    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)

    # ---- 4. 复制文件 ----
    clear_and_create(
        OUT_IMG_TRAIN, OUT_IMG_VAL, OUT_IMG_TEST,
        OUT_LBL_TRAIN, OUT_LBL_VAL, OUT_LBL_TEST,
    )

    def copy_set(items, img_dst, lbl_dst):
        total_boxes = 0
        for img_file, name, label_file in items:
            # 复制图片
            shutil.copy2(SRC_IMAGES / img_file, img_dst / img_file)
            # 复制标注
            shutil.copy2(label_file, lbl_dst / f"{name}.txt")
            # 统计框数
            with open(label_file) as f:
                total_boxes += sum(1 for l in f if l.strip())
        return total_boxes

    print(">>> 复制文件中...")
    train_boxes = copy_set(train_set, OUT_IMG_TRAIN, OUT_LBL_TRAIN)
    val_boxes   = copy_set(val_set,   OUT_IMG_VAL,   OUT_LBL_VAL)
    test_boxes  = copy_set(test_set,  OUT_IMG_TEST,  OUT_LBL_TEST)

    print(f"   训练集: {len(train_set)} 张, {train_boxes} 个框")
    print(f"   验证集: {len(val_set)}   张, {val_boxes} 个框")
    print(f"   测试集: {len(test_set)}  张, {test_boxes} 个框")
    print()

    # ---- 5. 生成 dataset_real.yaml ----
    yaml_content = f"""# YOLOv8 真实水果检测数据集
# 手动标注: makesense.ai
# 图片来源: Fruits-360 多水果测试集
# 类别数: {len(CLASS_NAMES)}

path: .
train: data/real/images/train
val: data/real/images/val
test: data/real/images/test

nc: {len(CLASS_NAMES)}
names:
"""
    for i, name in enumerate(CLASS_NAMES):
        yaml_content += f"  {i}: {name}\n"

    yaml_path = PROJECT_ROOT / "dataset_real.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f">>> 数据集配置已保存到: {yaml_path.name}")
    print(f">>> 完成！" + "=" * 40)
    print()
    print(f"  类别: {CLASS_NAMES}")
    print(f"  训练集: {len(train_set)} 张")
    print(f"  验证集: {len(val_set)} 张")
    print(f"  测试集: {len(test_set)} 张")
    print()
    print(f"  下一步: python scripts/train_custom.py --data dataset_real.yaml --epochs 50")


if __name__ == "__main__":
    main()
