# YOLO 从零到一 🚀

> 一个从零开始学习 YOLO 目标检测的项目，边学边做，干中学！
> 全程借助 Claude Code 辅助 coding，同时学会 Git/GitHub 工作流。

## 📖 这是什么？

从完全不懂 YOLO 原理开始，一步步：搭建环境 → 理解概念 → 跑预训练推理 → 视频检测 → 训练 9 类水果检测器 → 体验过拟合。

## ✅ 学习成果

- [x] 搭建深度学习环境（conda + PyTorch + CUDA）
- [x] 理解 YOLO 核心原理（Bounding Box、Confidence、IoU、mAP）
- [x] 用预训练模型检测图片中的物体
- [x] 用预训练模型检测视频中的物体
- [x] 训练 9 类水果检测器（mAP@50 = 0.961）
- [x] 体验过拟合（10 张图训 100 轮 vs 287 张图训 50 轮）
- [x] 掌握 Git/GitHub 基本工作流（10 次提交 + 分支合并）

## 🛠️ 环境

- **OS:** Windows 10
- **GPU:** NVIDIA GeForce RTX 2060 (6GB VRAM)
- **Python:** 3.10（conda 环境）
- **PyTorch:** 2.0.1 + CUDA 11.7
- **YOLO:** Ultralytics YOLOv8 (8.4.91)

## 🚀 快速开始

```bash
# 1. 创建环境
conda create -n yolo python=3.10 -y && conda activate yolo

# 2. 安装依赖
pip install -r requirements.txt

# 3. 验证 GPU
python -c "import torch; print(torch.cuda.is_available())"

# 4. 图片检测
python scripts/detect_image.py --image data/samples/images/bus.jpg

# 5. 视频检测
python scripts/detect_video.py --video your_video.mp4

# 6. 准备数据 + 训练
# 首先从这里下载数据集：https://www.kaggle.com/datasets/shreyapmaher/fruits-dataset-images
# 解压到 data/raw dataset/archive/images/（确保有 9 个水果文件夹）
python scripts/prepare_data.py          # 自动生成标注、划分训练/验证集
python scripts/train_custom.py          # 训练 9 类水果检测器
```

## 📁 项目结构

```
├── notebooks/                      # Jupyter Notebooks（边学边做）
│   ├── 01_yolo_principles.ipynb    # YOLO 原理 + 核心概念
│   ├── 02_image_detection.ipynb    # 图片检测实验
│   ├── 03_video_detection.ipynb    # 视频检测实验
│   └── 04_custom_training.ipynb    # 自定义训练 + 过拟合实验
├── scripts/                        # Python 脚本（命令行工具）
│   ├── detect_image.py             # 图片检测
│   ├── detect_video.py             # 视频检测
│   ├── train_custom.py             # 自定义训练
│   ├── prepare_data.py             # 数据准备
│   └── utils.py                    # 共用工具
├── data/
│   ├── samples/                    # 测试图片/视频
│   ├── custom/                     # 训练数据（由 prepare_data.py 生成）
│   └── raw dataset/                # 原始下载数据
├── dataset.yaml                    # 数据集配置
└── requirements.txt                # Python 依赖
```

## 📝 学习路线

| Phase | 内容 | Git |
|-------|------|-----|
| **0** | Git/GitHub 入门 + 项目初始化 | `git init` + 首次提交 |
| **1** | 环境搭建（conda + PyTorch + Ultralytics） | commit: 环境配置 |
| **2** | YOLO 原理速览（BBOX、Conf、IoU、mAP） | commit: 学习笔记 |
| **3a** | 图片检测 — 预训练模型跑通 | commit: detect_image.py |
| **3b** | 视频检测 — 逐帧检测 + 合成输出 | 分支开发 |
| **3c** | Git 分支合并 — feature → master | `git merge` |
| **4** | 自定义训练 — 9 类水果检测器 | commit: 数据集 + 训练 |
| **5** | 总结整理 + 打 Tag v1.0 | `git tag` |

## 🔑 关键收获

1. **YOLO 干了什么：** 输入一张图 → 输出多个检测框（类别 + 置信度 + 坐标）
2. **视频检测 = 逐帧做图片检测：** `while True: read() → detect() → draw() → write()`
3. **迁移学习：** 在 COCO 预训练模型基础上微调，360 张图就能训练水果检测器
4. **过拟合：** 10 张图训 100 轮 = 背答案，mAP 从 0.96 暴跌到 < 0.3
5. **分类数据集 ≠ 检测数据集：** 前者每张图一个框，后者一张图多个物体多个框
6. **Git 不是自动存档：** 每次修改都要 `add + commit`，分支 = 平行时空

## 📚 参考资源

- [Ultralytics YOLOv8 文档](https://docs.ultralytics.com/)
- [COCO 数据集](https://cocodataset.org/)
- [makesense.ai 标注工具](https://www.makesense.ai/)

---

*🤖 通过 vibe coding 方式在 Claude Code 辅助下完成*
