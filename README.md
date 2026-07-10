# YOLO 从零到一 🚀

> 一个从零开始学习 YOLO 目标检测的项目，边学边做，干中学！

## 📖 这是什么？

这个项目是我学习 YOLO（You Only Look Once）目标检测的完整记录。从完全不懂开始，一步步搭建环境、理解原理、跑通推理、训练自己的检测器。

## 🎯 学习目标

- [x] ~~搭建深度学习环境~~ （进行中）
- [ ] 理解 YOLO 核心原理
- [ ] 用预训练模型检测图片中的物体
- [ ] 用预训练模型检测视频中的物体
- [ ] 训练自己的自定义检测器
- [ ] 掌握 Git/GitHub 基本工作流

## 🛠️ 环境

- **OS:** Windows 10
- **GPU:** NVIDIA GeForce 6GB VRAM
- **Python:** 3.10（通过 conda 管理）
- **框架:** PyTorch 2.0.1 + CUDA 11.7
- **YOLO:** Ultralytics YOLOv8

## 🚀 快速开始

```bash
# 1. 创建 conda 环境
conda create -n yolo python=3.10 -y
conda activate yolo

# 2. 安装依赖
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
pip install ultralytics opencv-python matplotlib jupyter notebook pillow

# 3. 验证 GPU
python -c "import torch; print('CUDA 可用:', torch.cuda.is_available())"

# 4. 跑图片检测
python scripts/detect_image.py --image data/samples/images/test.jpg
```

## 📁 项目结构

```
├── notebooks/          # Jupyter Notebooks（学习笔记）
├── scripts/            # Python 脚本（命令行工具）
├── data/
│   ├── samples/        # 测试用图片和视频
│   └── custom/         # 自定义训练数据集
├── models/             # 训练好的模型权重
├── outputs/            # 检测结果
└── runs/               # 训练日志
```

## 📝 学习记录

- **Phase 0:** Git/GitHub 入门 + 项目初始化
- **Phase 1:** 环境搭建（进行中）
- **Phase 2:** YOLO 原理速览
- **Phase 3:** 预训练模型推理
- **Phase 4:** 自定义训练
- **Phase 5:** 总结 & 整理

## 📚 参考资源

- [Ultralytics YOLOv8 文档](https://docs.ultralytics.com/)
- [YOLO 论文](https://arxiv.org/abs/1506.02640)（原始 YOLOv1）
- [COCO 数据集](https://cocodataset.org/)

---

*🤖 通过 vibe coding 方式在 Claude Code 辅助下完成*
