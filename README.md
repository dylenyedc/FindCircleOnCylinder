# YOLOv8 圆形目标检测

本项目用于生成检测空心圆柱体上方的圆形目标任务所需的权重，基于 Ultralytics YOLOv8。
先前的yolo使用教程基于yolo5,而实际上在任务脚本中使用的是yolov8,尽管两个项目应该是继承关系,但是在细节上v5与后续版本有不少不同,所以在这里重新写一版基于v8的教程

仓库已经包含：

- 训练脚本（`traincircle.py`）
- 推理脚本（`testcircle.py`）
- 数据集配置（`circle.yaml`）
- Roboflow 导出的示例数据集(最好别用,这个是我用半个下午在交创拍的,不确定性能如何)（`datasets/marked_dataset_v1`）
- 预训练权重（`yolo26n.pt`、`yolov8s.pt`）

## 快速开始
克隆项目文件
```bash
git clone https://github.com/dylenyedc/FindCircleOnCylinder.git
```
yolo基于python,建议使用包管理工具以免出现冲突。首先需要确保你的电脑已正确安装NVIDIA显卡驱动，随后我们将通过安装匹配的PyTorch GPU版本来自动获取CUDA支持。
使用
```bash
nvidia-smi
```
检查当前CUDA版本。

```bash
# 1. 创建并激活虚拟环境
conda create -n yolov8 python=3.10 -y
conda activate yolov8
# 2. 优先安装 GPU 版本的 PyTorch (这里以 CUDA 12.8 为例，换为你自己的CUDA版本)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -U ultralytics opencv-python pyyaml -i https://pypi.tuna.tsinghua.edu.cn/simple
```

对于linux环境，更加推荐使用uv节约生命

```bash
cd FindCircleOnCylinder
uv venv --python 3.10
source .venv/bin/activate
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install -U ultralytics opencv-python pyyaml -i https://pypi.tuna.tsinghua.edu.cn/simple
```


## 训练模型

执行：

```bash
python traincircle.py
```

`traincircle.py` 默认配置：

- 基础模型：`yolo26n.pt`
- 训练轮数：100
- 输入尺寸：640
- batch：16

训练完成后，权重通常在如下目录(注意,如果训练之前没有删旧的训练产物,新的训练文件夹可能会改变名字)：

```text
runs/detect/runs/train/circle_model/weights/best.pt
```

如果你希望修改超参数，可直接编辑 `traincircle.py` 中 `model.train(...)` 的参数。

## 推理测试

1. 把待检测图片放到 `test_images` 目录。
2. 运行：

```bash
python testcircle.py
```

当前脚本默认：

- 加载权重：`runs/detect/runs/train/circle_model/weights/best.pt`
- 置信度阈值：`conf=0.25`
- 结果输出目录：项目根目录下 `runs/test_images_results`
这一步主要是用来测试泛化能力的。
