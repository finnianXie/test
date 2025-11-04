# SLM误差校正系统

本项目实现了一个基于PyTorch的相位调制神经网络算法，用于拟合SLM成像与理想成像之间的误差。

## 项目结构

```
experiment/
├── slm_error_correction.py  # 核心算法实现
├── example_usage.py         # 使用示例
├── config.py               # 配置文件
├── data_preprocessing.py   # 数据预处理脚本
└── README.md               # 项目说明
```

## 核心组件

### 1. SLMErrorCorrectionDataset
数据集类，用于加载和管理SLM相位图和对应的相机图像。

### 2. SLMErrorCorrectionModel
误差校正模型，结合了光学系统模拟和卷积神经网络，用于学习SLM成像误差。

### 3. SLMErrorCorrectionTrainer
训练器类，提供模型训练、验证和评估功能。

### 4. SLMCameraController
设备控制器类，用于控制SLM和相机设备，进行实时误差校正。

## 使用方法

### 1. 数据准备

将您的50张SLM相位图和对应的相机图像分别放在以下目录结构中：
```
raw_data/
├── phases/    # 相位图文件
└── images/    # 相机图像文件
```

### 2. 数据预处理

运行数据预处理脚本：
```python
python data_preprocessing.py
```

### 3. 模型训练

```python
from example_usage import train_model_example

# 训练模型
model, trainer = train_model_example()
```

### 4. 模型评估

```python
from example_usage import evaluate_model_example

# 评估模型
evaluate_model_example(model, trainer)
```

### 5. 实时校正

```python
from example_usage import real_time_correction_example

# 实时误差校正
real_time_correction_example(model)
```

## 配置参数

在`config.py`文件中，您可以配置以下参数：

- SLM参数（分辨率、像素大小等）
- 相机参数（曝光时间、增益等）
- 训练参数（批大小、学习率等）
- 模型参数（网络结构、损失函数等）

## 自定义模型

您可以根据需要自定义模型结构，主要修改`SLMErrorCorrectionModel`类：

```python
class CustomSLMErrorCorrectionModel(SLMErrorCorrectionModel):
    def __init__(self, config=None):
        super().__init__(config)
        
        # 添加自定义层
        self.custom_layer = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=1)
        )
    
    def forward(self, x):
        # 实现自定义前向传播
        optical_output = self.optical_system(x)
        error_correction = self.error_correction_network(optical_output)
        custom_output = self.custom_layer(error_correction)
        
        return optical_output + custom_output
```

## 实时应用

对于实时应用，您可以使用`SLMCameraController`类：

```python
# 创建控制器
controller = SLMCameraController(config=SLM_CONFIG)

# 连接设备
controller.connect_devices()

# 加载训练好的模型
model = SLMErrorCorrectionModel()
model.load_state_dict(torch.load('path/to/model.pth'))
model.eval()

# 实时校正
while True:
    # 获取当前相位
    current_phase = get_current_phase()
    
    # 预测校正
    corrected_phase = model(current_phase)
    
    # 应用校正
    controller.apply_correction(corrected_phase)
```

## 注意事项

1. 确保SLM和相机设备已正确连接
2. 在训练前，请先运行数据预处理脚本
3. 根据您的硬件配置调整批大小和学习率
4. 对于大型数据集，建议使用GPU加速训练

## 扩展功能

1. **多模态输入**：可以扩展模型以支持多波长或多深度输入
2. **在线学习**：实现在线学习机制，使模型能够适应系统变化
3. **自适应优化**：结合遗传算法或粒子群优化进行相位优化

## 引用

如果您使用了本项目的代码，请引用以下论文（如果适用）：
```bibtex
@article{your_paper,
  title={Your Paper Title},
  author={Your Name},
  journal={Journal Name},
  year={2023}
}
```