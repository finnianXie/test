"""
SLM误差校正系统配置文件
"""
import numpy as np

# SLM参数
SLM_CONFIG = {
    'resolution': (1920, 1080),  # SLM分辨率 (width, height)
    'pixel_size': 8e-6,          # 像素大小(米)
    'wavelength': 632e-9,        # 波长(米)
    'propagation_distance': 0,   # SLM内部传播距离(米)
    'to_camera_distance': 0.2,   # SLM到相机的距离(米)
    'input_size': (1080, 1920),  # 输入光场大小 (height, width)
    'stabilization_time': 0.5,   # SLM稳定时间(秒)
    'phase_range': 2 * np.pi,    # 相位调制范围
    'fill_factor': 0.95          # 填充因子
}

# 相机参数
CAMERA_CONFIG = {
    'resolution': (1920, 1080),   # 相机分辨率 (width, height)
    'pixel_size': 5e-6,           # 相机像素大小(米)
    'exposure_time': 100,         # 曝光时间(微秒)
    'gain': 1.0,                  # 增益
    'bit_depth': 12,              # 位深度
    'noise_level': 0.01           # 噪声水平
}

# 训练参数
TRAINING_CONFIG = {
    'batch_size': 4,              # 批大小
    'learning_rate': 0.001,       # 学习率
    'epochs': 100,                # 训练轮数
    'validation_split': 0.2,      # 验证集比例
    'early_stopping_patience': 10, # 早停耐心值
    'lr_scheduler_patience': 5,    # 学习率调度器耐心值
    'lr_scheduler_factor': 0.5     # 学习率衰减因子
}

# 数据处理参数
DATA_CONFIG = {
    'train_val_split': 0.8,       # 训练验证集分割比例
    'data_augmentation': True,     # 是否使用数据增强
    'normalize_input': True,       # 是否归一化输入
    'normalize_target': True,      # 是否归一化目标
    'random_crop_size': (512, 512), # 随机裁剪大小
    'random_rotation_range': 10,   # 随机旋转范围(度)
    'gaussian_noise_std': 0.01     # 高斯噪声标准差
}

# 模型参数
MODEL_CONFIG = {
    'phase_size': (1080, 1920),    # 相位图大小
    'image_size': (960, 1280),     # 输出图像大小
    'error_correction_layers': [32, 64, 32],  # 误差校正网络各层通道数
    'activation': 'relu',          # 激活函数
    'use_batch_norm': True,        # 是否使用批归一化
    'dropout_rate': 0.1           # Dropout率
}

# 评估参数
EVALUATION_CONFIG = {
    'metrics': ['mse', 'psnr', 'ssim'],  # 评估指标
    'save_results': True,                  # 是否保存结果
    'num_samples_to_visualize': 5,        # 可视化样本数量
    'result_dir': 'evaluation_results'     # 结果保存目录
}

# 路径配置
PATH_CONFIG = {
    'raw_data_dir': './raw_data',            # 原始数据目录
    'processed_data_dir': './processed_data', # 处理后数据目录
    'model_save_dir': './models',            # 模型保存目录
    'log_dir': './logs',                     # 日志目录
    'result_dir': './results'                # 结果目录
}

# 设备配置
DEVICE_CONFIG = {
    'device': 'cuda',                      # 计算设备 (cuda/cpu)
    'num_workers': 4,                      # 数据加载器工作进程数
    'pin_memory': True                     # 是否固定内存
}

# 可视化配置
VISUALIZATION_CONFIG = {
    'colormap': 'gray',                    # 颜色映射
    'figure_size': (12, 6),                # 图形大小
    'dpi': 100,                            # 图形DPI
    'save_format': 'png'                   # 保存格式
}