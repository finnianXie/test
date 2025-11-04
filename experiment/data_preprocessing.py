"""
数据预处理脚本
用于处理原始的相位图和相机图像，准备训练数据
"""

import os
import numpy as np
import torch
import cv2
from torch.utils.data import Dataset, DataLoader
from skimage import exposure
from scipy import ndimage

# 导入配置
from config import DATA_CONFIG, PATH_CONFIG

class DataPreprocessor:
    """
    数据预处理器
    """
    def __init__(self, config=None):
        self.config = config or DATA_CONFIG
        
    def preprocess_phase(self, phase):
        """
        预处理相位图
        
        Args:
            phase: 原始相位图
            
        Returns:
            预处理后的相位图
        """
        # 确保相位在[0, 2π]范围内
        phase = np.mod(phase, 2 * np.pi)
        
        # 归一化到[0, 1]范围
        if self.config.get('normalize_input', True):
            phase = phase / (2 * np.pi)
            
        return phase
    
    def preprocess_image(self, image):
        """
        预处理相机图像
        
        Args:
            image: 原始相机图像
            
        Returns:
            预处理后的图像
        """
        # 确保图像是浮点型
        if image.dtype != np.float32:
            image = image.astype(np.float32)
            
        # 归一化到[0, 1]范围
        if self.config.get('normalize_target', True):
            if image.max() > 1.0:
                image = image / 255.0
                
        # 对比度增强
        if self.config.get('enhance_contrast', False):
            image = exposure.equalize_adapthist(image)
            
        return image
    
    def augment_data(self, phase, image):
        """
        数据增强
        
        Args:
            phase: 相位图
            image: 对应的相机图像
            
        Returns:
            增强后的相位图和图像
        """
        if not self.config.get('data_augmentation', False):
            return phase, image
            
        # 随机旋转
        if 'random_rotation_range' in self.config:
            angle = np.random.uniform(-self.config['random_rotation_range'], 
                                     self.config['random_rotation_range'])
            phase = ndimage.rotate(phase, angle, reshape=False, mode='reflect')
            image = ndimage.rotate(image, angle, reshape=False, mode='reflect')
            
        # 随机裁剪
        if 'random_crop_size' in self.config:
            h, w = phase.shape
            crop_h, crop_w = self.config['random_crop_size']
            
            if h > crop_h and w > crop_w:
                top = np.random.randint(0, h - crop_h)
                left = np.random.randint(0, w - crop_w)
                
                phase = phase[top:top+crop_h, left:left+crop_w]
                image = image[top:top+crop_h, left:left+crop_w]
                
        # 添加高斯噪声
        if 'gaussian_noise_std' in self.config:
            noise_phase = np.random.normal(0, self.config['gaussian_noise_std'], phase.shape)
            noise_image = np.random.normal(0, self.config['gaussian_noise_std'], image.shape)
            
            phase = np.clip(phase + noise_phase, 0, 1)
            image = np.clip(image + noise_image, 0, 1)
            
        return phase, image
    
    def process_single_pair(self, phase_path, image_path):
        """
        处理单个相位-图像对
        
        Args:
            phase_path: 相位图路径
            image_path: 图像路径
            
        Returns:
            处理后的相位图和图像
        """
        # 加载相位图
        if phase_path.endswith('.npy'):
            phase = np.load(phase_path)
        elif phase_path.endswith('.pt'):
            phase = torch.load(phase_path).numpy()
        else:
            raise ValueError(f"Unsupported phase file format: {phase_path}")
            
        # 加载图像
        if image_path.endswith('.npy'):
            image = np.load(image_path)
        elif image_path.endswith('.pt'):
            image = torch.load(image_path).numpy()
        elif image_path.endswith(('.tiff', '.tif', '.jpg', '.jpeg', '.png')):
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")
            image = image.astype(np.float32)
        else:
            raise ValueError(f"Unsupported image file format: {image_path}")
            
        # 预处理
        phase = self.preprocess_phase(phase)
        image = self.preprocess_image(image)
        
        # 数据增强
        phase, image = self.augment_data(phase, image)
        
        return phase, image
    
    def process_dataset(self, phase_dir, image_dir, output_dir):
        """
        处理整个数据集
        
        Args:
            phase_dir: 相位图目录
            image_dir: 图像目录
            output_dir: 输出目录
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取文件列表
        phase_files = sorted([f for f in os.listdir(phase_dir) 
                             if f.endswith(('.npy', '.pt'))])
        image_files = sorted([f for f in os.listdir(image_dir) 
                             if f.endswith(('.npy', '.pt', '.tiff', '.tif', '.jpg', '.jpeg', '.png'))])
        
        # 确保文件一一对应
        assert len(phase_files) == len(image_files), "相位图和图像数量不匹配"
        
        # 分割训练集和验证集
        num_samples = len(phase_files)
        num_train = int(num_samples * self.config.get('train_val_split', 0.8))
        
        # 创建训练和验证目录
        train_dir = os.path.join(output_dir, 'train')
        val_dir = os.path.join(output_dir, 'val')
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        
        # 处理训练集
        for i in range(num_train):
            phase_path = os.path.join(phase_dir, phase_files[i])
            image_path = os.path.join(image_dir, image_files[i])
            
            phase, image = self.process_single_pair(phase_path, image_path)
            
            # 保存处理后的数据
            np.save(os.path.join(train_dir, f'phase_{i}.npy'), phase)
            np.save(os.path.join(train_dir, f'image_{i}.npy'), image)
            
            if (i + 1) % 10 == 0:
                print(f"已处理 {i+1}/{num_train} 个训练样本")
        
        # 处理验证集
        for i in range(num_train, num_samples):
            phase_path = os.path.join(phase_dir, phase_files[i])
            image_path = os.path.join(image_dir, image_files[i])
            
            phase, image = self.process_single_pair(phase_path, image_path)
            
            # 保存处理后的数据
            np.save(os.path.join(val_dir, f'phase_{i-num_train}.npy'), phase)
            np.save(os.path.join(val_dir, f'image_{i-num_train}.npy'), image)
            
            if (i - num_train + 1) % 10 == 0:
                print(f"已处理 {i-num_train+1}/{num_samples-num_train} 个验证样本")
        
        print(f"数据集处理完成: {num_train} 训练样本, {num_samples-num_train} 验证样本")
        
        return num_train, num_samples - num_train


def create_synthetic_data(output_dir, num_samples=50, phase_size=(1080, 1920), image_size=(960, 1280)):
    """
    创建合成数据集用于测试
    
    Args:
        output_dir: 输出目录
        num_samples: 样本数量
        phase_size: 相位图大小
        image_size: 图像大小
    """
    # 创建子目录
    phases_dir = os.path.join(output_dir, 'phases')
    images_dir = os.path.join(output_dir, 'images')
    
    os.makedirs(phases_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    
    for i in range(num_samples):
        # 生成随机相位图
        phase = np.random.uniform(0, 2*np.pi, phase_size)
        
        # 生成对应的"相机图像"（这里使用简单的模拟）
        # 实际应用中，这应该是通过SLM和相机系统获取的真实图像
        image = np.sin(phase) ** 2  # 简单模拟
        
        # 调整图像大小
        if image.shape != image_size:
            image = cv2.resize(image, (image_size[1], image_size[0]))
        
        # 添加一些噪声
        image += np.random.normal(0, 0.05, image.shape)
        image = np.clip(image, 0, 1)
        
        # 保存数据
        np.save(os.path.join(phases_dir, f'phase_{i}.npy'), phase)
        np.save(os.path.join(images_dir, f'image_{i}.npy'), image)
        
        if (i + 1) % 10 == 0:
            print(f"已生成 {i+1}/{num_samples} 个合成样本")
    
    print(f"合成数据集生成完成: {num_samples} 个样本")


if __name__ == "__main__":
    # 确保所有必要的目录存在
    os.makedirs(os.path.join(PATH_CONFIG['raw_data_dir'], 'phases'), exist_ok=True)
    os.makedirs(os.path.join(PATH_CONFIG['raw_data_dir'], 'images'), exist_ok=True)
    os.makedirs(PATH_CONFIG['processed_data_dir'], exist_ok=True)
    
    # 创建预处理器
    preprocessor = DataPreprocessor()
    
    # 处理真实数据
    print("处理真实数据...")
    preprocessor.process_dataset(
        phase_dir=os.path.join(PATH_CONFIG['raw_data_dir'], 'phases'),
        image_dir=os.path.join(PATH_CONFIG['raw_data_dir'], 'images'),
        output_dir=PATH_CONFIG['processed_data_dir']
    )
    
    # 创建合成数据用于测试
    print("\n创建合成数据...")
    synthetic_dir = os.path.join(PATH_CONFIG['raw_data_dir'], 'synthetic')
    create_synthetic_data(synthetic_dir, num_samples=20)
    
    # 处理合成数据
    print("\n处理合成数据...")
    preprocessor.process_dataset(
        phase_dir=os.path.join(synthetic_dir, 'phases'),
        image_dir=os.path.join(synthetic_dir, 'images'),
        output_dir=os.path.join(PATH_CONFIG['processed_data_dir'], 'synthetic')
    )