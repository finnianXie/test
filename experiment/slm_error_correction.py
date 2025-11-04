"""
SLM成像误差拟合神经网络算法
基于现有的光学仿真框架，通过相位调制来拟合SLM成像误差
"""

import torch
import torch.nn as nn
import numpy as np
import os
import cv2
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# 导入项目中的模块
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import beams
import optical_nn
import propagation
from propagation import PropagationMethod
import utils
from device.Camera import BaslerCamera
from device.HoloeyeSLM import HoloeyeSLM


class SLMErrorCorrectionDataset(Dataset):
    """
    SLM误差校正数据集
    输入：相位图
    目标：相机拍照图像
    """
    def __init__(self, phase_dir, image_dir, transform=None):
        self.phase_dir = phase_dir
        self.image_dir = image_dir
        self.transform = transform
        self.phase_files = sorted([f for f in os.listdir(phase_dir) if f.endswith('.npy') or f.endswith('.pt')])
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.npy') or f.endswith('.pt') or f.endswith('.tiff')])
        
        # 确保相位图和图像文件一一对应
        assert len(self.phase_files) == len(self.image_files), "相位图和图像数量不匹配"
        
    def __len__(self):
        return len(self.phase_files)
    
    def __getitem__(self, idx):
        # 加载相位图
        phase_path = os.path.join(self.phase_dir, self.phase_files[idx])
        if self.phase_files[idx].endswith('.npy'):
            phase = np.load(phase_path)
        else:  # .pt
            phase = torch.load(phase_path)
            
        # 加载对应的相机图像
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        if self.image_files[idx].endswith('.npy'):
            image = np.load(image_path)
        elif self.image_files[idx].endswith('.pt'):
            image = torch.load(image_path)
        else:  # .tiff
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            image = image.astype(np.float32) / 255.0
            
        # 转换为torch张量
        if not isinstance(phase, torch.Tensor):
            phase = torch.from_numpy(phase).float()
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).float()
            
        sample = {'phase': phase, 'image': image}
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample


class SLMErrorCorrectionModel(nn.Module):
    """
    SLM误差校正模型
    基于现有的光学神经网络模块构建
    """
    def __init__(self, phase_size, image_size, slm_params, camera_params):
        super(SLMErrorCorrectionModel, self).__init__()
        
        # SLM和相机参数
        self.slm_params = slm_params
        self.camera_params = camera_params


        """
        输入相位图案 → 相位调制器（SLM显示）→ 光传播 → SLM物理特性调制 → 光传播 → 相机接收        
        """
        # 创建光学系统模型
        self.optical_system = nn.Sequential(
            # 输入相位调制器
            optical_nn.PhaseModulator(phase_size, adaptive=True),
            
            # 光传播到SLM平面
            optical_nn.Propagation(
                distance=slm_params['propagation_distance'], 
                method=PropagationMethod.transferFunction
            ),
            
            # SLM物理特性模拟
            optical_nn.PhaseModulator(phase_size, adaptive=False),  # SLM的物理限制
            
            # 光从SLM传播到相机平面
            optical_nn.Propagation(
                distance=slm_params['to_camera_distance'],
                method=PropagationMethod.transferFunction
            ),
            
            # 相机接收光场
            optical_nn.CenterCrop(image_size)
        )
        
        # 误差校正网络
        self.error_correction = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Tanh()
        )
        
    def forward(self, phase_input):
        # 将相位输入应用到光学系统
        # 首先将相位设置到第一个相位调制器
        self.optical_system[0].phase.data = phase_input.squeeze() # 实现了_getitem_所以可以通过索引下标的方式来获取写入的值
        
        # 通过光学系统传播
        """
        # 其中每一个步骤里面都会有一个forward方法，这相当于：
        # step1 = self.optical_system[0].forward(input_wave)  # PhaseModulator
        # step2 = self.optical_system[1].forward(step1)        # Propagation
        # step3 = self.optical_system[2].forward(step2)        # PhaseModulator
        # step4 = self.optical_system[3].forward(step3)        # Propagation
        # step5 = self.optical_system[4].forward(step4)        # CenterCrop
        # optical_output = step5        
        """
        optical_output = self.optical_system(beams.PlaneWave(
            size=self.slm_params['input_size'],
            wave_length=self.slm_params['wavelength'],
            spacing=self.slm_params['pixel_size']
        ))
        
        # 获取强度分布
        intensity = optical_output.intensity
        
        # 应用误差校正
        corrected_intensity = intensity + self.error_correction(intensity.unsqueeze(0)).squeeze(0)
        
        return corrected_intensity


class SLMErrorCorrectionTrainer:
    """
    SLM误差校正训练器
    """
    def __init__(self, model, train_loader, val_loader, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
    def train(self, epochs=100, lr=0.001, save_path='model.pth'):
        # 定义损失函数和优化器
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            
            for batch in self.train_loader:
                phase = batch['phase'].to(self.device)
                target_image = batch['image'].to(self.device)
                
                # 前向传播
                output = self.model(phase)
                loss = criterion(output, target_image)
                
                # 反向传播和优化
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * phase.size(0)
            
            train_loss /= len(self.train_loader.dataset)
            
            # 验证阶段
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch in self.val_loader:
                    phase = batch['phase'].to(self.device)
                    target_image = batch['image'].to(self.device)
                    
                    output = self.model(phase)
                    loss = criterion(output, target_image)
                    
                    val_loss += loss.item() * phase.size(0)
            
            val_loss /= len(self.val_loader.dataset)
            
            print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), save_path)
                print(f'Model saved with validation loss: {best_val_loss:.6f}')
        
        return self.model


class SLMCameraController:
    """
    SLM和相机控制器，复用现有的设备控制代码
    """
    def __init__(self, slm_params=None, camera_params=None):
        self.slm_params = slm_params or {}
        self.camera_params = camera_params or {}
        
        # 初始化SLM和相机
        self.slm = None
        self.camera = None
        
    def initialize_devices(self):
        """初始化SLM和相机设备"""
        try:
            self.slm = HoloeyeSLM()
            print("SLM initialized successfully")
        except Exception as e:
            print(f"Failed to initialize SLM: {e}")
            
        try:
            self.camera = BaslerCamera()
            if 'exposure_time' in self.camera_params:
                self.camera.set_exposure(self.camera_params['exposure_time'])
            print("Camera initialized successfully")
        except Exception as e:
            print(f"Failed to initialize Camera: {e}")
    
    def capture_image(self, phase_pattern):
        """
        在SLM上显示相位图案并捕获相机图像
        
        Args:
            phase_pattern: 要显示在SLM上的相位图案
            
        Returns:
            捕获的图像
        """
        if self.slm is None or self.camera is None:
            raise RuntimeError("Devices not initialized. Call initialize_devices() first.")
            
        # 在SLM上显示相位图案
        self.slm.show(phase_pattern)
        
        # 等待SLM稳定
        import time
        time.sleep(self.slm_params.get('stabilization_time', 0.5))
        
        # 捕获图像
        image = self.camera.grabone()
        
        return image
    
    def close_devices(self):
        """关闭设备连接"""
        if self.camera is not None:
            self.camera.camera.Close()
            print("Camera closed")
            
        if self.slm is not None:
            self.slm = None
            print("SLM reference released")


def create_dataset_from_real_data(phase_dir, image_dir, output_dir, train_val_split=0.8):
    """
    从实际数据创建数据集
    
    Args:
        phase_dir: 相位图目录
        image_dir: 相机图像目录
        output_dir: 输出目录
        train_val_split: 训练验证集分割比例
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'val'), exist_ok=True)
    
    # 获取文件列表
    phase_files = sorted([f for f in os.listdir(phase_dir) if f.endswith('.npy') or f.endswith('.pt')])
    image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.npy') or f.endswith('.pt') or f.endswith('.tiff')])
    
    # 确保文件一一对应
    assert len(phase_files) == len(image_files), "相位图和图像数量不匹配"
    
    # 分割训练集和验证集
    num_samples = len(phase_files)
    num_train = int(num_samples * train_val_split)
    
    # 处理训练集
    for i in range(num_train):
        phase_path = os.path.join(phase_dir, phase_files[i])
        image_path = os.path.join(image_dir, image_files[i])
        
        # 加载并保存到训练目录
        phase = np.load(phase_path) if phase_files[i].endswith('.npy') else torch.load(phase_path).numpy()
        
        if image_files[i].endswith('.npy'):
            image = np.load(image_path)
        elif image_files[i].endswith('.pt'):
            image = torch.load(image_path).numpy()
        else:  # .tiff
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            image = image.astype(np.float32) / 255.0
            
        np.save(os.path.join(output_dir, 'train', f'phase_{i}.npy'), phase)
        np.save(os.path.join(output_dir, 'train', f'image_{i}.npy'), image)
    
    # 处理验证集
    for i in range(num_train, num_samples):
        phase_path = os.path.join(phase_dir, phase_files[i])
        image_path = os.path.join(image_dir, image_files[i])
        
        # 加载并保存到验证目录
        phase = np.load(phase_path) if phase_files[i].endswith('.npy') else torch.load(phase_path).numpy()
        
        if image_files[i].endswith('.npy'):
            image = np.load(image_path)
        elif image_files[i].endswith('.pt'):
            image = torch.load(image_path).numpy()
        else:  # .tiff
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            image = image.astype(np.float32) / 255.0
            
        np.save(os.path.join(output_dir, 'val', f'phase_{i-num_train}.npy'), phase)
        np.save(os.path.join(output_dir, 'val', f'image_{i-num_train}.npy'), image)
    
    print(f"数据集创建完成: {num_train} 训练样本, {num_samples-num_train} 验证样本")