"""
SLM误差校正系统使用示例
"""

import torch
import numpy as np
import os
import matplotlib.pyplot as plt

# 导入我们创建的模块
from slm_error_correction import (
    SLMErrorCorrectionDataset, 
    SLMErrorCorrectionModel, 
    SLMErrorCorrectionTrainer,
    SLMCameraController,
    create_dataset_from_real_data
)

# 定义SLM和相机参数
SLM_PARAMS = {
    'resolution': (1920, 1080),  # SLM分辨率
    'pixel_size': 8e-6,          # 像素大小(米)
    'wavelength': 632e-9,        # 波长(米)
    'propagation_distance': 0,   # SLM内部传播距离(米)
    'to_camera_distance': 0.2,   # SLM到相机的距离(米)
    'input_size': (1080, 1920),  # 输入光场大小
    'stabilization_time': 0.5    # SLM稳定时间(秒)
}

CAMERA_PARAMS = {
    'resolution': (1920, 1080),   # 相机分辨率
    'pixel_size': 5e-6,           # 相机像素大小(米)
    'exposure_time': 100          # 曝光时间(微秒)
}

def train_model_example():
    """
    训练模型示例
    """
    # 确保数据目录存在
    os.makedirs('data/train/phases', exist_ok=True)
    os.makedirs('data/train/images', exist_ok=True)
    os.makedirs('data/val/phases', exist_ok=True)
    os.makedirs('data/val/images', exist_ok=True)
    
    # 假设已经有准备好的数据集
    train_dataset = SLMErrorCorrectionDataset(
        phase_dir='data/train/phases',
        image_dir='data/train/images'
    )
    
    val_dataset = SLMErrorCorrectionDataset(
        phase_dir='data/val/phases',
        image_dir='data/val/images'
    )
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=4, shuffle=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=4, shuffle=False
    )
    
    # 创建模型
    model = SLMErrorCorrectionModel(
        phase_size=(1080, 1920),
        image_size=(960, 1280),
        slm_params=SLM_PARAMS,
        camera_params=CAMERA_PARAMS
    )
    
    # 创建训练器并训练模型
    trainer = SLMErrorCorrectionTrainer(model, train_loader, val_loader)
    trained_model = trainer.train(epochs=50, lr=0.001, save_path='slm_error_model.pth')
    
    return trained_model

def real_time_correction_example():
    """
    实时校正示例
    """
    # 初始化设备控制器
    controller = SLMCameraController(SLM_PARAMS, CAMERA_PARAMS)
    controller.initialize_devices()
    
    # 加载训练好的模型
    model = SLMErrorCorrectionModel(
        phase_size=(1080, 1920),
        image_size=(960, 1280),
        slm_params=SLM_PARAMS,
        camera_params=CAMERA_PARAMS
    )
    model.load_state_dict(torch.load('slm_error_model.pth'))
    model.eval()
    
    # 示例：校正一个相位图案
    example_phase = np.load('example_phase.npy')  # 加载示例相位图案
    
    with torch.no_grad():
        # 将相位转换为torch张量
        phase_tensor = torch.from_numpy(example_phase).float()
        
        # 通过模型预测校正后的强度分布
        corrected_intensity = model(phase_tensor)
        
        # 将校正后的相位显示在SLM上
        # 这里可能需要进一步处理，例如提取校正后的相位
        corrected_phase = model.optical_system[0].phase.data.cpu().numpy()
        
        # 显示校正后的相位
        controller.slm.show(corrected_phase)
        
        # 捕获校正后的图像
        corrected_image = controller.capture_image(corrected_phase)
        
        # 显示结果
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 3, 1)
        plt.title('Original Phase')
        plt.imshow(example_phase, cmap='gray')
        
        plt.subplot(1, 3, 2)
        plt.title('Corrected Phase')
        plt.imshow(corrected_phase, cmap='gray')
        
        plt.subplot(1, 3, 3)
        plt.title('Corrected Image')
        plt.imshow(corrected_image, cmap='gray')
        
        plt.tight_layout()
        os.makedirs('results', exist_ok=True)  # 确保结果目录存在
        plt.savefig('results/correction_result.png')
        plt.show()
    
    # 关闭设备
    controller.close_devices()

def create_dataset_example():
    """
    创建数据集示例
    """
    # 确保原始数据目录存在
    phase_dir = 'raw_data/phases'  # 包含50张相位图
    image_dir = 'raw_data/images'  # 包含对应的50张相机图像
    
    os.makedirs(phase_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)
    
    # 创建数据集
    create_dataset_from_real_data(
        phase_dir=phase_dir,
        image_dir=image_dir,
        output_dir='processed_data',
        train_val_split=0.8
    )

def evaluate_model_example():
    """
    评估模型性能示例
    """
    # 确保验证数据目录存在
    os.makedirs('processed_data/val', exist_ok=True)
    
    # 加载验证数据集
    val_dataset = SLMErrorCorrectionDataset(
        phase_dir='processed_data/val',
        image_dir='processed_data/val'
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=False
    )
    
    # 加载训练好的模型
    model = SLMErrorCorrectionModel(
        phase_size=(1080, 1920),
        image_size=(960, 1280),
        slm_params=SLM_PARAMS,
        camera_params=CAMERA_PARAMS
    )
    model.load_state_dict(torch.load('slm_error_model.pth'))
    model.eval()
    
    # 评估模型
    criterion = torch.nn.MSELoss()
    total_loss = 0.0
    
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            phase = batch['phase']
            target_image = batch['image']
            
            # 预测
            output = model(phase)
            loss = criterion(output, target_image)
            
            total_loss += loss.item()
            
            # 可视化一些结果
            if i < 5:  # 只显示前5个结果
                plt.figure(figsize=(15, 5))
                
                plt.subplot(1, 3, 1)
                plt.title('Target Image')
                plt.imshow(target_image.squeeze().numpy(), cmap='gray')
                
                plt.subplot(1, 3, 2)
                plt.title('Predicted Image')
                plt.imshow(output.squeeze().numpy(), cmap='gray')
                
                plt.subplot(1, 3, 3)
                plt.title('Difference')
                diff = np.abs(target_image.squeeze().numpy() - output.squeeze().numpy())
                plt.imshow(diff, cmap='hot')
                plt.colorbar()
                
                plt.tight_layout()
                os.makedirs('results', exist_ok=True)  # 确保结果目录存在
                plt.savefig(f'results/evaluation_result_{i}.png')
                plt.close()
    
    avg_loss = total_loss / len(val_loader)
    print(f'Average MSE on validation set: {avg_loss:.6f}')
    
    return avg_loss

if __name__ == "__main__":
    # 选择要运行的示例
    print("SLM误差校正系统示例")
    print("1. 创建数据集")
    print("2. 训练模型")
    print("3. 评估模型")
    print("4. 实时校正")
    
    choice = input("请选择要运行的示例 (1-4): ")
    
    if choice == "1":
        create_dataset_example()
    elif choice == "2":
        train_model_example()
    elif choice == "3":
        evaluate_model_example()
    elif choice == "4":
        real_time_correction_example()
    else:
        print("无效选择")