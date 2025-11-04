import cv2
import numpy as np
from torch.nn import functional as F
import torch

import utils


def spots(size=(600, 800), pad=90, pitch=100, radius=20):
    """
    生成斑点图案，用于光学系统校准
    
    参数:
        size: 图像尺寸 (height, width)
        pad: 边缘填充大小
        pitch: 斑点之间的间距
        radius: 斑点半径
    
    返回:
        生成的斑点图案 (numpy数组)
    """
    # 创建黑色背景图像
    image = np.zeros(size, dtype=np.uint8)
    
    # 计算斑点在x和y方向上的位置
    x = np.arange(pad + radius, size[1] - pad + radius + 1, pitch)
    y = np.arange(pad + radius, size[0] - pad + radius + 1, pitch)
    
    # 在每个位置绘制圆形斑点
    for i in range(len(x)):
        for j in range(len(y)):
            cv2.circle(image, (x[i], y[j]), radius=radius, color=255, thickness=-1)
    return image


def rectangles(size=(800, 800), pad=0, edge=20, pitch=80, board=False):
    """
    生成棋盘格矩形图案，用于光学系统校准
    
    参数:
        size: 图像尺寸 (height, width)
        pad: 边缘填充大小
        edge: 矩形边长
        pitch: 矩形中心之间的间距
        board: 是否绘制外边框
    
    返回:
        生成的棋盘格图案 (numpy数组)
    """
    # 创建黑色背景图像
    image = np.zeros(size, dtype=np.uint8)
    
    # 计算矩形在x和y方向上的位置
    x = np.arange(pad, size[1] - pad, pitch)
    y = np.arange(pad, size[0] - pad, pitch)
    
    # 生成棋盘格图案：奇偶行交替绘制矩形
    for j in range(len(y)):
        # 奇偶行起始位置不同，形成棋盘格效果
        if j % 2 == 0:
            start = 0
        else:
            start = 1
        
        # 每隔一个位置绘制矩形
        for i in range(start, len(x), 2):
            cv2.rectangle(image, (x[i], y[j]), (x[i] + edge, y[j] + edge), color=255, thickness=-1)
    
    # 如果需要，绘制外边框
    if board:
        cv2.rectangle(image, (x[0], y[0]),(x[-1], y[-1]), color=255, thickness=2)
    return image


def align(image, target, init_theta=None, iteration=50, lr=1e-3, resize_input=True):
    """
    通过优化仿射变换参数实现图像对齐
    
    参数:
        image: 需要对齐的输入图像
        target: 目标图像
        init_theta: 初始仿射变换矩阵 (可选)
        iteration: 优化迭代次数
        lr: 学习率
        resize_input: 是否在变换前将输入图像缩放到与目标图像相近的尺寸
    
    返回:
        transformed: 对齐后的图像
        theta: 优化后的仿射变换矩阵
    """
    # 如果需要，先将输入图像缩放到与目标图像相近的尺寸
    if resize_input and (image.shape[0] != target.shape[0] or image.shape[1] != target.shape[1]):
        # 计算缩放比例，使图像尺寸与目标尺寸相近
        scale_y = target.shape[0] / image.shape[0]
        scale_x = target.shape[1] / image.shape[1]
        
        # 使用双线性插值缩放图像
        image_resized = F.interpolate(
            image.unsqueeze(0).unsqueeze(0), 
            size=(target.shape[0], target.shape[1]), 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0).squeeze(0)
        
        print(f"图像已从 {image.shape} 缩放到 {image_resized.shape}")
        image = image_resized
        
        # 如果提供了初始变换矩阵，需要相应调整
        if init_theta is not None:
            # 调整初始变换矩阵以考虑预缩放
            init_theta = init_theta.clone()
            init_theta[0, 0] *= scale_x  # 调整x方向缩放
            init_theta[1, 1] *= scale_y  # 调整y方向缩放
    
    # 初始化仿射变换矩阵 (2×3矩阵)
    # [s_x*cos(θ), -s_y*sin(θ), t_x]
    # [s_x*sin(θ),  s_y*cos(θ), t_y]
    # 其中s_x, s_y是缩放因子，θ是旋转角度，t_x, t_y是平移量
    theta = torch.tensor([
        [1, 0, 0.0],  # x方向：不缩放、不旋转、不平移
        [0, 1, 0.0]   # y方向：不旋转、不缩放、不平移
    ], dtype=torch.float, requires_grad=True)
    
    # 如果提供了初始变换矩阵，使用其数据初始化
    if init_theta is not None:
        theta.data = init_theta.data

    # 使用随机梯度下降优化器优化变换矩阵参数
    #optimizer = torch.optim.Adam([theta], lr=lr)  # 可选的Adam优化器
    optimizer = torch.optim.SGD([theta], lr=lr)
    
    # 使用均方误差作为损失函数
    criterion = torch.nn.MSELoss()

    # 迭代优化过程
    for i in range(iteration):
        optimizer.zero_grad()  # 清除之前的梯度

        # 应用仿射变换
        transformed = affine_transform(image, target, theta)
        
        # 计算损失：变换后的图像与目标图像之间的均方误差
        # view(-1)将图像展平为一维向量，便于计算整体误差
        loss = criterion(transformed.view(-1), target.view(-1))

        # 每20次迭代显示一次中间结果
        if i % 20 == 0:
            # 创建RGB图像：红色通道=目标图像，绿色通道=变换后图像，蓝色通道=0
            color = torch.stack([target, transformed, torch.zeros(target.shape)], dim=2)
            # utils.show_intensity(color, str(i))
            print(theta)  # 打印当前变换矩阵
            print("loss: " + str(loss.item()))  # 打印当前损失值

        loss.backward()  # 反向传播计算梯度
        optimizer.step()  # 更新变换矩阵参数

    return transformed, theta


def align_multi_scale(image, target, init_theta=None, iteration=50, lr=1e-3, scales=[1.0, 0.5, 0.25]):
    """
    多尺度图像对齐，处理极端尺寸差异的图像
    
    参数:
        image: 需要对齐的输入图像
        target: 目标图像
        init_theta: 初始仿射变换矩阵 (可选)
        iteration: 每个尺度的优化迭代次数
        lr: 学习率
        scales: 多尺度缩放因子列表，从粗到精
    
    返回:
        transformed: 对齐后的图像
        theta: 优化后的仿射变换矩阵
    """
    # 初始化变换矩阵
    if init_theta is None:
        theta = torch.tensor([
            [1, 0, 0.0],
            [0, 1, 0.0]
        ], dtype=torch.float, requires_grad=True)
    else:
        theta = init_theta.clone().detach().requires_grad_(True)
    
    # 从粗尺度到精尺度逐步优化
    for scale in scales:
        # 缩放图像到当前尺度
        current_target_size = (int(target.shape[0] * scale), int(target.shape[1] * scale))
        current_image_size = (int(image.shape[0] * scale), int(image.shape[1] * scale))
        
        # 缩放目标图像
        if scale != 1.0:
            target_scaled = F.interpolate(
                target.unsqueeze(0).unsqueeze(0), 
                size=current_target_size, 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0).squeeze(0)
            
            image_scaled = F.interpolate(
                image.unsqueeze(0).unsqueeze(0), 
                size=current_image_size, 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0).squeeze(0)
        else:
            target_scaled = target
            image_scaled = image
        
        print(f"当前尺度: {scale}, 图像尺寸: {image_scaled.shape}, 目标尺寸: {target_scaled.shape}")
        
        # 在当前尺度上优化
        theta_scaled = theta.clone().detach().requires_grad_(True)
        optimizer = torch.optim.SGD([theta_scaled], lr=lr)
        criterion = torch.nn.MSELoss()
        
        for i in range(iteration):
            optimizer.zero_grad()
            
            # 应用仿射变换
            transformed = affine_transform(image_scaled, target_scaled, theta_scaled)
            
            # 计算损失
            loss = criterion(transformed.view(-1), target_scaled.view(-1))
            
            if i % 20 == 0:
                print(f"尺度 {scale}, 迭代 {i}, 损失: {loss.item()}")
            
            loss.backward()
            optimizer.step()
        
        # 更新变换矩阵
        theta = theta_scaled.clone().detach()
    
    # 在原始尺寸上进行最终优化
    print("在原始尺寸上进行最终优化...")
    theta_final = theta.clone().detach().requires_grad_(True)
    optimizer = torch.optim.SGD([theta_final], lr=lr*0.5)  # 使用较小的学习率
    criterion = torch.nn.MSELoss()
    
    for i in range(iteration):
        optimizer.zero_grad()
        
        transformed = affine_transform(image, target, theta_final)
        loss = criterion(transformed.view(-1), target.view(-1))
        
        if i % 20 == 0:
            print(f"最终优化, 迭代 {i}, 损失: {loss.item()}")
        
        loss.backward()
        optimizer.step()
    
    # 应用最终变换
    final_transformed = affine_transform(image, target, theta_final)
    
    return final_transformed, theta_final


def affine_transform(image, target, theta):
    """
    应用仿射变换到图像
    
    参数:
        image: 输入图像
        target: 目标图像 (用于确定输出尺寸)
        theta: 仿射变换矩阵 (2×3)
    
    返回:
        transformed: 变换后的图像
    """
    # 根据目标图像尺寸和变换矩阵生成采样网格
    # theta.unsqueeze(0)增加批次维度
    # target.unsqueeze(0).unsqueeze(0)增加批次和通道维度
    grid = F.affine_grid(theta.unsqueeze(0), target.unsqueeze(0).unsqueeze(0).size())
    
    # 使用网格采样对输入图像进行变换
    # image.unsqueeze(0).unsqueeze(0)增加批次和通道维度
    transformed = F.grid_sample(image.unsqueeze(0).unsqueeze(0), grid).squeeze(0).squeeze(0)
    return transformed
