import torch
import cv2
import alignment
import utils

# 测试不同尺寸图像的对齐
def test_size_difference():
    # 创建一个大尺寸图像 (模拟您的4608x5328图像)
    large_image = torch.randn(4608, 5328)
    
    # 创建一个小尺寸目标图像 (模拟您的960x1760图像)
    small_target = torch.randn(960, 1760)
    
    print(f"输入图像尺寸: {large_image.shape}")
    print(f"目标图像尺寸: {small_target.shape}")
    print(f"尺寸比例: {large_image.shape[0]/small_target.shape[0]:.2f}x, {large_image.shape[1]/small_target.shape[1]:.2f}x")
    
    # 测试1: 使用原始align函数
    print("\n测试1: 使用原始align函数 (resize_input=True)")
    try:
        transformed1, theta1 = alignment.align(large_image, small_target, iteration=10, resize_input=True)
        print(f"成功! 输出尺寸: {transformed1.shape}")
        print(f"变换矩阵:\n{theta1}")
    except Exception as e:
        print(f"失败: {e}")
    
    # 测试2: 使用多尺度对齐
    print("\n测试2: 使用多尺度对齐")
    try:
        transformed2, theta2 = alignment.align_multi_scale(large_image, small_target, iteration=10, scales=[0.25, 0.5, 1.0])
        print(f"成功! 输出尺寸: {transformed2.shape}")
        print(f"变换矩阵:\n{theta2}")
    except Exception as e:
        print(f"失败: {e}")
    
    # 测试3: 使用原始align函数但不预缩放
    print("\n测试3: 使用原始align函数 (resize_input=False)")
    try:
        transformed3, theta3 = alignment.align(large_image, small_target, iteration=10, resize_input=False)
        print(f"成功! 输出尺寸: {transformed3.shape}")
        print(f"变换矩阵:\n{theta3}")
    except Exception as e:
        print(f"失败: {e}")

if __name__ == "__main__":
    test_size_difference()