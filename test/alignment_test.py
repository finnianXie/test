import unittest
import alignment
import utils
import torch
import cv2

class MyTestCase(unittest.TestCase):
    def test_spots(self):
        image = alignment.spots((1080, 1920), pad=80)
        utils.show_image(image)

    def test_rect(self):
        image = alignment.rectangles((1040, 1840), pad=0, edge=80)
        utils.show_image(image)

    def test_alignment(self):
        image_size = (960, 1760)
        target = alignment.rectangles(image_size, edge=40,pad=200)/255
        target = torch.tensor(target, dtype=torch.float)

        #binary
        # image = cv2.imread('e40_115mm.tiff', 0)
        # image = cv2.flip(image, 1)
        # clahe = cv2.createCLAHE(clipLimit=10, tileGridSize=(10, 10))
        # a, im = cv2.threshold(image, 90, 255, cv2.THRESH_BINARY)
        # image = torch.from_numpy(im/255).float()

        #original
        image = cv2.imread('test/e40_115mm.tiff', 0) / 255
        image = cv2.flip(image, 1)
        image = torch.tensor(image, dtype=torch.float)

        # [0.9774, -0.0086, -0.0137],
        # [0.0259, 0.6067, -0.0642]

        # [0.9728, -0.0081, -0.0055],
        # [0.0189, 0.6042, -0.0613]

        theta = torch.tensor([
            [0.9728, -0.0081, -0.0055],
            [0.0189, 0.6042, -0.0613]
        ], dtype=torch.float)

        transformed, theta = alignment.align(image, target, init_theta=theta, iteration=100, lr=5e-4)
        utils.show_intensity(transformed)

    def test_alignment_spots(self):
        image_size = (960, 1760)
        #target = alignment.spots(image_size, pad=150, pitch=10, radius=2)/255
        target = alignment.rectangles(image_size, pitch=12, edge=2, pad=60)/255
        target = torch.tensor(target, dtype=torch.float)

        #binary
        # image = cv2.imread('e40_115mm.tiff', 0)
        # image = cv2.flip(image, 1)
        # clahe = cv2.createCLAHE(clipLimit=10, tileGridSize=(10, 10))
        # a, im = cv2.threshold(image, 90, 255, cv2.THRESH_BINARY)
        # image = torch.from_numpy(im/255).float()

        #original
        image = cv2.imread('rec_p12_e2_60.tiff', 0) / 255
        image = cv2.flip(image, 1)
        image = torch.tensor(image, dtype=torch.float)

        # [0.9774, -0.0086, -0.0137],
        # [0.0259, 0.6067, -0.0642]

        # [0.9728, -0.0081, -0.0055],
        # [0.0189, 0.6042, -0.0613]
        #
        # [0.9788, -0.0118, -0.0050],
        # [0.0233, 0.6168, -0.0385]
        theta = torch.tensor([
            [0.9788, -0.0118, -0.0050],
            [0.0233, 0.6168, -0.0385]
        ], dtype=torch.float)

        transformed, theta = alignment.align(image, target, init_theta=theta, iteration=200, lr=1e-3)
        utils.show_intensity(transformed, 'transformed')
        utils.show_intensity(target,'target')

    def test_large_size_difference(self):
        """
        测试处理大尺寸差异的图像对齐
        """
        # 创建一个大尺寸图像 (模拟4608x5328)
        large_image = torch.randn(4608, 5328)
        
        # 创建一个小尺寸目标图像 (模拟960x1760)
        small_target = torch.randn(960, 1760)
        
        print(f"输入图像尺寸: {large_image.shape}")
        print(f"目标图像尺寸: {small_target.shape}")
        print(f"尺寸比例: {large_image.shape[0]/small_target.shape[0]:.2f}x, {large_image.shape[1]/small_target.shape[1]:.2f}x")
        
        # 测试1: 使用预缩放的align函数
        print("\n测试1: 使用预缩放的align函数")
        try:
            transformed1, theta1 = alignment.align(large_image, small_target, iteration=10, resize_input=True)
            print(f"成功! 输出尺寸: {transformed1.shape}")
            print(f"变换矩阵:\n{theta1}")
        except Exception as e:
            print(f"失败: {e}")
        
        # 测试2: 使用多尺度对齐
        print("\n测试2: 使用多尺度对齐")
        try:
            transformed2, theta2 = alignment.align_multi_scale(large_image, small_target, iteration=5, scales=[0.25, 0.5, 1.0])
            print(f"成功! 输出尺寸: {transformed2.shape}")
            print(f"变换矩阵:\n{theta2}")
        except Exception as e:
            print(f"失败: {e}")

if __name__ == '__main__':
    unittest.main()
