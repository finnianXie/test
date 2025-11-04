import torch
import math
from beams import Screen, WaveField
import warnings

"""
- 基础调制器 ( Modulator )：

- 最简单的调制器，实际上不改变输入光场
- 相位调制器 ( PhaseModulator )：

- 对输入光场施加相位变化： u_in * phase
- 在光学神经网络中，这是最核心的组件之一
- 球面透镜 ( SphericalLens )：

- 实现球面透镜的相位调制功能
- 相位函数： exp(-1j * k / (2 * f) * r²)
- 圆形掩模 ( CircleMask ) 和 环形掩模 ( AnnualMask )：

- 通过二进制掩模控制光通过的区域
- 随机相位调制器 ( RandomPhase )：

- 添加随机相位，常用于散斑图生成或光学加密
"""
class Modulator:
    def __init__(self):
        pass

    def modulate(self, input: WaveField):
        return input
        pass


class PhaseModulator:
    def __init__(self):
        pass

    def modulate(self, u_in: WaveField, phase):
        return u_in * phase


class RandomPhase:
    def modulate(self, u_in: WaveField, scale_factor=5, weight=1, mode='bilinear'):
        small_grid = torch.Size([u_in.grid[0] // scale_factor, u_in.grid[1] // scale_factor])
        small_r = torch.rand(small_grid).unsqueeze(dim=0).unsqueeze(dim=1)
        phase = torch.nn.functional.interpolate(small_r, size=u_in.grid, mode=mode)
        phase = (phase - 0.5) * weight
        phase = torch.exp(1j * phase * 2 * math.pi)
        u_in.complex_amplitude *= phase.squeeze(dim=1).squeeze(dim=0)
        return u_in


class SphericalLens:
    def __init__(self, focal_length):
        self.focal_length = focal_length

    def modulate_function(self, k, r_square):
        return torch.exp(-1j * k / (2 * self.focal_length) * r_square)

    def modulate(self, u_in: WaveField):
        phase = self.modulate_function(u_in.k, u_in.r_square)
        u_in.complex_amplitude = u_in.complex_amplitude * phase
        return u_in


class CircleMask:
    def __init__(self, radius, center=(0, 0)):
        self.radius = radius
        self.circle_center = center
        self.bias_x = center[0]
        self.bias_y = center[1]
        self.mask = None

    def modulate(self, u_in: WaveField):
        self.generate_mask(u_in)
        u_in.complex_amplitude = u_in.complex_amplitude * self.mask
        return u_in

    def generate_mask(self, screen: Screen):
        x, y = screen.coordinates
        x = x - self.bias_x
        y = y - self.bias_y
        self.mask = (x ** 2 + y ** 2) <= (self.radius ** 2)
        return self.mask


class AnnualMask:
    def __init__(self, radius, obstruction, bias=(0, 0)):
        self.radius = radius
        self.obstrction = obstruction
        self.bias_x = bias[0]
        self.bias_y = bias[1]
        self.mask = None

    def modulate(self, u_in: WaveField):
        if self.mask is None:
            if self.radius > u_in.width:
                warnings.warn('radius is larger than the screen width!', Warning)
            x, y = u_in.coordinates
            x = x - self.bias_x
            y = y - self.bias_y
            self.mask = ((x ** 2 + y ** 2) <= (self.radius ** 2)) \
                        * ((x ** 2 + y ** 2) >= (self.obstrction ** 2))
        u_in.complex_amplitude = u_in.complex_amplitude * self.mask
        return u_in

# class RectangleMask:
