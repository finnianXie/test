import math
import torch
import copy

default_spacing = 6e-6
default_wavelength = 632e-9

"""
Screen类
- 作用 ：定义了一个二维屏幕/平面，作为光场的基础载体
- 主要属性 ：
  - grid ：网格尺寸（行×列）
  - size ：屏幕物理尺寸（米）
  - spacing ：像素间距（米）
  - coordinates ：笛卡尔坐标系统
  - coordinates_polar ：极坐标系统
  - frequency_domain ：频域坐标
"""
class Screen:
    def __init__(self, shape: torch.Size, spacing):
        self.grid = torch.Size(shape)  # rows cols // y x
        self.length = self.grid[0] * self.grid[1]
        self.size = torch.tensor(self.grid) * spacing
        self.width = self.size[1]   # units meters
        self.height = self.size[0]  # units meters

        self.spacing = spacing
        self.delta_fx = 1 / self.width
        self.delta_fy = 1 / self.height

        self._coordinates = None
        self._coordinates_polar = None
        self._frequency_domain = None
        self._r_square = None
        self._f_square = None

    @property
    def coordinates(self):
        if self._coordinates is None:
            x = torch.linspace(-self.width / 2, self.width / 2, self.grid[1])
            y = torch.linspace(-self.height / 2, self.height / 2, self.grid[0])
            self._coordinates = torch.meshgrid(x, y)
            self._coordinates = [self._coordinates[0].T, self._coordinates[1].T]
        return self._coordinates

    @property
    def coordinates_polar(self):
        if self._coordinates_polar is None:
            x, y = self.coordinates
            r = torch.sqrt(self.r_square)  # radian
            theta = torch.atan2(y, x)  # angle
            self._coordinates_polar = [r, theta]
        return self._coordinates_polar

    @property
    def frequency_domain(self):
        if self._frequency_domain is None:
            fX = 1 / self.spacing * torch.linspace(-1 / 2, 1 / 2, self.grid[1])
            fY = 1 / self.spacing * torch.linspace(-1 / 2, 1 / 2, self.grid[0])
            self._frequency_domain = torch.meshgrid(fX, fY)
            self._frequency_domain = [self._frequency_domain[0].T, self._frequency_domain[1].T]
        return self._frequency_domain

    @property
    def r_square(self):
        if self._r_square is None:
            x, y = self.coordinates
            self._r_square = (x ** 2 + y ** 2)
        return self._r_square

    @property
    def f_square(self):
        if self._f_square is None:
            fx, fy = self.frequency_domain
            self._f_square = fx ** 2 + fy ** 2
        return self._f_square

"""
WaveField类（继承自Screen）
- 作用 ：表示光场，是所有光束类型的基础类
- 主要属性 ：
  - complex_amplitude ：复振幅（光场的核心属性）
  - intensity ：光强度（复振幅的绝对值）
  - phase ：相位（复振幅的相位角）
  - wave_length ：波长
  - k ：波数（2π/波长）
"""
class WaveField(Screen):
    def __init__(self, shape: torch.Size, wave_length, spacing):
        super(WaveField, self).__init__(shape, spacing)
        self.wave_length = wave_length
        # k is wave number
        self.k = 2 * math.pi / self.wave_length

        self._complex_amplitude = None

    @property
    def complex_amplitude(self):
        return self._complex_amplitude

    @complex_amplitude.setter
    def complex_amplitude(self, complex_amplitude):
        if not torch.is_complex(complex_amplitude):
            raise TypeError('data is not complex')
        if complex_amplitude.shape[-2: ] != self.grid:
            raise ValueError('data size is not match')
        self._complex_amplitude = complex_amplitude

    @property
    def intensity(self):
        return torch.abs(self.complex_amplitude)

    @property
    def phase(self):
        return torch.angle(self.complex_amplitude)

    def copy(self):
        return copy.deepcopy(self)

"""
- PlaneWave（平面波） ：

- 描述平面光波，波前是平面
- 参数：传播角度、振幅、波长等
- 应用：模拟平行光、激光束等
- SphericalWave（球面波） ：

- 描述球面光波，波前是球面
- 参数：传播距离、中心点、振幅等
- 应用：模拟点光源发出的光
- GaussianBeams（高斯光束） ：

- 描述高斯分布的光束
- 参数：传播距离、瑞利长度、中心点等
- 应用：模拟激光器输出的高斯光束
"""
class PlaneWave(WaveField):
    def __init__(self, shape, batch_size=1, angle_z=0., angle_xy=2*math.pi, amplitude=1.,
                 wave_length=default_wavelength, spacing=default_spacing):
        super(PlaneWave, self).__init__(shape, wave_length, spacing)
        if batch_size > 1:
            if (type(angle_z) is int or type(angle_z) is float):
                angle_z = torch.zeros(batch_size)
            if type(angle_z) is list:
                angle_z = torch.tensor(angle_z)

        elif batch_size == 1:
            angle_z = torch.tensor([angle_z])
        if angle_z.numel() != batch_size:
            raise Exception('parameters do not match batch_size!')
        angle_xy = [angle_xy] if type(angle_xy) != list else angle_xy
        self.amplitude = amplitude
        self.angle_z = angle_z
        r, theta = self.coordinates_polar
        theta = torch.stack([theta] * batch_size)
        r = torch.stack([r] * batch_size)
        self.kt = self.k * torch.sin(self.angle_z).unsqueeze(1).unsqueeze(1)
        self.bias = torch.Tensor(angle_xy).unsqueeze(1).unsqueeze(1)
        tt = torch.exp(1j * self.kt * r * torch.cos(theta-self.bias))
        self.complex_amplitude = self.amplitude * tt


class SphericalWave(WaveField):
    def __init__(self, shape, batch_size=1, amplitude=1., z=1., center=(0, 0),
                 wave_length=default_wavelength, spacing=default_spacing):
        super(SphericalWave, self).__init__(shape, wave_length, spacing)
        z = [z] if type(z) != list else z
        if len(z) != batch_size:
            raise Exception('parameter z do not match batch_size!')
        self.amplitude = amplitude
        self.center = torch.tensor(center)
        x, y = self.coordinates
        x = torch.stack([x] * batch_size)
        y = torch.stack([y] * batch_size)
        z = torch.Tensor(z).unsqueeze(1).unsqueeze(1) ** 2
        r = torch.sqrt((x-self.center[0])**2 + (y-self.center[1])**2 + z)
        tt = torch.exp(1j * torch.cos(self.k * r))
        self.complex_amplitude = self.amplitude/r * tt


class GaussianBeams(WaveField):
    def __init__(self, shape, batch_size=1, amplitude=1., z=1, z_r=1, center=(0, 0),
                 wave_length=default_wavelength, spacing=default_spacing):
        super(GaussianBeams, self).__init__(shape, wave_length, spacing)
        z = [z] if type(z) != list else z
        if len(z) != batch_size:
            raise Exception('parameter z do not match batch_size!')
        z_r = [z_r] if type(z_r) != list else z_r
        if len(z_r) != batch_size:
            raise Exception('parameter z_r do not match batch_size!')
        self.amplitude = amplitude
        self.center = torch.tensor(center)
        x, y = self.coordinates
        r_square = (x - self.center[0])**2 + (y-self.center[1])**2
        r_square = torch.stack([r_square] * batch_size)
        z = torch.Tensor(z)
        z_r = torch.Tensor(z_r)
        self.z = z
        self.z_r = z_r
        q = z + 1j * z_r
        self.w0 = torch.sqrt(z_r * self.wave_length / math.pi)
        self.curvature_radius = z * (1 + (z_r/z)**2)
        self.beam_radius = self.w0 * torch.sqrt(1 + (z/z_r)**2)
        # self.self.z_r = z / torch.sqrt((self.beam_radius/self.w0)**2 - 1)
        temp = (-0.5j * self.k / q).unsqueeze(1).unsqueeze(1)
        ee = torch.exp((-0.5j * self.k / q).unsqueeze(1).unsqueeze(1) * r_square)
        self.complex_amplitude = self.amplitude * torch.conj(ee)


class NondiffractingBeams(WaveField):
    """generate a non-diffracting beams using N collimated light one same ring"""
    def __init__(self, shape=(300, 400), coefficients=torch.ones(10),
                 lambda_t=1e-3, wave_length=default_wavelength, spacing=default_spacing):
        super(NondiffractingBeams, self).__init__(shape, wave_length, spacing)
        coefficients = [coefficients] if type(coefficients) != list else coefficients
        self.lambda_t = lambda_t
        self.coefficients = []
        for coefficient in coefficients:
            self.coefficients.append(coefficient)
        self.k_t = 2 * math.pi / self.lambda_t
        # total number of bases
        self.nb_samples = []
        for coefficient in self.coefficients:
            self.nb_samples.append(coefficient.numel())
        self.r, self.theta = self.coordinates_polar
        self._base = None

    @property
    def base(self):
        if self._base is None:
            self._base = []
            for nb_sample in self.nb_samples:
                sampled = torch.arange(nb_sample) / nb_sample * 2 * math.pi
                bias = torch.tile(sampled, (self.length, 1))
                temp_base = self.theta.reshape((-1, 1)) - bias
                temp_base = self.k_t * self.r.reshape((-1, 1)) * torch.cos(temp_base)
                self._base.append(torch.exp(temp_base * 1j))
        return self._base

    @property
    def complex_amplitude(self):
        """
        complex amplitude = sum of linear combination of base column = base*coefficient
        """
        if self._complex_amplitude is None:
            self._complex_amplitude = []
            for i in range(len(self.coefficients)):
                H = self.base[i].matmul(self.coefficients[i])
                self._complex_amplitude.append(H.reshape(self.grid))
        return torch.stack(self._complex_amplitude)

    @complex_amplitude.setter
    def complex_amplitude(self, complex_amplitude):
        if not torch.is_complex(complex_amplitude):
            raise TypeError('data is not complex')
        if complex_amplitude.shape != self.grid:
            raise ValueError('data size is not match')
        self._complex_amplitude = complex_amplitude
