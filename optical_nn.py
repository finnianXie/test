import warnings

import torch
import torchvision
from torch import nn
import torch.nn.functional as F
import beams
import propagation
from propagation import PropagationMethod
from beams import WaveField
import modulator
import utils


class SphericalLens(nn.Module):
    def __init__(self, focal_length, bias=False, **kwargs):
        super(SphericalLens, self).__init__(**kwargs)
        if bias:
            self.params = nn.ParameterDict({
                'focal_bias': nn.Parameter(torch.zeros(1, dtype=torch.float, requires_grad=True))
            })
            self.focal_length = self.params['focal_bias']
            nn.init.constant_(self.focal_length, focal_length)
        else:
            self.focal_length = focal_length

        self.lens = modulator.SphericalLens(self.focal_length)

    def forward(self, u_in: WaveField):
        return self.lens.modulate(u_in)


class CircleMask(nn.Module):
    def __init__(self, radius, center=(0, 0), **kwargs):
        super(CircleMask, self).__init__(**kwargs)
        self.radius = radius
        self.center = center
        self.Cmask = modulator.CircleMask(radius, center)

    def forward(self, u_in: WaveField):
        return self.Cmask.modulate(u_in)


class AnnularMask(nn.Module):
    def __init__(self, radius, obstruction, bias=(0, 0), **kwargs):
        super(AnnularMask, self).__init__(**kwargs)
        self.radius = radius
        self.obstruction = obstruction
        self.bias = bias
        self.Amask = modulator.AnnualMask(radius, obstruction, bias)

    def forward(self, u_in: WaveField):
        return self.Amask.modulate(u_in)


class Propagation(nn.Module):
    def __init__(self, distance, method=PropagationMethod.transferFunction, scalar=1, bias=False, **kwargs):
        super(Propagation, self).__init__(**kwargs)
        self.propagation_method = method
        self.scalar = scalar
        if bias:
            self.params = nn.ParameterDict({
                'distance_bias': nn.Parameter(torch.zeros(1, dtype=torch.float, requires_grad=True))
            })
            self.distance = self.params['distance_bias']
            nn.init.constant_(self.distance, distance)
        else:
            self.distance = distance

    def forward(self, u_in: WaveField):
        if self.propagation_method == PropagationMethod.transferFunction:
            return propagation.transferFunction(u_in, self.distance)
        elif self.propagation_method == PropagationMethod.oneStepFresnel:
            return propagation.oneStepFresnel(u_in, self.distance)
        elif self.propagation_method == PropagationMethod.twoStepFresnel:
            return propagation.twoStepFresnel(u_in, u_in.spacing * self.scalar, self.distance)
        elif self.propagation_method == PropagationMethod.angularSpectrum:
            return propagation.angularSpectrum(u_in, u_in.spacing * self.scalar, self.distance)
        else:
            raise ValueError('Propagation Method Error')


class ModulatorType:
    Phase = 1
    Amplitude = 2


class Modulator(nn.Module):
    def __init__(self, size, type: ModulatorType, init=None, adaptive=True, **kwargs):
        super(Modulator, self).__init__(**kwargs)
        if adaptive is True:
            self.modulation = nn.Parameter(torch.ones(size, requires_grad=True))
            if init is not None:
                self.modulation.data = init
        else:
            self.modulation = torch.ones(size)
            if init is not None:
                self.modulation = init
        self.modulation_size = self.modulation.size()[-2:]
        self.type = type

    def forward(self, u_in: WaveField):
        if u_in.grid > self.modulation_size:
            modulation = self.pad_modulation(u_in)
        else:
            modulation = self.modulation

        if self.type == ModulatorType.Phase:
            u_in.complex_amplitude *= torch.exp(1j * modulation)
        elif self.type == ModulatorType.Amplitude:
            u_in.complex_amplitude *= modulation
        return u_in

    def pad_modulation(self, u_in):
        hpad = u_in.grid[0] - self.modulation_size[0]
        vpad = u_in.grid[1] - self.modulation_size[1]
        top = round(hpad / 2)
        bottom = hpad - top
        left = round(vpad / 2)
        right = vpad - left
        padded = F.pad(self.modulation, pad=(left, right, top, bottom), mode="constant", value=0)
        return padded


class PhaseModulator(Modulator):
    def __init__(self, size, init_phase=None, adaptive=True, **kwargs):
        super(PhaseModulator, self).__init__(size, ModulatorType.Phase, init_phase, adaptive, **kwargs)
        self.phase = self.modulation


class AmplitudeModulator(Modulator):
    def __init__(self, size, init_amp=None, adaptive=True, **kwargs):
        super(AmplitudeModulator, self).__init__(size, ModulatorType.Amplitude, init_amp, adaptive, **kwargs)
        self.amplitude = self.modulation


class SpatialModulator(nn.Sequential):
    def __init__(self, size, init_phase=None, init_amp=None, adaptive=True, **kwargs):
        if init_phase is not None and init_amp is not None:
            assert init_amp.size() == init_phase.size()

        phase_modulate = PhaseModulator(size, init_phase, adaptive)
        amp_modulate = AmplitudeModulator(size, init_amp, adaptive)
        super(SpatialModulator, self).__init__(phase_modulate, amp_modulate)
        self.phase = phase_modulate.phase
        self.amplitude = amp_modulate.amplitude


class GaussianBeam(nn.Module):
    def __init__(self, distance, rayleigh_length, bias=False, center_bias=False, **kwargs):
        super(GaussianBeam, self).__init__(**kwargs)
        if bias:
            self.distance = nn.Parameter(torch.ones(1, requires_grad=True))
            self.reyleigh_length = nn.Parameter(torch.ones(1, requires_grad=True))
            nn.init.constant_(self.distance, distance)
            nn.init.constant_(self.reyleigh_length, rayleigh_length)
        else:
            self.distance = distance
            self.reyleigh_length = rayleigh_length
        if center_bias:
            self.center = nn.Parameter(torch.zeros(2, requires_grad=True))
        else:
            self.center = (0, 0)

    def forward(self, x):
        return beams.GaussianBeams(x.grid, z=self.distance, z_r=self.reyleigh_length,
                                   center=self.center, wave_length=x.wave_length, spacing=x.spacing)


class CenterCrop(nn.Module):
    def __init__(self, size, **kwargs):
        super(CenterCrop, self).__init__(**kwargs)
        self.size = size

    def forward(self, x):
        wave = WaveField(self.size, x.wave_length, x.spacing)
        crop = torchvision.transforms.CenterCrop(self.size)
        wave.complex_amplitude = crop(x.complex_amplitude)
        return wave


class WeightedSum(nn.Module):
    def __init__(self, size, **kwargs):
        super(WeightedSum, self).__init__(**kwargs)
        self.size = size
        self.weights = nn.Parameter(torch.rand(self.size).unsqueeze(-1).unsqueeze(-1), requires_grad=True)

    def forward(self, u_in: WaveField):
        w = torch.sigmoid(self.weights) + 1
        w = w / sum(w)
        result = torch.sum(w * u_in.intensity, dim=0)
        return result

def optimize(model, in_data, target, criterion=torch.nn.MSELoss(), lr=1, betas=(0.9, 0.9), iterations=100):

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.9), amsgrad=False)
    for i in range(iterations):
        # forward
        predict = model(in_data.copy())
        if type(predict) == WaveField:
            predict = predict.intensity
        loss = criterion(predict.view(-1), target.view(-1))
        if i % 5 == 0:
            print('loss:' + str(loss.item()))
        optimizer.zero_grad()
        # backward
        loss.backward(retain_graph=True)
        # temp = lens.focal_length
        optimizer.step()
        # for na, pa in model.named_parameters():
        #     if i % 5 == 0:
        #         print(na, pa)


def optimize_camera(model, in_data, target_fn, slm, lr=1, betas=(0.9, 0.9), iterations=100):
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=betas, amsgrad=False)
    for i in range(iterations):
        # forward
        predict = model(in_data.copy()).intensity
        loss = criterion(predict.view(-1), target_fn().view(-1))
        if i % 5 == 0:
            print('loss:' + str(loss.item()))
        optimizer.zero_grad()
        # backward
        loss.backward(retain_graph=True)
        # temp = lens.focal_length
        optimizer.step()
        # for na, pa in model.named_parameters():
        #     if i % 5 == 0:
        #         print(na, pa)


class PearsonLoss(nn.Module):
    def __init__(self):
        super(PearsonLoss, self).__init__()

    def Pearson_loss(self, x, y):
        x = x.view(-1)
        y = y.view(-1)
        c = torch.stack([x, y])
        c_zscore = c - torch.mean(c, dim=1).unsqueeze(1)
        num = (c_zscore[0] * c_zscore[1]).sum()
        den = c_zscore.pow(2).sum(dim=1)
        pearson = 1 - num / (den[0] * den[1]).sqrt()
        return pearson

    def forward(self, x, y):
        loss = self.Pearson_loss(x, y)
        return loss


class CosineLoss(nn.Module):
    def __init__(self):
        super(CosineLoss, self).__init__()

    def Cosine_loss(self, x, y):
        x = x.view(-1)
        y = y.view(-1)
        num = (x * y).sum()
        den = x.pow(2).sum().sqrt() * y.pow(2).sum().sqrt()
        cosine = 1 - num / den
        return cosine

    def forward(self, x, y):
        loss = self.Cosine_loss(x, y)
        return loss


class CosineL1Loss(nn.Module):
    def __init__(self, weight=0.1):
        super(CosineL1Loss,self).__init__()
        self.cos = CosineLoss()
        self.weight = weight

    def forward(self, x, y):
        l1 = -torch.sum(torch.abs(x))/torch.numel(x)
        loss = self.cos(x, y) + self.weight * l1
        return loss
