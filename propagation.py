import torch
import numpy as np
import math
import utils
from beams import WaveField
from enum import Enum
import warnings


class PropagationMethod(Enum):
    transferFunction = 'tf'
    oneStepFresnel = 'of'
    twoStepFresnel = 'tf'
    angularSpectrum = 'asm'


def oneStepFresnel(input:WaveField, distance):
    """
    only support square input
    Args:
        input (WaveField):
        distance (float):

    Returns:

    """
    out_spacing = input.wave_length * distance / input.width
    output = WaveField(input.grid, wave_length=input.wave_length, spacing=out_spacing)
    A = 1/(1j * output.wave_length * distance)
    kz = output.k/(2*distance)
    B = torch.exp(1j * kz * output.r_square)
    C = utils.fft2(input.complex_amplitude * torch.exp(1j * kz * input.r_square), input.spacing)
    output.complex_amplitude = A*B*C
    return output


def transferFunction(input:WaveField, distance):
    outwave = WaveField(input.grid, wave_length=input.wave_length, spacing=input.spacing)
    H = torch.exp(-1j * math.pi * input.wave_length * distance * input.f_square)
    H = torch.fft.fftshift(H)
    U1 = torch.fft.fft2(torch.fft.fftshift(input.complex_amplitude))
    U2 = H * U1
    U2 = torch.fft.ifftshift(torch.fft.ifft2(U2))
    outwave.complex_amplitude = U2
    return outwave
    pass


def angularSpectrum(in_wave: WaveField, out_spacing, distance):
    """
    Propogates light complex amplitude using an angular spectrum algorithm

    Args:
        in_wave (WaveField): Complex array of input complex amplitude
        out_spacing (float): The desired spacing between points on the output array in meters
        distance (float): Distance to propagate in meters
    Returns:
        WaveField: propagated complex amplitude
    """
    out_wave = WaveField(in_wave.grid, wave_length=in_wave.wave_length, spacing=out_spacing)
    r1sq = in_wave.r_square
    fsq = in_wave.f_square
    # parameters check
    if not out_wave.spacing <= in_wave.wave_length * distance/in_wave.width \
                                - out_wave.width/in_wave.width * in_wave.spacing:
        warnings.warn('output spacing is too large!', Warning)
    if not distance <= in_wave.width * out_wave.spacing / in_wave.wave_length:
        warnings.warn('distance is too large, output spacing is too small', Warning)
    # scaling factor
    m = out_wave.spacing / in_wave.spacing
    r2sq = out_wave.r_square
    Q1 = torch.exp(1j * in_wave.k / 2 * (1 - m) / distance * r1sq)
    Q2 = torch.exp(-1j * math.pi ** 2 * 2 * distance / m / in_wave.k * fsq)
    Q3 = torch.exp(1j * in_wave.k / 2 * (m - 1) / (m * distance) * r2sq)
    out_wave.complex_amplitude = Q3 * utils.ifft2(Q2 * utils.fft2(
        Q1 * in_wave.complex_amplitude, in_wave.spacing), in_wave.delta_fx)
    return out_wave


def twoStepFresnel(input:WaveField, out_spacing, distance):
    outwave = WaveField(input.grid, wave_length=input.wave_length, spacing=out_spacing)
    m = outwave.spacing / input.spacing

    #intermediate plane
    try:
        Dz1  = distance / (1-m) #propagation distance
    except ZeroDivisionError:
        Dz1 = distance / (1+m)

    d1a = input.wave_length * abs(Dz1) / input.width

    rsq1a = input.r_square * (d1a / input.spacing) ** 2

    A = 1./(1j * input.wave_length * Dz1)
    B = torch.exp(1j * input.k / (2*Dz1) * rsq1a)
    C = utils.fft2(input.complex_amplitude *
                   torch.exp(1j * input.k/(2*Dz1) * input.r_square), input.spacing)
    Uitm = A*B*C

    Dz2 = distance - Dz1

    rsq2 = outwave.r_square
    A = 1. / (1j * input.wave_length * Dz2)
    B = torch.exp(1j * input.k / (2 * Dz1) * rsq2)
    C = utils.fft2(Uitm *
                   torch.exp(1j * input.k/(2*Dz2) * rsq1a), d1a)

    outwave.complex_amplitude = A * B * C

    return outwave


