import torch
import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib
from colorsys import hls_to_rgb

import beams

matplotlib.rcParams['figure.figsize'] = (19.20,10.80)

def fft2(data, delta):
    Data = torch.fft.fftshift(torch.fft.fft2(torch.fft.fftshift(data),
                                             norm="backward")) * delta**2
    return Data


def ifft2(data, delta):
    Data = torch.fft.ifftshift(torch.fft.ifft2(torch.fft.ifftshift(data),
                                               norm="forward")) * delta**2
    return Data


def show_colorize_complex(data, title=''):
    ca = data_preproc(data)
    if len(ca.shape) != 3:
        ca = ca.unsqueeze(0)
    for i in range(ca.shape[0]):
        temp = ca[i]
        r = torch.abs(temp).numpy()
        r = r / np.max(r)
        arg = torch.angle(temp).numpy()

        h = (arg + math.pi) / (2 * math.pi) + 0.5
        s = 0.8
        l = 1.0 - 1.0 / (1.0 + r ** 1)

        c = np.vectorize(hls_to_rgb)(h, l, s)
        c = np.stack(c, axis=2)

        plt.imshow(c)
        plt.title(title)
        plt.show()


def data_preproc(data):
    if isinstance(data, torch.Tensor):
        ca = data
    else:
        ca = data.complex_amplitude
    if ca.requires_grad is True:
        ca = ca.detach()
    return ca


def show_image(data, title=''):
    if type(data) == torch.Tensor:
        img = data.numpy()
    else:
        img = data
    plt.imshow(img)
    plt.title(title)
    plt.show()


def show_intensity(data, title=''):
    ca = data_preproc(data)
    if len(ca.shape) != 3:
        ca = ca.unsqueeze(0)
    for i in range(ca.shape[0]):
        show_image(torch.abs(ca[i]).numpy(), title)


def show_phase(data, title=''):
    ca = data_preproc(data)
    if len(ca.shape) != 3:
        ca = ca.unsqueeze(0)
    for i in range(ca.shape[0]):
        show_image(torch.angle(ca[i]).numpy(), title)


def show_mutiple(data, title=''):
    figure, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10,8))
    ax1.imshow(data[0])
    ax2.imshow(data[1])
    ax3.imshow(data[2])
    ax4.imshow(data[3])
    plt.show()