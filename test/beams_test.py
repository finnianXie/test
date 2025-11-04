import unittest
import beams
import torch
import math
import matplotlib.pyplot as plt

import utils


class BeamsTestCase(unittest.TestCase):
    def test_wavefield(self):
        wave = beams.WaveField([10, 15], 1, 1)
        fx, fy = wave.frequency_domain
        x, y = wave.coordinates

    def test_nondiffraction(self):
        nb = beams.NondiffractingBeams(shape=torch.Size([200, 400]), coefficients=torch.Tensor([5, 10]), lambda_t=1e-4)
        nb2 = beams.NondiffractingBeams([200,200], coefficients=torch.ones(200)-1j,
                                       spacing=8e-6, wavelength=532e-9, lambda_t=532e-9*175/0.925)
        base = nb.base
        base = [base] if type(base) != list else base
        for b in base:
            print(b.shape)

    def test_planwave(self):
        # single
        wave = beams.PlaneWave(batch_size=1, shape=torch.Size([200, 400]), angle_z=0.01, angle_xy=6.3)
        utils.show_phase(wave)
        # mutiple
        wave = beams.PlaneWave(batch_size=2, shape=torch.Size([200, 400]), angle_z=[0.01, 0.02], angle_xy=[6.2, 6.4])
        utils.show_phase(wave)

    def test_sphericalwave(self):
        # single
        wave = beams.SphericalWave(batch_size=1, shape=torch.Size([400, 400]), z=-150e-3)
        utils.show_phase(wave)
        # mutiple
        wave = beams.SphericalWave(batch_size=2, shape=torch.Size([400, 400]), z=[-200e-3, -100e-3])
        utils.show_phase(wave)

    def test_gaussian_beam(self):
        # single
        wave = beams.GaussianBeams(shape=torch.Size([1024, 1280]), batch_size=1, z=450e-3, z_r=15e-3, center=(0, 0))
        utils.show_colorize_complex(wave)
        print('beam_radius:' + str(wave.curvature_radius))
        # mutiple
        wave = beams.GaussianBeams(shape=torch.Size([1024, 1280]), batch_size=2, z=[500e-3, 400e-3], z_r=[20e-3, 10e-3], center=(0,0))
        utils.show_colorize_complex(wave)
        print('beam_radius:' + str(wave.curvature_radius))


if __name__ == '__main__':
    unittest.main()
