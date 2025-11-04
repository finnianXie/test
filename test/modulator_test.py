import unittest
import modulator
import beams
import math
import torch
import matplotlib.pyplot as plt

import utils


class ModulatorTestCase(unittest.TestCase):
    def test_pupil(self):
        ss=beams.PlaneWave((400, 400))
        pupil = modulator.CircleMask(5e-4, center=(0,0))
        mask = pupil.generate_mask(ss)
        mask = pupil.modulate(ss)
        plt.imshow(mask.intensity)
        plt.show()

    def test_annual(self):
        ss = beams.PlaneWave((400, 400))
        mask = modulator.AnnualMask(1000e-6, 850e-6)
        result = mask.modulate(ss)
        utils.show_colorize_complex(result)

    def test_lens(self):
        ss = beams.PlaneWave((400, 400))
        lens = modulator.SphericalLens(100e-3)
        out = lens.modulate(ss)
        plt.imshow(torch.angle(out.complex_amplitude).numpy())
        plt.show()

    def test_rand_phase(self):
        ss = beams.PlaneWave((400, 400))
        mo = modulator.RandomPhase()
        out = mo.modulate(ss, 10)
        plt.imshow(torch.angle(out.complex_amplitude).numpy())
        plt.show()



if __name__ == '__main__':
    unittest.main()
