import unittest

import beams
import utils
import numpy as np
import torch


class MyTestCase(unittest.TestCase):
    def test_colors(self):
        param = torch.ones(20) - 1j
        nb = beams.NondiffractingBeams(shape=torch.Size([400, 400]),
                                       coefficients=param, lambda_t=1e-4)
        utils.show_colorize_complex(nb)

        wave = beams.SphericalWave(shape=torch.Size([400, 400]), z=2e-1)
        utils.show_colorize_complex(wave)

if __name__ == '__main__':
    unittest.main()
