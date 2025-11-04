import unittest

import torch
import propagation
import beams
import modulator
import utils


class SimulationTestCase(unittest.TestCase):
    def test_s1(self):
        source = beams.PlaneWave([400, 400], angle_z=0)
        amask = modulator.AnnualMask(500e-6, 400e-6)
        source = amask.modulate(source)
        lens = modulator.SphericalLens(100e-3)
        wf = lens.modulate(source)
        wf = propagation.transferFunction(wf, 90e-3)
        utils.show_colorize_complex(wf)

    def test_s2(self):
        source = beams.NondiffractingBeams(shape=[800, 800],
                                           coefficients=torch.ones(100) - 1j, lambda_t=1e-4)
        utils.show_intensity(source, 'source')
        lens = modulator.SphericalLens(100e-3)
        wf = lens.modulate(source)
        wf = propagation.angularSpectrum(wf, source.spacing * 1.2, 100e-3)

        pupil = modulator.CircleMask(wf.width/2*0.5)
        wf = pupil.modulate(wf)
        wf = lens.modulate(wf)

        wf = propagation.transferFunction(wf, 50e-3)
        rand_phase = modulator.RandomPhase()
        wf = rand_phase.modulate(wf, weight=1)
        wf = propagation.transferFunction(wf, 50e-3)

        utils.show_colorize_complex(wf, "output")
        utils.show_intensity(wf, "output")


if __name__ == '__main__':
    unittest.main()
