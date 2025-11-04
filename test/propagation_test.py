import unittest
import torch
import beams
import propagation
import matplotlib.pyplot as plt
import aotools
import numpy as np

from utils import *


class PropagationTestCase(unittest.TestCase):
    def test_oneFresnel(self):
        param = torch.ones(20) - 1j
        nb = beams.NondiffractingBeams(shape=torch.Size([400, 400]),
                                       coefficients=param, lambda_t=1e-4)
        # nb.complex_amplitude[0:100, :] = 0
        # nb.complex_amplitude[-100:-1, :] = 0
        dz = 0.03

        out = propagation.oneStepFresnel(nb, dz)
        Ht = out.complex_amplitude

        Hn = aotools.opticalpropagation.oneStepFresnel(nb.complex_amplitude.numpy(),
                                                       nb.wave_length, nb.spacing, dz)
        H = torch.abs(Ht).numpy() - np.abs(Hn)
        figure, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
        diff = np.max(H)
        plt.title("max diff: " + str(diff))
        ax1.imshow(torch.abs(Ht).numpy())
        ax2.imshow(np.abs(Hn))
        ax3.imshow(H)
        plt.show()

    def test_tffunc(self):
        param = torch.ones(20) - 1j
        nb = beams.NondiffractingBeams(shape=torch.Size([400, 400]),
                                       coefficients=param, lambda_t=1e-4)
        dz = 0.03
        H = propagation.transferFunction(nb, dz)
        show_intensity(H)

    def test_angspec(self):
        param = torch.ones(20) - 1j
        nb = beams.NondiffractingBeams(shape=torch.Size([600, 600]),
                                       coefficients=param, lambda_t=2e-4)
        # nb.complex_amplitude[0:100, :] = 0
        # nb.complex_amplitude[-100:-1, :] = 0
        dz = 0.03
        d2 = nb.spacing / 1.2
        Ht = propagation.angularSpectrum(nb, d2, dz)
        Hn = aotools.opticalpropagation.angularSpectrum(nb.complex_amplitude.numpy(),
                                                        nb.wave_length, nb.spacing, d2, dz)
        H = torch.abs(Ht.complex_amplitude).numpy() - np.abs(Hn)
        figure, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
        ax1.imshow(Ht.intensity)
        ax2.imshow(np.abs(Hn))
        diff = np.max(H)
        ax3.imshow(H)
        #plt.title("angular spectrum, max diff: " + str(diff))
        plt.show()

    def test_angspec2(self):
        param = torch.ones(20) - 1j
        nb = beams.NondiffractingBeams(shape=torch.Size([400, 400]),
                                       coefficients=param, lambda_t=1e-4)
        # nb.complex_amplitude[0:100, :] = 0
        # nb.complex_amplitude[-100:-1, :] = 0
        dz = 0.03
        d2 = nb.spacing / 0.2
        Ht = propagation.twoStepFresnel(nb, d2, dz)
        Hn = aotools.opticalpropagation.twoStepFresnel(nb.complex_amplitude.numpy(),
                                                       nb.wave_length, nb.spacing, d2, dz)
        H = Ht.intensity - np.abs(Hn)
        figure, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
        ax1.imshow(Ht.intensity)
        ax2.imshow(np.abs(Hn))
        ax3.imshow(H)
        plt.show()

    def test_all(self):
        param = [10, 20, 30]
        nb = beams.NondiffractingBeams(shape=torch.Size([400, 500]), coefficients=param, lambda_t=1e-4)
        dz = 0.02
        d2 = nb.spacing / 0.8
        H1 = propagation.transferFunction(nb, dz)
        H2 = propagation.oneStepFresnel(nb, dz)
        H3 = propagation.angularSpectrum(nb, d2, dz)
        H4 = propagation.twoStepFresnel(nb, d2, dz)

        for i in range(H1.intensity.shape[0]):
            show_mutiple([H1.intensity[i], H2.intensity[i], H3.intensity[i], H4.intensity[i]])


if __name__ == '__main__':
    unittest.main()
