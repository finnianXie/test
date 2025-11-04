import unittest
import torch
import torchvision
import numpy as np

import alignment
import optical_nn
import propagation
from propagation import PropagationMethod
import beams
import modulator
import utils
from device import HoloeyeSLM
import cv2

class SystemTestCase(unittest.TestCase):
    def test_holo_algorithm(self):
        image_size = (960, 1760)

        source = beams.PlaneWave([1080, 1920], spacing=8e-6)
        net = torch.nn.Sequential(
            #optical_nn.GaussianBeam(0.48, 2e-5),
            optical_nn.PhaseModulator([1080, 1920]),
            optical_nn.Propagation(85e-3, method=PropagationMethod.transferFunction),
            optical_nn.CircleMask(8e-3),
            optical_nn.SphericalLens(50e-3),
            optical_nn.Propagation(50e-3),
            optical_nn.CenterCrop(image_size)
        )
        wave = net(source.copy())
        utils.show_colorize_complex(wave, 'init')

        print(net[0].phase.clone().detach().numpy())

        #image = alignment.rectangles(image_size, edge=120)
        image = alignment.spots(image_size)

        utils.show_image(image, 'target')
        image = torch.tensor(image / 255, dtype=torch.float32).squeeze(0) * 10

        optical_nn.optimize(net, source,  image.clone().detach(), iterations=50)
        result = net(source.copy())
        utils.show_colorize_complex(result)
        utils.show_phase(result, 'out_phase')
        utils.show_phase(net[0].phase, 'SLM')

        phase = net[0].phase.detach().numpy()
        z_phase = np.zeros(phase.shape)
        min = np.min(phase)
        max = np.max(phase)
        norm_phase = (phase-min)/(max-min)
        #cv2.imwrite('phase150.bmp', norm_phase*255)

        #slm = HoloeyeSLM.HoloeyeSLM()
        #slm.show(norm_phase)

    def test_spots_align(self):
        image_size = (960, 1720)

        source = beams.PlaneWave([1080, 1920], spacing=8e-6)
        net = torch.nn.Sequential(
            #optical_nn.GaussianBeam(0.48, 2e-5),
            optical_nn.PhaseModulator([1080, 1920]),
            optical_nn.Propagation(109e-3, method=PropagationMethod.transferFunction),
            optical_nn.CenterCrop(image_size)

        )

        image = alignment.rectangles(image_size, pitch=12, edge=2, pad=60)
        #image = alignment.spots(image_size, pad=50,pitch=16, radius=4)
        #cv2.imwrite('target_image.bmp', image)
        utils.show_image(image, 'target')
        image = torch.tensor(image / 255, dtype=torch.float32).squeeze(0) * 20

        optical_nn.optimize(net, source.copy(), image.clone().detach(), iterations=50)
        result = net(source.copy())
        utils.show_colorize_complex(result)

        phase = net[0].phase.detach().numpy()

        norm_phase = (phase + np.pi)/(2*np.pi)
        utils.show_image(norm_phase)
        slm = HoloeyeSLM.HoloeyeSLM()
        slm.show(norm_phase)

    def test_random_phase_retreival(self):
        net_calibration = torch.nn.Sequential(
            optical_nn.PhaseModulator([1080, 1920], adaptive=True),
            optical_nn.Propagation(109e-3, method=PropagationMethod.transferFunction)
        )

        source = beams.PlaneWave([1080, 1920], spacing=8e-6)
        rand_phase = modulator.RandomPhase()
        rand_source = rand_phase.modulate(source.copy(),scale_factor=12)

        utils.show_intensity(net_calibration(rand_source))

    def test_bessel(self):
        original_size = [800, 800]
        image_size = [600, 600]
        source = beams.PlaneWave(original_size, spacing=8e-6)

        point_source = modulator.CircleMask(20e-6).modulate(source.copy()).intensity
        utils.show_intensity(point_source, 'ps')

        annualmask_image = modulator.AnnualMask(900e-6, 850e-6).modulate(source.copy())
        annualmask_image = annualmask_image.intensity
        utils.show_intensity(annualmask_image, 'ring')


        net_bessel = torch.nn.Sequential(
            optical_nn.PhaseModulator(original_size, adaptive=True),
            #optical_nn.Propagation(85e-3, method=PropagationMethod.transferFunction),
            optical_nn.SphericalLens(175e-3),
            optical_nn.Propagation(175e-3,method=PropagationMethod.angularSpectrum),
            optical_nn.AnnularMask(1000e-6, 850e-6),
            optical_nn.Propagation(180e-3,method=PropagationMethod.angularSpectrum),
            optical_nn.SphericalLens(180e-3),
            optical_nn.Propagation(170e-3),
            optical_nn.CenterCrop(image_size)
        )
        crop = torchvision.transforms.CenterCrop(image_size)
        target = crop(point_source.clone().detach()*150).clone()
        optical_nn.optimize(net_bessel, source.copy(), target,
                            lr=1, iterations=50)

        #%%
        result_bessel = net_bessel(source.copy())
        utils.show_intensity(result_bessel)

        #%%

        utils.show_phase(net_bessel[0].phase, 'SLM')


if __name__ == '__main__':
    unittest.main()
