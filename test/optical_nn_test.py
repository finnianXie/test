import unittest

import torch

import optical_nn
import propagation
import beams
import modulator
import utils



class NetTestCase(unittest.TestCase):
    def test_s1(self):
        source = beams.PlaneWave([400, 400], angle_z=0)

        # lens = modulator.SphericalLens(100e-3)
        # wf = lens.modulate(source)
        rm = modulator.RandomPhase()
        wf = rm.modulate(source, 10)
        wf = propagation.transferFunction(wf, 120e-3)
        utils.show_colorize_complex(wf)
        utils.show_intensity(wf)
        utils.show_phase(wf)

    def test_net(self):
        source = beams.PlaneWave([400, 400], batch_size=2, angle_z=[0.1, 0.2])
        net1 = torch.nn.Sequential(
            optical_nn.SphericalLens(90e-3),
            optical_nn.Propagation(90e-3)
        )

        net2 = torch.nn.Sequential(
            optical_nn.SphericalLens(100e-3),
            optical_nn.SpatialModulator(source.grid),
            optical_nn.Propagation(90e-3)
        )
        print(net1)
        print(net2)
        for i in net2.parameters():
            print(i)

        target = net1(source.copy())

        criterion = optical_nn.PearsonLoss()
        # criterion = optical_nn.CosineLoss()
        # criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(net2.parameters(), lr=0.1, betas=(0.8, 0.9), weight_decay=0, amsgrad=False)
        for i in range(50):
            # forward
            preds = net2(source.copy())
            loss = criterion(torch.abs(preds.complex_amplitude).view(-1), torch.abs(target.complex_amplitude).view(-1))
            print('loss:'+ str(loss.item()))
            # utils.show_colorize_complex(preds)
            utils.show_colorize_complex(net2[1].phase.clone().detach())
            optimizer.zero_grad()
            # backward
            loss.backward(retain_graph=True)
            # temp = lens.focal_length
            optimizer.step()
            # for na, pa in net2.named_parameters():
            #     print(na, pa)

        #utils.show_colorize_complex(net2[1].params)

    def test_phaseModulate(self):
        source = beams.PlaneWave([400, 400], batch_size=2, angle_z=[0,0])
        net = torch.nn.Sequential(
            optical_nn.SphericalLens(90e-3),
            optical_nn.PhaseModulator([2, 200, 301]),
            optical_nn.Propagation(90e-3)
        )
        net(source)
        print(net)

    def test_weightedsum(self):
        source = beams.PlaneWave([400, 400], batch_size=2, angle_z=[0, 0])
        net = torch.nn.Sequential(
            optical_nn.SphericalLens(90e-3),
            optical_nn.Propagation(90e-3),
            optical_nn.WeightedSum(2)
        )
        result = net(source)
        utils.show_intensity(result)

    def test_spModulator(self):
        source = beams.PlaneWave([400, 400], angle_z=0)
        net = torch.nn.Sequential(
            optical_nn.SphericalLens(90e-3),
            optical_nn.SpatialModulator([200, 301]),
            optical_nn.Propagation(90e-3)
        )

        net(source)
        print(net)
        for i in net.parameters() : print(i)

    def test_gaussianbeam(self):
        source = beams.PlaneWave([400, 400], angle_z=0)
        net1 = torch.nn.Sequential(
            optical_nn.SphericalLens(90e-3),
            optical_nn.Propagation(90e-3)
        )
        net2 = torch.nn.Sequential(
            optical_nn.GaussianBeam(50e-3, 10e-3),
            optical_nn.SphericalLens(90e-3),
            optical_nn.Propagation(90e-3)
        )

        target = net1(source.copy()).intensity
        optical_nn.optimize(net2, source, target, lr=3, iterations=400)

    def test_cnet(self):
        cn = CustomNet()
        print(cn)
        utils.show_colorize_complex(cn())

    def test_PearsonLoss(self):
        criterion = optical_nn.PearsonLoss()
        out = criterion(torch.Tensor([2, 7, 18, 88, 157, 90, 177, 570]),
                        torch.Tensor([3, 5, 15, 90, 180, 88, 160, 580]))
        print(out)

    def test_CosineLoss(self):
        criterion = optical_nn.CosineLoss()
        out = criterion(torch.Tensor([2, 7, 18, 88, 157, 90, 177, 570]),
                        torch.Tensor([3, 5, 15, 90, 180, 88, 160, 580]))
        print(out)


class CustomNet(torch.nn.Module):
    def __init__(self, **kwargs):
        super(CustomNet, self).__init__(**kwargs)

    def forward(self):
        source = optical_nn.GaussianBeam([400, 400], 50e-3, 10e-3)
        sl = optical_nn.SphericalLens(90e-3, bias=True)
        pp = optical_nn.Propagation(90e-3)
        return pp(sl(source()))


if __name__ == '__main__':
    unittest.main()