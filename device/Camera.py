from pypylon import pylon
#import numpy as np

# TODO temp cam class
class BaslerCamera:
    def __init__(self):
        self.camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        self.camera.Open()
        self.camera.PixelFormat = "Mono12"
        self.camera.ExposureTime.SetValue(100)         # unit us

        self.converter = pylon.ImageFormatConverter()
        self.converter.OutputPixelFormat = pylon.PixelType_Mono16
        self.converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    def grabone(self, wait=1000):
        grabResult = self.camera.GrabOne(wait)

        if grabResult.GrabSucceeded():
            image = self.converter.Convert(grabResult)
            img = image.GetArray() / (2 ** 16)
        else:
            img = None
        return img

    def set_exposure(self, time=100):
        self.camera.ExposureTime.SetValue(time)
        print("set camera exposure time to: " + str(time))


