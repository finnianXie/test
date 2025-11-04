import numpy as np
import time
import collections
import wx
# import Zernike


class SLM:
    # Abstract SLM class
    #
    # constructor SLM(displayNumber,reference_deflection_frequency,region_of_interest)
    #
    # The default displayNumber is selected by None, which is the first screen
    # that is not the currently used screen, or if there is only one, a pop-up window.
    #
    # Example
    # slm = PhaseSLM(2, np.array([1, 1])/20, np.array([128, 128, 512, 512]))
    #

    def __init__(self, region_of_interest, max_size, reference_deflection_frequency=np.array([0, 0, 0])):
        # [y, x, w20], the frequency in cycles/np.pixel, and the defocus in wavelengths per np.pixel^2
        self.twoPiEquivalent = 1.0  # Of dynamic range
        self.stabilizationTime = 0.0

        self.max_size = max_size

        self.reference_deflection_frequency = reference_deflection_frequency
        # [toprow leftcolumn rows cols]
        if region_of_interest is None:
            self.region_of_interest = np.array([0, 0, self.max_size[0], self.max_size[1]])
        else:
            self.region_of_interest = np.array(region_of_interest)

        self.modulatePreFunctor = None
        self.modulatePostFunction = None

        #self.referenceDeflection = None  # Complex matrix of the shape of the region of interest
        #self.referenceDeflectionAngle = None  # Real matrix with the deflection phase in [-np.pi, np.pi)
        # The amplitude of the reference deflection. Can be a matrix or a scalar to represent a constant matrix.
        #self.referenceDeflectionAbs = None

        self.correction_function = 1  # Complex matrix of the shape of the region of interest


    @property
    def region_of_interest(self):
        return self.region_of_interestOffset
    
    @region_of_interest.setter
    def region_of_interest(self, newROI):
        if len(newROI) < 3:
            newROI[2:4] = self.max_size
            newROI = np.array(newROI)
        # Clip the region of interest to the active area of the SLM
        newROI[0:2] = np.minimum(np.maximum(0, newROI[0:2]), self.max_size)
        newROI[2:4] = np.minimum(newROI[0:2] + np.maximum(2, newROI[2:4]), self.max_size) - newROI[0:2]

        self.region_of_interestOffset = newROI
        self._update_reference_deflection(newROI[2:4])

    @property
    def reference_deflection_frequency(self):
        return self._reference_deflection_frequency
    
    @reference_deflection_frequency.setter
    def reference_deflection_frequency(self, new_reference_deflection_frequency):
        if len(new_reference_deflection_frequency) < 3:
            temp = np.zeros(3)
            temp[0:len(new_reference_deflection_frequency)] = new_reference_deflection_frequency
            new_reference_deflection_frequency = temp
        if np.any(np.abs(new_reference_deflection_frequency[0:2]) > 1 / 2):
            print(
                'The reference deflection is %s [cycles/slm-np.pixel], while it should generally be smaller than 1/2th in absolute value'
                % new_reference_deflection_frequency[0:2])

        if len(new_reference_deflection_frequency) < 3:
            new_reference_deflection_frequency[2] = 0

        self._reference_deflection_frequency = new_reference_deflection_frequency
        self._update_reference_deflection()

    @property
    def correction_function(self):
        return np.exp(1j * self.correctionFunctionAngle) * self.correctionFunctionAbs
    
    @correction_function.setter
    def correction_function(self, newcorrection_function):
        if isinstance(newcorrection_function, collections.Callable):
            newcorrection_function = newcorrection_function(self.X, self.Y)

        self.correctionFunctionAngle = np.angle(newcorrection_function)
        self.correctionFunctionAbs = np.abs(newcorrection_function)

    def _execute_modulate_pre_functor(self, phaseValues, amplitudeValues):
        if self.modulatePreFunctor is not None:
            complexPupilFunction = amplitudeValues * np.exp(1j * phaseValues)
            self.modulatePreFunctor(complexPupilFunction)  # modulatePreFunctor should be able to take less arguments

    def _execute_modulate_post_functor(self, phaseValues, amplitudeValues, imageOnSLM):
        if self.modulatePostFunction is not None:
            complexPupilFunction = amplitudeValues * np.exp(1j * phaseValues)
            self.modulatePostFunction(complexPupilFunction,
                                      imageOnSLM)  # modulatePostFunction should be able to take less arguments

    def _update_reference_deflection(self, region_of_interestSize=None):
        if region_of_interestSize is None:
            try:
                region_of_interestSize = self.referenceDeflection.shape
            except:
                region_of_interestSize = self.max_size

        region_of_interestCenter = np.floor(np.array(region_of_interestSize, dtype='uint32') / 2)
        [self.X, self.Y] = np.meshgrid(np.arange(region_of_interestSize[1]) - region_of_interestCenter[1],
                                       np.arange(region_of_interestSize[0]) - region_of_interestCenter[0])
        self.referenceDeflectionAngle = 2 * np.pi * (
            self.X * self.reference_deflection_frequency[1] + self.Y * self.reference_deflection_frequency[0] +
            self.reference_deflection_frequency[2] * (self.X ** 2 + self.Y ** 2))
        self.referenceDeflection = np.exp(1j * self.referenceDeflectionAngle)
        self.referenceDeflectionAbs = 1.0

    # def set_zernike_correction_function(self, coefficient):
    #     def zernike_correction_function(x, y):
    #         zernike_X = x/np.max(x)
    #         zernike_Y = y/np.max(y)
    #         out = Zernike.compose(zernike_X, zernike_Y, coefficient)
    #         return np.squeeze(out, axis=2)
    #     self.correction_function = zernike_correction_function


class PhaseSLM(SLM):
    # Phase SLM class
    #
    # constructor PhaseSLM(displayNumber,referenceDeflectionFrequency,regionOfInterest)
    #
    # displayNumber: either an integer indicating the output port of the
    #      graphics card, or a reference to a Matlab axes
    # referenceDeflectionFrequency: vector of two elements indicating the
    #      vertical and horizontal grating frequency in units of pixels^-1,
    #      a third vector element can indicate additional defocus
    # regionOfInterest: is the part of the SLM to be used specified as [Top left height width]
    #
    # All arguments are optional.
    #
    # Example
    # slm = PhaseSLM(2,[1, 1]/20,[128, 128, 512, 512])
    #
    def __init__(self, displayNumber=None, referenceDeflectionFrequency=np.array((0 ,0 ,0)), region_of_interest=None):
        self._screen = SLMframe(displayNumber)
        self.max_size = self._screen.GetSize()[::-1]
        super(PhaseSLM, self).__init__(region_of_interest, self.max_size, referenceDeflectionFrequency)

        # self._reference_deflection_frequency = referenceDeflectionFrequency
        # if regionOfInterest is None:
        #     self.region_of_interest = np.array([0, 0, self.max_size[0], self.max_size[1]])
        # else:
        #     self.region_of_interest = regionOfInterest

        self.two_pi_equivalent = 1.0  # Of dynamic range
        self.stabilization_time = 0.3  # Conservative value
        self.image = None

    def __del__(self):
        self._screen.Destroy()

    def modulate(self, complexPupilFunction=0, amplitudePupilFunction=None):
        if isinstance(complexPupilFunction, collections.Callable):
            complexPupilFunction = complexPupilFunction(self.X, self.Y)

        if amplitudePupilFunction is None:
            phaseValues = np.angle(complexPupilFunction)
            amplitudeValues = np.abs(complexPupilFunction)  # Assume that the reference deflection is just that, no amplitude np.mod allowed there.
        else:
            phaseValues = complexPupilFunction
            # Handle phase and amplitude separately
            if isinstance(amplitudePupilFunction, collections.Callable):
                amplitudeValues = amplitudePupilFunction(self.X, self.Y)
            else:
                amplitudeValues = amplitudePupilFunction

        # Do any user defined action before we modulate the SLM
        self._execute_modulate_pre_functor(phaseValues, amplitudeValues)

        # Adjust for the correction def and reference
        phaseValues = np.mod((phaseValues + self.referenceDeflectionAngle + self.correctionFunctionAngle) / (2 * np.pi) + 0.5, 1)  # Convert to pixel value [0 1)
        amplitudeValues = amplitudeValues * self.referenceDeflectionAbs * self.correctionFunctionAbs

        # make sure that the amplitude is in the dynamic range of the SLM
        if np.max(np.abs(amplitudeValues)) > 1.0:
            if np.max(np.abs(amplitudeValues)) - 1.0 > 4 * np.spacing(1):
                # If not a rounding error, signal this.
                print('Warning: amplitude above 1, clipping it!')

            amplitudeValues = np.minimum(amplitudeValues, 1.0)  # Convert to pixel value [0 1]

        # Modulate the amplitude with the phase SLM
        phaseDeviationFromMeanForAmplitude = np.arccos(amplitudeValues) / (2 * np.pi)  # this is still the absolute value

        # Select pixels for binary coding
        if (not np.all(self.reference_deflection_frequency[0:2] == 0)):
            deflectionAngle = np.mod(
                np.arctan2(self.reference_deflection_frequency[1], self.reference_deflection_frequency[0]) + np.pi / 4,
                np.pi / 2) - np.pi / 4
            if (np.abs(deflectionAngle) > np.pi / 8):
                # Dump intensity in the highest diagonal orders
                selectedPixels = 1.0 * (np.mod(self.X + self.Y, 2) > 0)
            else:
                # Don't dump intensity diagonally because the first order
                # deflection is too close to the diagonal
                if (np.abs(self.reference_deflection_frequency[0]) > np.abs(self.reference_deflection_frequency[1])):
                    selectedPixels = 1.0 * (np.mod(self.X, 2) > 0)
                else:
                    selectedPixels = 1.0 * (np.mod(self.Y, 2) > 0)
        else:
            # We are doing zeroth order modulation
            #TODO check
            selectedPixels = 1.0 * (np.mod(self.X + self.Y, 2) > 0) # dump intensity at highest orders

        # Convert the absolute value to a signed value. Half of the pixels should be biased upwards and the other half downwards
        phaseDeviationFromMeanForAmplitude = phaseDeviationFromMeanForAmplitude * (2 * selectedPixels - 1)

        imageForSLM = np.mod(phaseValues + phaseDeviationFromMeanForAmplitude, 1)
        self.image = np.copy(imageForSLM)
        if self.two_pi_equivalent <= 1:
            imageForSLM = self.two_pi_equivalent * imageForSLM
        else:
            imageForSLM = np.max(np.min(self.two_pi_equivalent * (imageForSLM - .5) + .5, 1),
                                 0)  # Center around midpoint of the dynamic range of the SLM

        # Set blue channel to 1 so that it can be used on a dual head setup as well
        # imageForSLM = np.stack((imageForSLM, imageForSLM, np.ones(imageForSLM.shape)), 2)
        imageForSLM = np.stack((imageForSLM, imageForSLM, imageForSLM), 2)
        self._screen.update(imageForSLM, self.region_of_interest)

        if (self.stabilization_time > 0.0):
            time.sleep(self.stabilization_time) # Make sure to wait long enough for the image to display on the SLM and stabilize

        # Do any user defined action after we modulated the SLM
        self._execute_modulate_post_functor(phaseValues, amplitudeValues, imageForSLM)


class SLMframe(wx.Frame):
    def __init__(self, display_num, parent=None):
        self.display_num = display_num
        geometry = self.getGeometry()
        wx.Frame.__init__(self, parent, id=-1, pos=geometry[0:2], size=geometry[2:4], style=wx.NO_BORDER)
        self.size = geometry[2:4]
        self.panel = wx.Panel(self, size=self.size)
        self.setROI([0, 0, *self.size[::-1]])
        self.panel.Bind(wx.EVT_PAINT, self._onPaint)
        self.panel.SetBackgroundStyle(wx.BG_STYLE_PAINT)

        self.Show()

    def _onPaint(self, event):
        dc = wx.AutoBufferedPaintDC(self.panel)
        dc.DrawBitmap(self.bmp, 0, 0)

    def getGeometry(self, display_num=None):
        if display_num is None:
            display_num = self.display_num
        return wx.Display(display_num).Geometry

    def setROI(self, newROI):
        newROI = np.array(newROI)
        self.panel.SetPosition(newROI[0:2])
        self.panel.SetSize(newROI[-1:-3:-1])
        size = self.panel.GetSize()
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        self.bmp = wx.Bitmap.FromBuffer(size[0], size[1], frame)
        self.ROI = newROI

    def update(self, image, roi=None):
        if roi is not None:
            if np.any(roi != self.ROI):
                self.setROI(roi)
        size = self.panel.GetSize()
        if np.all(image.shape[:2] == size[-1:-3:-1]):
            if image.dtype == 'float64':
                image = (image*255).astype('uint8')
            self.bmp.CopyFromBuffer(image)
            self.panel.Refresh()
            return True
        else:
            print('image shape does not fit!')
            return False

    @staticmethod
    def _detect_resolution(displayNumber):
        return np.array(wx.Display(displayNumber).Geometry[2:4])
        # return np.array([800, 600])  # the display resolution of the display connected to port displayNumber