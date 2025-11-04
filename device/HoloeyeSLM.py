from . import detect_heds_module_path
from holoeye import slmdisplaysdk

# data = slmdisplaysdk.createFieldSingle(800, 600)


# Make some enumerations available locally to avoid too much code:
ErrorCode = slmdisplaysdk.SLMDisplay.ErrorCode
ShowFlags = slmdisplaysdk.SLMDisplay.ShowFlags

class HoloeyeSLM:
    def __init__(self):
        self.slm = slmdisplaysdk.SLMDisplay()

        # Detect SLMs and open a window on the selected SLM
        error = self.slm.open()
        assert error == ErrorCode.NoError, self.slm.errorString(error)

    def show(self, data):
        error = self.slm.showData(data)
        assert error == ErrorCode.NoError, self.slm.errorString(error)

        # error = self.slm.utilsWaitUntilClosed()
        # assert error == ErrorCode.NoError, self.slm.errorString(error)


# slm = slmdisplaysdk.SLMDisplay()
#
# # Detect SLMs and open a window on the selected SLM
# error = slm.open()
# assert error == ErrorCode.NoError, slm.errorString(error)
#
# # Show data on SLM:
# error = slm.showData(data)
# assert error == ErrorCode.NoError, slm.errorString(error)


# # Wait until the SLM process is closed:
# error = slm.utilsWaitUntilClosed()
# assert error == ErrorCode.NoError, slm.errorString(error)

# # Unloading the SDK may or may not be required depending on your IDE:
# slm = None

#TODO rewrite the holoeyeSLM to a Class version