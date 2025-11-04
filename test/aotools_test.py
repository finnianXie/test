import unittest
import aotools as ao


class MyTestCase(unittest.TestCase):
    def test_something(self):
        self.assertEqual(True, False)

        ao.opticalpropagation.oneStepFresnel()


if __name__ == '__main__':
    unittest.main()
