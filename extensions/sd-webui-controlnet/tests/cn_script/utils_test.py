import importlib
utils = importlib.import_module('extensions.sd-webui-controlnet.tests.utils', 'utils')


from scripts.utils import count_unique_colors, get_unique_axis0

import unittest
import numpy as np

class TestUniqueFunctions(unittest.TestCase):
    def test_get_unique_axis0(self):
        data = np.random.randint(0, 100, size=(100000, 3))
        data = np.concatenate((data, data))
        numpy_unique_res = np.unique(data, axis=0)
        get_unique_axis0_res = get_unique_axis0(data)
        self.assertEqual(np.array_equal(
            np.sort(numpy_unique_res, axis=0), np.sort(get_unique_axis0_res, axis=0),
        ), True)

    def test_colour_count(self):
        rng = np.random.default_rng(0)
        gray = np.repeat(rng.integers(0, 200, (64, 48, 1), np.uint8), 3, axis=2)
        labels = rng.integers(0, 256, (9, 3), np.uint8)[rng.integers(0, 9, (64, 48))]
        noise = rng.integers(0, 256, (64, 48, 3), np.uint8)
        for x in (gray, labels, noise, np.zeros_like(gray), noise.astype(np.float32) - 1):
            self.assertEqual(count_unique_colors(x), len(np.unique(x.reshape(-1, 3), axis=0)))


if __name__ == '__main__':
    unittest.main()