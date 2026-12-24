import unittest
import importlib

import numpy as np

utils = importlib.import_module('extensions.sd-webui-controlnet.tests.utils', 'utils')


from scripts import external_code
from scripts.enums import ControlNetUnionControlType, HiResFixOption, ResizeMode
from scripts.infotext import Infotext


class TestPixelPerfectResolution(unittest.TestCase):
    def test_outer_fit(self):
        image = np.zeros((100, 100, 3))
        target_H, target_W = 50, 100
        resize_mode = ResizeMode.OUTER_FIT
        result = external_code.pixel_perfect_resolution(image, target_H, target_W, resize_mode)
        expected = 50  # manually computed expected result
        self.assertEqual(result, expected)

    def test_inner_fit(self):
        image = np.zeros((100, 100, 3))
        target_H, target_W = 50, 100
        resize_mode = ResizeMode.INNER_FIT
        result = external_code.pixel_perfect_resolution(image, target_H, target_W, resize_mode)
        expected = 100  # manually computed expected result
        self.assertEqual(result, expected)


class TestUnitInfotext(unittest.TestCase):
    def setUp(self):
        self.default = external_code.ControlNetUnit(enabled=True, module="none", model="None")

    def replay(self, text):
        results = {"ControlNet 0": text, "Steps": "20"}
        Infotext.on_infotext_pasted("", results)
        return {key.removeprefix("ControlNet 0 "): value for key, value in results.items() if key.startswith("ControlNet 0 ")}

    def test_settings_that_change_the_image_are_replayed(self):
        cases = [("hr_option", option) for option in HiResFixOption if option != HiResFixOption.BOTH]
        cases += [("union_control_type", kind) for kind in ControlNetUnionControlType if kind != ControlNetUnionControlType.UNKNOWN]
        cases += [("inpaint_crop_input_image", False), ("advanced_weighting", [0.5, 1.0, 0.0]), ("advanced_weighting", [0.25])]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                text = self.default.model_copy(update={field: value}).serialize()
                self.assertTrue(text.startswith(self.default.serialize() + ", "), text)
                self.assertEqual(getattr(external_code.ControlNetUnit.parse(text), field), value)
                self.assertEqual(self.replay(text)[field], getattr(value, "value", value))

    def test_a_unit_with_defaults_writes_what_it_always_wrote(self):
        text = self.default.serialize()
        self.assertEqual([item.split(": ")[0] for item in text.split(", ")], [
            "Module", "Model", "Weight", "Resize Mode", "Processor Res", "Threshold A", "Threshold B",
            "Guidance Start", "Guidance End", "Pixel Perfect", "Control Mode"])
        self.assertEqual(set(self.replay(text)), set(external_code.ControlNetUnit.infotext_fields()))


if __name__ == '__main__':
    unittest.main()