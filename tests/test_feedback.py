import unittest
from src.framing_assistant import control_led, is_person_complete


class FeedbackTests(unittest.TestCase):
    def test_missing_pose(self):
        self.assertFalse(is_person_complete(None, (720, 1280)))

    def test_warning_overrides_both_modes(self):
        for mode in ("normal", "composition"):
            self.assertEqual(control_led("居中", mode, "左侧", False), "红灯")

    def test_center(self):
        self.assertEqual(control_led("居中", "normal", None, True), "绿灯")

    def test_thirds(self):
        for side in ("左", "右"):
            self.assertEqual(control_led(side + "三分线", "composition",
                                         side + "侧", True), "黄灯中间")
