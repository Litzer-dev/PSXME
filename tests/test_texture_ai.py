import unittest
from unittest.mock import patch
import numpy as np
from backend import texture_ai as ai, psx_baker as baker
from backend.server import get_rig


class TextureAITests(unittest.TestCase):
    def test_large_hole_only(self):
        rgba = np.full((170, 140, 4), 255, np.uint8)
        rgba[40:80, 40:100] = 0
        rgba[90:, 30:90] = 0
        result = baker._repair_small_gaps(rgba, lambda rgb, mask: np.where(mask[:, :, None], 88, rgb))
        self.assertEqual(result[55, 55].tolist(), [88, 88, 88, 255])
        np.testing.assert_array_equal(result[90:], rgba[90:])
        np.testing.assert_array_equal(baker._repair_small_gaps(rgba), rgba)

    @patch.object(baker, "_clean_hanging_hair", side_effect=lambda img, fn: img)
    @patch.object(ai, "_predict", side_effect=RuntimeError("missing model"))
    def test_unavailable_models(self, predict, clean):
        rig, _ = get_rig("male_1")
        rgba = np.full((1536, 768, 4), 180, np.uint8)
        rgba[640:710, 350:410] = 0
        status = set()
        baker.bake_psx_texture(rig, rgba, None, baker.PSXStyleParams(face_restore=.5, ai_repair=True),
                               ai_status=status)
        self.assertIn("LaMa unavailable - used OpenCV", status)
        self.assertIn("GFPGAN unavailable - used original", status)

    @unittest.skipUnless(all(ai.available().values()), "optional ONNX models not installed")
    def test_real_models(self):
        crop = np.full((310, 256, 4), [160, 125, 95, 255], np.uint8)
        crop[125:133, 66:96, :3] = 50
        crop[125:133, 160:190, :3] = 50
        restored = ai.restore_face(crop, .6)
        np.testing.assert_array_equal(restored[:, :, 3], crop[:, :, 3])
        np.testing.assert_array_equal(restored[:25], crop[:25])
        self.assertTrue(np.any(restored != crop))
        mask = np.zeros(crop.shape[:2], np.uint8)
        mask[180:220, 120:155] = 255
        crop[mask > 0] = 0
        filled = ai.inpaint(crop[:, :, :3], mask)
        np.testing.assert_array_equal(filled[mask == 0], crop[mask == 0, :3])
        self.assertGreater(filled[mask > 0].mean(), 60)
