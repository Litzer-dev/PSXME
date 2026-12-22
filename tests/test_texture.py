import unittest
from unittest.mock import patch

import numpy as np

from backend import psx_baker as baker
from backend.server import get_rig


class TextureTests(unittest.TestCase):
    def test_cutout_gaps(self):
        rgba = np.full((64, 64, 4), 160, np.uint8)
        rgba[:30, :4] = 0
        rgba[25:31, 20:26] = 0
        repaired = baker._repair_small_gaps(rgba)
        self.assertTrue(np.all(repaired[:30, :4] == 0))
        self.assertGreater(repaired[27, 23, 0], 150)
        self.assertEqual(repaired[27, 23, 3], 255)
        self.assertEqual(rgba[27, 23, 3], 0)

    def test_background_does_not_change_light(self):
        luma = np.zeros((128, 128), np.float32)
        luma[:, 45:85] = 0.45
        mask = luma > 0
        a = baker._local_light(luma, mask)
        luma[~mask] = 1
        b = baker._local_light(luma, mask)
        np.testing.assert_allclose(a[mask], 0.45, atol=1e-5)
        np.testing.assert_array_equal(a, b)

    def test_seam_exposure_tapers(self):
        a = np.full((50, 3), 120, np.float32)
        b = np.full_like(a, 100)
        nz = np.linspace(0, 0.25, 50)
        front, back = baker._balance_seam(a, b, np.ones(50), nz, 0.25)
        np.testing.assert_allclose(front[0], back[0], atol=0.01)
        np.testing.assert_allclose(front[-1], a[-1])
        np.testing.assert_allclose(back[-1], b[-1])

    @patch.object(baker, "_clean_hanging_hair", side_effect=lambda img, repair_fn: img)
    def test_full_bake(self, _clean):
        rig, _ = get_rig('male_1')
        face = np.full((96, 96, 4), [175, 124, 90, 255], np.uint8)
        front = rig.front_silhouette.copy()
        front[:, :, :3] = [110, 90, 50]
        atlas = baker.bake_psx_texture(rig, front, None, baker.PSXStyleParams(),
            face_views={key: face for key in ('center', 'left', 'right', 'up')})
        self.assertEqual(atlas.shape, (256, 256, 4))
        self.assertTrue(np.all(atlas[:, :, 3] == 255))
        self.assertGreater(atlas[rig.uv_mask, 0].mean(), 50)
