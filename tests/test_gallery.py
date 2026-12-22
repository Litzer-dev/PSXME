import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from pydantic import ValidationError

from backend import gallery_store, server


class GalleryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(patch.object(gallery_store, "GALLERY_DIR", Path(temp.name)))
        photo = {"rgba": np.full((8, 8, 4), 255, dtype=np.uint8)}
        self.enterContext(patch.object(server, "PHOTO_STORE", {"photo": photo}))
        self.enterContext(patch.object(server, "detect_photo_landmarks", return_value={}))

    def save(self, **kwargs):
        return server.api_gallery_save(server.GallerySaveRequest(**kwargs))

    def test_replace_captures_and_restore_hair(self):
        old = self.save(front_id="photo", face_id="photo", face_views={"left": "photo"})
        self.assertIsNone(old["hair_settings"])
        hair = dict(color="#abcd12", manual=True, height=1.2, width=0.8, offset=-0.035)
        self.save(scan_id=old["id"], back_id="photo", hair_settings=hair,
                  style={"face_restore": .45, "ai_repair": True})
        loaded = server.api_gallery_load(old["id"])
        self.assertEqual(loaded["meta"]["hair_settings"], hair)
        self.assertEqual(loaded["meta"]["style"]["face_restore"], .45)
        self.assertTrue(loaded["meta"]["style"]["ai_repair"])
        self.assertEqual(loaded["meta"]["created_at"], old["created_at"])
        self.assertIsNone(loaded["front_id"])
        self.assertIsNone(loaded["face_id"])
        self.assertEqual(loaded["face_views"], {})
        self.assertTrue(loaded["back_id"])
        self.assertTrue(gallery_store.get_thumb_bytes(old["id"]))

    def test_expired_capture_preserves_scan(self):
        old = self.save(front_id="photo")
        with self.assertRaises(HTTPException) as error:
            self.save(scan_id=old["id"], back_id="photo", front_id="expired")
        self.assertEqual(error.exception.status_code, 409)
        self.assertTrue(server.api_gallery_load(old["id"])["front_id"])

    def test_invalid_fit(self):
        with self.assertRaises(ValidationError):
            self.save(front_id="photo", hair_settings=dict(color="#abcdef", height=9, width=1, offset=0))
