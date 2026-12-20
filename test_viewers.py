"""The Cesium viewers must load ground.glb with the same glTF axes as the 3D Tiles content.

Cesium3DTileset content defaults to forwardAxis X; Model.fromGltfAsync defaults to Z and
adds a Z_UP_TO_X_UP turn, which rotates the ortho-draped ground 90 degrees about the
tile origin while the buildings stay put (houses drawn on the river).
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIEWERS = [ROOT / "texture" / "viewer.html", ROOT / "city" / "paint_viewer.html"]


class GroundAxes(unittest.TestCase):
    def test_ground_model_matches_tileset_axes(self):
        for path in VIEWERS:
            calls = re.findall(r"Model\.fromGltfAsync\(\{(.*?)\}\)", path.read_text(encoding="utf-8"), re.S)
            self.assertTrue(calls, path)
            for options in calls:
                self.assertIn("forwardAxis:C.Axis.X", options.replace(" ", ""), path)
                self.assertIn("upAxis:C.Axis.Y", options.replace(" ", ""), path)

    def test_ground_drapes_massgis_2025(self):
        # The service lists levels to 23 but is cached only to 20. Draping clamps to maximumLevel-1,
        # so 21 reaches level 20 and never asks for a missing one.
        for path in VIEWERS:
            text = path.read_text(encoding="utf-8")
            self.assertIn("Massachusetts_Aerial_Imagery_2025/MapServer/tile/{z}/{y}/{x}", text, path)
            self.assertIn("maximumLevel:21", text.replace(" ", ""), path)
            self.assertIn("ground.json", text, path)
            self.assertIn("imageryLayers.addImageryProvider", text, path)


if __name__ == "__main__":
    unittest.main()
