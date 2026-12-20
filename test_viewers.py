"""The Cesium viewers drape the streamed MassGIS 2025 ortho on the ground quadtree only.

Cesium drapes one imagery level per glTF primitive, so the ground must be the cut-up
ground.json, never the one-piece ground.glb (which, as a Model, would also need the
tileset's glTF axes or turn 90 degrees about the tile origin).
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIEWERS = [ROOT / "texture" / "viewer.html", ROOT / "city" / "paint_viewer.html"]


class GroundAxes(unittest.TestCase):
    def test_no_local_ground_model(self):
        # The ground is only the streamed-imagery tileset; a glTF Model would also need
        # upAxis Y / forwardAxis X, or Cesium turns it 90 degrees.
        for path in VIEWERS:
            self.assertNotIn("ground.glb", path.read_text(encoding="utf-8"), path)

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
