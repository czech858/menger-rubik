import base64
import io
import unittest
import zlib

import numpy as np

from mengercube.kitty import KittyGraphics


def parse_sequences(data: str) -> list[str]:
    out = []
    i = 0
    while True:
        start = data.find("\x1b_G", i)
        if start < 0:
            break
        end = data.find("\x1b\\", start)
        assert end >= 0
        out.append(data[start + 3:end])
        i = end + 2
    return out


class KittyTests(unittest.TestCase):
    def test_frame_roundtrip(self):
        rgb = np.arange(3 * 2 * 3, dtype=np.uint8).reshape(2, 3, 3)
        out = io.BytesIO()
        kitty = KittyGraphics(out)
        kitty.send_rgb(rgb, cols=10, rows=5)
        text = out.getvalue().decode("ascii")
        self.assertTrue(text.startswith("\x1b[H"))
        seqs = parse_sequences(text)
        self.assertEqual(len(seqs), 1)
        control, payload = seqs[0].split(";", 1)
        self.assertIn("a=T", control)
        self.assertIn("f=24", control)
        self.assertIn("s=3", control)
        self.assertIn("v=2", control)
        self.assertIn("o=z", control)
        self.assertIn("c=10", control)
        self.assertIn("r=5", control)
        self.assertEqual(zlib.decompress(base64.b64decode(payload)), rgb.tobytes())

    def test_chunking(self):
        rng = np.random.default_rng(3)
        rgb = rng.integers(0, 256, size=(120, 120, 3), dtype=np.uint8)
        out = io.BytesIO()
        kitty = KittyGraphics(out)
        kitty.send_rgb(rgb, cols=80, rows=40)
        seqs = parse_sequences(out.getvalue().decode("ascii"))
        self.assertGreater(len(seqs), 1)
        payload = ""
        for idx, seq in enumerate(seqs):
            control, chunk = seq.split(";", 1)
            more = "m=1" in control
            self.assertEqual(more, idx < len(seqs) - 1)
            if idx == 0:
                self.assertIn("a=T", control)
            else:
                self.assertNotIn("a=T", control)
            payload += chunk
        self.assertEqual(zlib.decompress(base64.b64decode(payload)), rgb.tobytes())

    def test_second_frame_deletes_previous(self):
        out = io.BytesIO()
        kitty = KittyGraphics(out)
        kitty.send_rgb(np.zeros((2, 2, 3), dtype=np.uint8), cols=1, rows=1)
        out.seek(0)
        out.truncate()
        kitty.send_rgb(np.ones((2, 2, 3), dtype=np.uint8), cols=1, rows=1)
        text = out.getvalue().decode("ascii")
        self.assertIn("a=d,d=i,i=1", text)

    def test_clear(self):
        out = io.BytesIO()
        kitty = KittyGraphics(out)
        kitty.clear()
        self.assertIn("a=d,d=A", out.getvalue().decode("ascii"))


if __name__ == "__main__":
    unittest.main()
