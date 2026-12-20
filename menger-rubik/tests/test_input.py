import unittest

from mengercube.input import InputParser, Key, Mouse


class InputTests(unittest.TestCase):
    def parse(self, data):
        return InputParser().feed(data)

    def test_plain_arrows(self):
        self.assertEqual(self.parse(b"\x1b[A"), [Key("up")])
        self.assertEqual(self.parse(b"\x1b[B"), [Key("down")])
        self.assertEqual(self.parse(b"\x1b[C"), [Key("right")])
        self.assertEqual(self.parse(b"\x1b[D"), [Key("left")])

    def test_shift_arrow(self):
        self.assertEqual(self.parse(b"\x1b[1;2C"), [Key("right", shift=True)])

    def test_ss3_arrow(self):
        self.assertEqual(self.parse(b"\x1bOA"), [Key("up")])

    def test_mouse_press_release_motion(self):
        self.assertEqual(
            self.parse(b"\x1b[<0;10;5M"),
            [Mouse(x=9, y=4, button=0, action="press")],
        )
        self.assertEqual(
            self.parse(b"\x1b[<0;10;5m"),
            [Mouse(x=9, y=4, button=0, action="release")],
        )
        self.assertEqual(
            self.parse(b"\x1b[<32;11;6M"),
            [Mouse(x=10, y=5, button=0, action="motion")],
        )

    def test_wheel(self):
        up = self.parse(b"\x1b[<64;3;4M")[0]
        down = self.parse(b"\x1b[<65;3;4M")[0]
        self.assertEqual((up.wheel, down.wheel), (1, -1))

    def test_split_sequence(self):
        p = InputParser()
        self.assertEqual(p.feed(b"\x1b[<0;10"), [])
        events = p.feed(b";5M")
        self.assertEqual(events, [Mouse(x=9, y=4, button=0, action="press")])

    def test_lone_escape(self):
        p = InputParser()
        self.assertEqual(p.feed(b"\x1b"), [])
        self.assertTrue(p.pending_escape())
        self.assertEqual(p.take_escape(), Key("escape"))
        self.assertFalse(p.pending_escape())

    def test_escape_prefix_is_not_pending(self):
        p = InputParser()
        p.feed(b"\x1b[A")
        self.assertFalse(p.pending_escape())

    def test_control_keys(self):
        self.assertEqual(self.parse(b"\t"), [Key("tab")])
        self.assertEqual(self.parse(b"\x03"), [Key("c", ctrl=True)])
        self.assertEqual(self.parse(b"\x7f"), [Key("backspace")])

    def test_multiple_events(self):
        events = self.parse(b"q\x1b[A\x1b[<65;1;1M")
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0], Key("q"))
        self.assertEqual(events[1], Key("up"))
        self.assertEqual(events[2].wheel, -1)


if __name__ == "__main__":
    unittest.main()
