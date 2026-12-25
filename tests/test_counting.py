import unittest
from src.counting import LineCounter, CountEvent


class CountingTests(unittest.TestCase):
    def test_crossing(self):
        c = LineCounter()
        self.assertIsNone(c.update(12, 0, .3, .4))
        self.assertEqual(c.update(12, 0, .3, .6), CountEvent(12, 0, 1, .3, .6))
        self.assertEqual(c.total, 1)

    def test_no_double_count(self):
        c = LineCounter()
        for y in (.4, .6, .4, .6):
            c.update(1, 4, .3, y)
        self.assertEqual(c.total, 1)
        self.assertEqual(c.counts[4], 1)

    def test_wrong_direction_and_first_seen(self):
        c = LineCounter()
        for y in (.6, .4):
            self.assertIsNone(c.update(1, 0, .3, y))
        self.assertIsNone(c.update(2, 0, .3, .7))
        self.assertEqual(c.total, 0)

    def test_margin_and_class_vote(self):
        c = LineCounter()
        for y in (.4, .48, .51, .49):
            self.assertIsNone(c.update(1, 5, .3, y))
        self.assertEqual(c.update(1, 4, .3, .6), CountEvent(1, 5, 6, .3, .6))

    def test_reverse_horizontal_and_reset(self):
        c = LineCounter(axis='x', direction=-1)
        c.update(1, 7, .8, .3)
        self.assertEqual(c.update(1, 7, .2, .3), CountEvent(1, 7, 8, .2, .3))
        c.reset()
        self.assertEqual(c.total, 0)
        c.update(1, 7, .8, .3)
        self.assertIsNotNone(c.update(1, 7, .2, .3))

    def test_display_class_locked_after_crossing(self):
        c = LineCounter(axis='x', direction=-1)
        c.update(1, 0, .8, .3)
        c.update(1, 0, .7, .3)
        c.update(1, 1, .6, .3)
        self.assertEqual(c.display_class(1, 1), 0)
        self.assertFalse(c.is_counted(1))
        self.assertEqual(c.update(1, 1, .4, .3), CountEvent(1, 0, 1, .4, .3))
        self.assertTrue(c.is_counted(1))
        c.update(1, 4, .2, .3)
        self.assertEqual(c.display_class(1, 4), 0)
        c.reset()
        self.assertFalse(c.is_counted(1))
        self.assertEqual(c.display_class(1, 4), 4)

    def test_independent_tracks(self):
        c = LineCounter()
        c.update(1, 0, .2, .4)
        c.update(2, 4, .8, .4)
        c.update(2, 4, .8, .6)
        c.update(1, 0, .2, .6)
        self.assertEqual(c.total, 2)
        self.assertEqual(dict(c.counts), {4: 1, 0: 1})


if __name__ == '__main__':
    unittest.main()
