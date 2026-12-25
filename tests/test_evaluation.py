import unittest

from evaluate_counting import build_reference, evaluate, match_events


class EvaluationTests(unittest.TestCase):
    def test_build_reference_finds_single_crossing(self):
        frames = [
            [(0, 0.80, 0.50, 0.10, 0.20)],
            [(0, 0.70, 0.50, 0.10, 0.20)],
            [(0, 0.60, 0.50, 0.10, 0.20)],
            [(0, 0.50, 0.50, 0.10, 0.20)],
            [(0, 0.40, 0.50, 0.10, 0.20)],
        ]
        events = build_reference(frames)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['frame'], 5)
        self.assertEqual(events[0]['class_name'], 'PET')

    def test_matching_is_one_to_one(self):
        reference = [{'frame': 3, 'x': 0.45, 'y': 0.5, 'class_name': 'PET'}]
        candidates = [
            {'frame': 3, 'x': 0.45, 'y': 0.5, 'class_name': 'PET'},
            {'frame': 3, 'x': 0.45, 'y': 0.5, 'class_name': 'PET'},
        ]
        self.assertEqual(len(match_events(candidates, reference)), 1)
        result = evaluate(candidates, reference)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 0))
        self.assertEqual(result['precision'], 0.5)

    def test_matching_respects_gap_and_distance(self):
        reference = [{'frame': 3, 'x': 0.45, 'y': 0.5, 'class_name': 'PET'}]
        candidates = [{'frame': 7, 'x': 0.45, 'y': 0.5, 'class_name': 'PET'}]
        self.assertEqual(match_events(candidates, reference), [])
        self.assertEqual(len(match_events(candidates, reference,
                                          max_frame_gap=4)), 1)
        self.assertEqual(len(match_events(
            [{'frame': 3, 'x': 0.52, 'y': 0.5, 'class_name': 'PET'}],
            reference, max_distance=0.06)), 0)


if __name__ == '__main__':
    unittest.main()
