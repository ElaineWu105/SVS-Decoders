import math
import unittest

import numpy as np

from svs_decoders.events import decode_events


class EventTests(unittest.TestCase):
    def test_smoothing_and_relative_boundary(self):
        # The smoothed curve is [0, .25, .75, .75, .25, 0].
        np.testing.assert_array_equal(
            decode_events([0, 0, 1, 1, 0, 0]), [[2, 4, 0.75]]
        )
        np.testing.assert_array_equal(decode_events([1, 0, 0]), [[0, 1, 0.75]])

    def test_no_smoothing_preserves_raw_peak_height(self):
        scores = [0, 0, 1, 1, 0, 0]
        np.testing.assert_array_equal(decode_events(scores, smooth=False), [[2, 4, 1]])
        np.testing.assert_array_equal(decode_events(scores, smooth=True), [[2, 4, 0.75]])

    def test_flat_peak_starts_at_first_second_and_stops_after_64(self):
        np.testing.assert_array_equal(decode_events(np.ones(180)), [[0, 65, 1]])

    def test_scorable_span_boundaries_and_global_sort(self):
        p = [0.25, np.nan, 1.0, 1.0, np.nan, 0.25]
        np.testing.assert_array_equal(
            decode_events(p, np.isfinite(p)),
            [[2, 4, 1], [0, 1, 0.25], [5, 6, 0.25]],
        )

    def test_soft_nms_and_proposal_budget(self):
        # Two overlapping peaks propose exactly the same span.
        p = np.zeros(41)
        p[2:10] = 1
        p[5] = 0.75
        p[20:22] = 0.5
        np.testing.assert_allclose(
            decode_events(p),
            [[2, 10, 1], [20, 22, 0.375], [2, 10, math.exp(-2)]],
        )
        self.assertEqual(len(decode_events(p[:40])), 2)

    def test_empty_and_invalid_input(self):
        self.assertEqual(decode_events([]).shape, (0, 3))
        self.assertEqual(decode_events([np.nan], [False]).shape, (0, 3))
        for value in ([[1, 0]], [np.nan], [np.inf], [-0.1], [1.01]):
            with self.assertRaises(ValueError):
                decode_events(value)
        with self.assertRaises(ValueError):
            decode_events([0, 1], [True])
