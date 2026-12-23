import unittest
import numpy as np
import pandas as pd
from src.flow import flow_features, synthetic_tape, predict_flow


class FlowChecks(unittest.TestCase):
    def test_signed_flow(self):
        t = synthetic_tape(900)
        x = flow_features(t)
        np.testing.assert_allclose(x.flow_1, t.side)
        self.assertTrue((x.dropna().abs() <= 1).all().all())
        t.loc[601:, "side"] *= -1
        pd.testing.assert_frame_equal(x.iloc[:601], flow_features(t).iloc[:601])

    def test_segments(self):
        t = synthetic_tape(900)
        s, p, w = predict_flow(t)
        self.assertEqual(p.loc[p.segment == "validation", "event"].max(), 718)
        self.assertEqual(p.loc[p.segment == "test", "event"].min(), 720)
        np.testing.assert_array_equal(
            p.actual_up, (t.mid.diff().shift(-1).iloc[p.event] > 0).astype(int))
        self.assertTrue(p.p_up.between(0, 1).all())

    def test_external_index(self):
        # Splits use row positions, so inherited CSV row IDs or timestamps
        # cannot shift the train/validation/test boundaries.
        t = synthetic_tape(n=1100).iloc[350:]
        a = predict_flow(t)[1]
        b = predict_flow(t.reset_index(drop=True))[1]
        pd.testing.assert_frame_equal(a, b)
        t.index = pd.date_range("2020-01-01", periods=len(t), freq="s")
        pd.testing.assert_frame_equal(predict_flow(t)[1], b)

    def test_reject_reverse_order(self):
        with self.assertRaises(ValueError):
            predict_flow(synthetic_tape(700).iloc[::-1])

    def test_rolling_feature_boundaries(self):
        t = synthetic_tape(2400)
        p = predict_flow(t)[1]
        t.loc[1920:, "mid"] *= 2
        t.loc[1920:, "side"] *= -1
        other = predict_flow(t)[1]
        pd.testing.assert_frame_equal(
            p[p.segment == "validation"], other[other.segment == "validation"])


if __name__ == "__main__":
    unittest.main()
