"""Self-contained CPU tests. No participant data or trained checkpoint required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from evaluate import angle, from_weights, score
from events_io import split_ids, surfaces
from model import SpatialFusion
from train import train


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_causal_surfaces(self):
        events = np.array([[100000, 2, 3, 0], [0, 2, 3, 0], [5000, 2, 3, 1],
                           [5000, 2, 3, 1], [110000, 4, 6, 0]])
        times = [-1, 0, 5000, 99999, 100000, 105000]
        frames = torch.cat(list(surfaces(events, times, "cpu", 2)))
        full = torch.cat(list(surfaces(events, times, "cpu", 128)))
        self.assertTrue(torch.equal(frames, full))
        self.assertEqual(tuple(frames.shape), (6, 2, 128, 128))
        self.assertEqual(frames[0].count_nonzero().item(), 0)
        self.assertEqual(frames[1, 0, 3, 2].item(), 1)
        self.assertEqual(frames[1, 1, 3, 2].item(), 0)
        self.assertEqual(frames[4, 0, 3, 2].item(), 1)
        self.assertAlmostEqual(frames[5, 1, 3, 2].item(), np.exp(-1), places=3)
        self.assertEqual(frames[:, 0, 6, 4].count_nonzero().item(), 0)

    def test_architecture_and_center(self):
        model = SpatialFusion()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2529)
        self.assertEqual([layer[0].dilation[0] for layer in model.layers], [1, 2, 4, 8, 16])
        for p in model.parameters():
            torch.nn.init.zeros_(p)
        xy = model(torch.zeros(2, 2, 128, 128))
        torch.testing.assert_close(xy, torch.full((2, 2), 63.5))

    def test_split_and_angle(self):
        train_ids, val, test = split_ids()
        self.assertEqual(val, [7, 15, 23, 31, 39])
        self.assertEqual(test, [8, 16, 24, 32, 40])
        self.assertEqual(sorted(train_ids + val + test), list(range(1, 41)))
        self.assertAlmostEqual(angle(np.array([[0, 0]]), np.array([[7.5, 0]]))[0], 7.5)

    def test_train_reload_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(1, 41):
                folder = root / f"record_{i:03}"
                folder.mkdir()
                (folder / "events.csv").write_text(
                    "batch,device_timestamp_raw,event_type,x,y,feature,layer,p\n"
                    "1,0,Spike,63,63,0,13,\n1,4999,Spike,64,63,1,13,\n"
                    "1,9000,Spike,63,64,0,13,\n", encoding="utf-8")
                (folder / "events_manual_pupil_sliding.csv").write_text(
                    "frame,device_time_us,window_start_us,window_end_us,pupil_x_px,pupil_y_px\n"
                    "1,0,0,0,63,63\n2,5000,0,5000,64,63\n3,10000,0,10000,63,64\n",
                    encoding="utf-8")
                (folder / "speck_timing.json").write_text(
                    '{"stopwatch_start_host_estimate_ns":1000}', encoding="utf-8")
                (folder / "presentation.csv").write_text(
                    "submit_after_ns,yaw_deg,pitch_deg\n1000,0,0\n5001000,1,0\n10001000,0,1\n",
                    encoding="utf-8")
            out = root / "run"
            stats = train(root, out, "cpu", epochs=1, batch_size=8)
            self.assertEqual(stats["best_epoch"], 1)
            saved = np.loadtxt(out / "fusion42.csv", delimiter=",", skiprows=1)
            fresh = from_weights(root, out / "fusion42.pt", "cpu", batch_size=8)
            np.testing.assert_allclose(saved, fresh, atol=1e-4, rtol=0)
            metrics = score(root, fresh)
            self.assertEqual(metrics["n_target"], 15)
            self.assertAlmostEqual(metrics["mapped_deg"], metrics["target_deg"], places=5)
            with self.assertRaises(ValueError):
                score(root, fresh[::-1])


if __name__ == "__main__":
    unittest.main()
