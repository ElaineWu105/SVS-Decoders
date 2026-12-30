import unittest

import torch

from svs_decoders import (
    CONTROLS, HEADS, attention_weights, build_decoder, decoder_loss, per_second_scores, spatial_pool,
)
from svs_decoders.attention import rotate_queries_or_keys
from svs_decoders.losses import _level_targets


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(11)

    def test_adaptive_bins_never_mix_steps(self):
        patches = torch.zeros(1, 2, 196, 1)
        patches[0, 0, 3 * 14 + 3] = 16.0
        expected = torch.zeros(1, 2, 4, 4)
        expected[0, 0, :2, :2] = 1.0
        torch.testing.assert_close(spatial_pool(patches).reshape_as(expected), expected)
        with self.assertRaises(ValueError):
            spatial_pool(patches[:, :, :-1])

    def test_correct_rotation(self):
        q, k = torch.randn(2, 1, 4, 7, 64, dtype=torch.float64)
        p = torch.arange(7, dtype=q.dtype)[None, None, :]
        angle = p[..., None] / 10000 ** (torch.arange(32, dtype=q.dtype) / 32)
        expected = torch.view_as_complex(q.reshape(1, 4, 7, 32, 2)) * torch.exp(1j * angle)
        torch.testing.assert_close(rotate_queries_or_keys(q, p), torch.view_as_real(expected).flatten(-2))

        def similarity(t):
            return rotate_queries_or_keys(q, t) @ rotate_queries_or_keys(k, t).transpose(-2, -1)

        torch.testing.assert_close(similarity(p), similarity(p + 9))

    @torch.inference_mode()
    def test_causality_of_attention_heads(self):
        x = torch.randn(1, 16, 4, 1024)
        changed = x.clone()
        changed[:, 9:] = torch.randn_like(changed[:, 9:])
        for name in ("local", "rope", "rotary0", "local6", "point6"):
            with self.subTest(name=name):
                model = build_decoder(name, 32).eval()
                torch.testing.assert_close(model(x)[:, :9], model(changed)[:, :9])
                if name in ("local", "point6"):
                    past = x.clone()
                    past[:, :7] *= -1
                    torch.testing.assert_close(model(x)[:, 7:], model(past)[:, 7:])

    @torch.inference_mode()
    def test_controls_and_main_heads(self):
        x = torch.randn(1, 32, 16, 1024)
        for name in HEADS + CONTROLS:
            with self.subTest(name=name):
                model = build_decoder(name).eval()
                native = model(x)
                if name == "af":
                    self.assertEqual([p.shape[-1] for p, _ in native], [64, 32, 16])
                    self.assertTrue(all((dist > 0).all() for _, dist in native))
                if name == "uniform":
                    _, weights = model.spatial_readout(x)
                    torch.testing.assert_close(weights, torch.full_like(weights, 1 / 16))
                p = per_second_scores(native)
                self.assertEqual(tuple(p.shape), (1, 64))
                self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_two_logits_have_different_meanings(self):
        x = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
        expected = torch.sigmoid(torch.tensor([[1.0, 1.0, -1.0, -1.0]]))
        torch.testing.assert_close(per_second_scores(x, archive_rounding=False), expected)
        gated = [(x.flatten(1), None)]
        torch.testing.assert_close(per_second_scores(gated), x.flatten(1).sigmoid())

    def test_af_score_fusion(self):
        levels = [(torch.zeros(1, 8), None), (torch.tensor([[-1., 1., -1., 0.]]), None),
                  (torch.tensor([[-1., 2.]]), None)]
        expected = torch.tensor([[0., 0., 1., 1., 2., 2., 2., 2.]]).sigmoid()
        torch.testing.assert_close(per_second_scores(levels), expected)

    def test_losses_backward(self):
        x = torch.randn(1, 16, 4, 1024)
        y = torch.zeros(1, 32)
        y[0, 3:8] = 1
        d = torch.zeros(1, 32, 2)
        t = torch.arange(3, 8) + 0.5
        d[0, 3:8] = torch.stack((t-3, 8-t), -1)
        weights = attention_weights(y)
        torch.testing.assert_close(weights, torch.tensor([1., (13/3)**0.5]))
        for name in HEADS:
            with self.subTest(name=name):
                model = build_decoder(name, 32).train()
                loss = decoder_loss(model(x), y, weights=weights, distances=d)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))

    def test_af_duration_thresholds(self):
        for length, selected in [(7, 0), (8, 1), (19, 1), (20, 2)]:
            y = torch.ones(1, 32)
            d = torch.full((1, 32, 2), length / 2.0)
            for level in range(3):
                positive, valid, _ = _level_targets(y, d, level)
                self.assertEqual(positive.all().item(), selected == level)
                self.assertTrue(torch.equal(positive, valid))

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            build_decoder("unknown")
        with self.assertRaises(ValueError):
            build_decoder("local", 48)
        with self.assertRaises(ValueError):
            build_decoder("gate")(torch.empty(2, 16, 16, 1024))
