"""Tests of the wavebp_sbpdbp model in radarpipe.bp.wavebp (plan implementation.md section 5, test U11 of 9.1).

Layer shapes, parameter counts and the expert gate of the plan, and what the training code relies on: the
attention entropy it logs, a window whose output does not depend on its batch, a fixed state_dict layout.
Inputs are random numbers; nothing is trained and no file is written.

Run from the project root:  python -m unittest tests.test_wavebp_sbpdbp_model
"""
from __future__ import annotations

import math
import unittest

import torch
from torch import nn

from radarpipe.bp import wavebp

LN_NB = math.log(wavebp.NB)                       # largest possible attention entropy: ln 4 = 1.386 nats


def windows(n: int, seed: int = 0) -> torch.Tensor:
    """n random model inputs [n, 2, NB, WINDOW], from a generator of their own."""
    return torch.randn(n, 2, wavebp.NB, wavebp.WINDOW, generator=torch.Generator().manual_seed(seed))


def built(seed: int = 0, **settings) -> nn.Module:
    """build_sbpdbp with the weights of one seed."""
    torch.manual_seed(seed)
    return wavebp.build_sbpdbp(**settings)


def trunk(model: nn.Module, x: torch.Tensor) -> dict:
    """The tensors `features` passes through up to level 5: first layer, every encoder level's output and
    shortcut, the Transformer output."""
    h = model.first(x)
    out = {"first": h, "down": [], "shortcut": []}
    for level in model.enc:
        h, s = level(h)
        out["down"].append(h)
        out["shortcut"].append(s)
    out["bottom"] = model.bottom(h)
    return out


def shapes(tensors) -> list[tuple]:
    return [tuple(t.shape) for t in tensors]


def gradient_size(module: nn.Module) -> float:
    """Sum of |gradient| over the module's weights; 0.0 when no gradient reached it."""
    return sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)


class LayerShapesTest(unittest.TestCase):
    """Plan 5.1: the size after every level of the main model (12 Transformer layers), for a batch of 2."""

    @classmethod
    def setUpClass(cls):
        cls.model, cls.x = built().eval(), windows(2)

    def test_first_layer_encoder_shortcuts_and_level_5(self):
        with torch.no_grad():
            t = trunk(self.model, self.x)
        self.assertEqual(tuple(t["first"].shape), (2, 16, 4, 1024))
        self.assertEqual(shapes(t["shortcut"]), [(2, 16, 1024), (2, 32, 512), (2, 64, 256), (2, 128, 128)])
        self.assertEqual(shapes(t["down"]), [(2, 16, 4, 512), (2, 32, 4, 256), (2, 64, 4, 128), (2, 128, 4, 64)])
        self.assertEqual(tuple(t["bottom"].shape), (2, 256, 64))

    def test_decoder_levels_features_and_output(self):
        m = self.model
        with torch.no_grad():
            t = trunk(m, self.x)
            h, decoded = t["bottom"], []
            for level, shortcut in zip(m.dec, reversed(t["shortcut"])):
                h = level(h, shortcut)
                decoded.append(h)
            features = m.features(self.x)
            y = m(self.x, torch.tensor([0, 3]))
        self.assertEqual(shapes(decoded), [(2, 128, 128), (2, 64, 256), (2, 32, 512), (2, 16, 1024)])
        self.assertEqual(tuple(features.shape), (2, 16, 1024))
        self.assertLess(float((features - decoded[-1]).abs().max()), 1e-6)      # `features` is this walk
        self.assertEqual((tuple(y.shape), y.dtype), ((2, 2), torch.float32))
        self.assertTrue(bool(torch.isfinite(y).all()))


class ParameterCountTest(unittest.TestCase):
    """Plan 5.4: the code has to give exactly the numbers measured on the reference code."""

    PLAN = {("main", 12): 13_850_003, ("main", 4): 7_531_923, ("compact", 12): 12_612_883, ("compact", 4): 6_294_803}

    def test_the_four_models(self):
        for (variant, layers), expected in self.PLAN.items():
            with self.subTest(variant=variant, tf_layers=layers):
                self.assertEqual(wavebp.count_parameters(wavebp.build_sbpdbp(variant, tf_layers=layers)), expected)

    def test_transformer_and_one_expert(self):
        model = wavebp.build_sbpdbp()                                # the defaults are the main model, 12 layers
        self.assertEqual(wavebp.count_parameters(model), self.PLAN["main", 12])
        self.assertEqual(wavebp.count_parameters(model.bottom.tf), 9_477_632)
        self.assertEqual([wavebp.count_parameters(e) for e in model.experts], [39_570] * 5)

    def test_attention_scale_adds_no_parameter(self):
        for variant in wavebp.VARIANTS:
            model = wavebp.build_sbpdbp(variant, tf_layers=4, att_scale="sqrt_t")
            self.assertEqual(wavebp.count_parameters(model), self.PLAN[variant, 4], variant)


class ExpertGateTest(unittest.TestCase):
    """Plan 5.2, gate: every expert is computed, the gradient reaches only the experts the batch chose, and
    the part all experts share gets a gradient."""

    def backward(self, model: nn.Module, cat: list[int]) -> None:
        model.train()
        model.zero_grad()
        model(windows(len(cat), seed=1), torch.tensor(cat)).pow(2).mean().backward()

    def test_main_model_two_experts_chosen(self):
        model = built()
        self.backward(model, [1, 1, 4])
        self.assertEqual([gradient_size(e) > 0 for e in model.experts], [False, True, False, False, True])
        self.assertEqual([gradient_size(e.out) > 0 for e in model.experts], [False, True, False, False, True])
        for name, part in (("first", model.first), ("bottom", model.bottom),
                           *((f"enc{i}", m) for i, m in enumerate(model.enc)),
                           *((f"dec{i}", m) for i, m in enumerate(model.dec))):
            self.assertGreater(gradient_size(part), 0, name)
            self.assertTrue(all(p.grad is not None for p in part.parameters()), name)

    def test_compact_model_one_expert_for_all_windows(self):
        model = built(variant="compact", tf_layers=4)
        self.backward(model, [2, 2, 2])                              # as with `gate: single`
        self.assertEqual([gradient_size(h) > 0 for h in model.heads], [False, False, True, False, False])
        for name, part in (("first", model.first), ("bottom", model.bottom),
                           *((f"enc{i}", m) for i, m in enumerate(model.enc))):
            self.assertGreater(gradient_size(part), 0, name)


class ExpertOutputStepTest(unittest.TestCase):
    """Plan 5.2, expert [OURS]: mean of steps 64 .. 959 of the 1024, then Linear 16 -> 2."""

    def test_only_the_middle_896_steps_count(self):
        self.assertEqual(wavebp.KEEP, (64, 960))
        torch.manual_seed(0)
        expert = wavebp.Expert().eval()
        o = torch.randn(2, 16, wavebp.WINDOW, generator=torch.Generator().manual_seed(2))

        def with_body_overwritten(first: int, stop: int) -> torch.Tensor:
            def overwrite(module, args, output):
                output = output.clone()
                output[..., first:stop] = 1e3
                return output
            hook = expert.body.register_forward_hook(overwrite)
            try:
                with torch.no_grad():
                    return expert(o)
            finally:
                hook.remove()

        with torch.no_grad():
            clean = expert(o)
            by_hand = expert.out(expert.body(o)[..., 64:960].mean(-1))
        self.assertEqual(tuple(clean.shape), (2, 2))
        self.assertLess(float((clean - by_hand).abs().max()), 1e-6)
        self.assertTrue(torch.equal(with_body_overwritten(0, 64), clean))            # first 64 steps: no effect
        self.assertTrue(torch.equal(with_body_overwritten(960, 1024), clean))        # last 64 steps: no effect
        self.assertFalse(torch.allclose(with_body_overwritten(64, 65), clean))       # step 64 counts
        self.assertFalse(torch.allclose(with_body_overwritten(959, 960), clean))     # step 959 counts


class CompactVariantTest(unittest.TestCase):
    """Plan 5.3, variant `compact`: no decoder, 496 pooled numbers per window, one head per expert."""

    def test_output_pooled_numbers_and_heads(self):
        model, x, seen = built(variant="compact", tf_layers=4).eval(), windows(2), []
        hook = model.heads[0].register_forward_hook(lambda module, args, output: seen.append(args[0]))
        with torch.no_grad():
            y = model(x, torch.tensor([0, 3]))
            t = trunk(model, x)
        hook.remove()
        self.assertEqual(tuple(y.shape), (2, 2))
        self.assertEqual(tuple(seen[0].shape), (2, 496))
        levels = (*t["shortcut"], t["bottom"])                       # 16 + 32 + 64 + 128 + 256 channels
        self.assertEqual([h.shape[-1] // 16 for h in levels], [64, 32, 16, 8, 4])
        by_hand = torch.cat([h[..., h.shape[-1] // 16: h.shape[-1] - h.shape[-1] // 16].mean(-1) for h in levels], 1)
        self.assertLess(float((seen[0] - by_hand).abs().max()), 1e-6)
        self.assertEqual([name for name, _ in model.named_children()], ["first", "enc", "bottom", "heads"])
        self.assertEqual(len(model.heads), 5)
        self.assertEqual([(m.in_features, m.out_features) for m in model.heads[0] if isinstance(m, nn.Linear)],
                         [(496, 64), (64, 2)])

    def test_number_of_heads_follows_the_number_of_experts(self):
        self.assertEqual(len(wavebp.build_sbpdbp("compact", tf_layers=4, n_experts=3).heads), 3)
        self.assertEqual(len(wavebp.build_sbpdbp("main", tf_layers=4, n_experts=3).experts), 3)


class AttentionEntropyTest(unittest.TestCase):
    """Plan 5.2: the training log follows the entropy of the bin attention of the five levels."""

    def test_nan_and_no_error_before_the_first_forward_pass(self):
        values = wavebp.attention_entropies(wavebp.build_sbpdbp(tf_layers=4))
        self.assertEqual(len(values), 5)
        self.assertTrue(all(isinstance(v, float) and math.isnan(v) for v in values))
        self.assertEqual(f"{values[0]:.4f}", "nan")                  # a log line can still format it

    def test_every_level_is_above_zero_and_at_most_ln4(self):
        for variant in wavebp.VARIANTS:
            model = built(variant=variant, tf_layers=4).eval()
            with torch.no_grad():
                model(windows(2), torch.tensor([0, 3]))
            values = wavebp.attention_entropies(model)
            self.assertEqual(values, [level.att.last_entropy for level in model.enc] + [model.bottom.att.last_entropy])
            self.assertEqual(len(values), 5)
            for level, value in enumerate(values, 1):
                self.assertIsInstance(value, float)
                self.assertGreater(value, 0.0, (variant, level))
                self.assertLessEqual(value, LN_NB + 1e-6, (variant, level))

    def test_uniform_attention_gives_ln4_and_shortcut_shape(self):
        torch.manual_seed(0)
        attention = wavebp.BinAttention(8)
        nn.init.zeros_(attention.q[1].weight)                        # Q = 0: every row of C is 1/4, 1/4, 1/4, 1/4
        with torch.no_grad():
            out = attention(torch.randn(2, 8, wavebp.NB, 64, generator=torch.Generator().manual_seed(0)))
        self.assertEqual(tuple(out.shape), (2, 8, 64))
        self.assertAlmostEqual(attention.last_entropy, LN_NB, places=5)

    def test_sqrt_t_changes_the_attention_and_nothing_stored(self):
        paper, trial = built(tf_layers=4).eval(), built(tf_layers=4, att_scale="sqrt_t").eval()
        self.assertEqual([m.scale for m in trial.modules() if isinstance(m, wavebp.BinAttention)], ["sqrt_t"] * 5)
        self.assertEqual([m.scale for m in paper.modules() if isinstance(m, wavebp.BinAttention)], ["sqrt_d"] * 5)
        a, b = paper.state_dict(), trial.state_dict()
        self.assertEqual(list(a), list(b))
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))     # same seed, same weights: only the divisor differs
        with torch.no_grad():
            o_paper, o_trial = paper.features(windows(2)), trial.features(windows(2))
        d, t = wavebp.attention_entropies(paper), wavebp.attention_entropies(trial)
        # divisor sqrt(T) against sqrt(D); (D, T) per level: (16, 1024), (32, 512), (64, 256), (128, 128), (256, 64)
        for level in range(3):
            self.assertGreater(t[level], d[level] + 0.01, level + 1)   # T > D: softer attention
        self.assertAlmostEqual(t[3], d[3], places=6)                 # T = D: the same attention
        self.assertLess(t[4], d[4] - 0.01)                           # T < D: sharper attention
        self.assertGreater(float((o_paper - o_trial).abs().max()), 0.1)   # and other features for the experts

    def test_unknown_attention_scale_is_rejected(self):
        with self.assertRaises(ValueError):
            wavebp.build_sbpdbp(tf_layers=4, att_scale="sqrt_dt")


class BatchIndependenceTest(unittest.TestCase):
    """The trainer cuts a batch of 320 views into several forward passes, and scoring groups windows as it
    likes: every norm layer works per window, so in eval mode a window's output must not depend on its batch."""

    def check(self, model: nn.Module) -> None:
        model.eval()
        x, cat = windows(5, seed=3), torch.tensor([0, 1, 2, 3, 4])
        with torch.no_grad():
            whole = model(x, cat)
            others = {"one window at a time": torch.cat([model(x[i:i + 1], cat[i:i + 1]) for i in range(5)]),
                      "two passes of 3 and 2": torch.cat([model(x[:3], cat[:3]), model(x[3:], cat[3:])]),
                      "reversed order": model(x.flip(0), cat.flip(0)).flip(0)}
        for name, other in others.items():
            self.assertLess(float((whole - other).abs().max()), 1e-5, name)
        self.assertGreater(float(whole.std(0).min()), 1e-3)          # the windows do differ from each other

    def test_main_model_12_layers(self):
        self.check(built())

    def test_compact_model(self):
        self.check(built(variant="compact", tf_layers=4))

    def test_no_layer_keeps_batch_statistics(self):
        for variant in wavebp.VARIANTS:
            model = wavebp.build_sbpdbp(variant, tf_layers=4)
            self.assertEqual(list(model.buffers()), [], variant)     # no running mean / variance anywhere
            self.assertFalse(any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules()), variant)
            norms = [m for m in model.modules() if isinstance(m, (nn.InstanceNorm1d, nn.InstanceNorm2d))]
            self.assertTrue(norms and all(m.affine and not m.track_running_stats for m in norms), variant)


class StateDictTest(unittest.TestCase):
    """A checkpoint is a state_dict: one seed gives one start, and the keys are those of the plan's reference
    code (plan 5: a second copy of the model must agree key by key)."""

    KEYS = {("main", 12): 360, ("main", 4): 264, ("compact", 12): 292, ("compact", 4): 196}
    TOP = {"main": ["first", "enc", "bottom", "dec", "experts"], "compact": ["first", "enc", "bottom", "heads"]}
    NAMES = {"main": {"first", "enc", "conv", "down", "att", "q", "k", "v", "fc", "bottom", "dec", "up", "experts",
                      "body", "out"},
             "compact": {"first", "enc", "conv", "down", "att", "q", "k", "v", "fc", "bottom", "heads"}}

    def test_same_seed_gives_the_same_initial_weights(self):
        for variant in wavebp.VARIANTS:
            a, b, other = (built(seed, variant=variant, tf_layers=4).state_dict() for seed in (5, 5, 6))
            self.assertEqual(list(a), list(b), variant)
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a), variant)
            self.assertFalse(torch.equal(a["first.0.weight"], other["first.0.weight"]), variant)

    def test_key_list_is_stable(self):
        for (variant, layers), count in self.KEYS.items():
            with self.subTest(variant=variant, tf_layers=layers):
                keys = list(wavebp.build_sbpdbp(variant, tf_layers=layers).state_dict())
                self.assertEqual(len(keys), count)
                self.assertEqual(list(dict.fromkeys(k.split(".")[0] for k in keys)), self.TOP[variant])
                own = {part for k in keys if not k.startswith("bottom.tf.") for part in k.split(".")
                       if not part.isdigit() and part not in ("weight", "bias")}
                self.assertEqual(own, self.NAMES[variant])           # below bottom.tf the names are torch's
                self.assertEqual(sum(k.startswith("bottom.tf.layers.") for k in keys), 12 * layers)
                self.assertEqual(keys[:6], ["first.0.weight", "first.0.bias", "first.1.weight", "first.1.bias",
                                            "enc.0.conv.0.0.weight", "enc.0.conv.0.0.bias"])

    def test_loaded_state_dict_gives_the_same_output(self):
        x, cat = windows(2), torch.tensor([4, 1])
        for variant in wavebp.VARIANTS:
            source, target = (built(seed, variant=variant, tf_layers=4).eval() for seed in (1, 2))
            with torch.no_grad():
                before = target(x, cat)
                target.load_state_dict(source.state_dict())
                self.assertTrue(torch.equal(target(x, cat), source(x, cat)), variant)
                self.assertFalse(torch.allclose(before, source(x, cat), atol=1e-4), variant)


class BuildTest(unittest.TestCase):
    """build_sbpdbp is the one place that turns the config names into a model."""

    def test_variants_and_defaults(self):
        self.assertIsInstance(wavebp.build_sbpdbp(tf_layers=4), wavebp.WaveBPSBPDBP)
        self.assertIsInstance(wavebp.build_sbpdbp("compact", tf_layers=4), wavebp.CompactSBPDBP)
        default = wavebp.build_sbpdbp()
        self.assertEqual((len(default.bottom.tf.layers), len(default.experts), default.bottom.att.scale),
                         (12, 5, "sqrt_d"))
        self.assertEqual(len(wavebp.build_sbpdbp("compact", tf_layers=4).bottom.tf.layers), 4)

    def test_unknown_variant_is_rejected(self):
        for variant in ("waveform", "Main", ""):
            with self.assertRaises(ValueError):
                wavebp.build_sbpdbp(variant)

    def test_the_expert_index_is_required(self):
        model = wavebp.build_sbpdbp(tf_layers=4).eval()
        with self.assertRaises(TypeError), torch.no_grad():          # no silent "mean of all experts" as in MmFormer
            model(windows(1))


if __name__ == "__main__":
    unittest.main()
