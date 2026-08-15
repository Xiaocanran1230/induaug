import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "torch optional dependency is not installed"
)
class ModelTest(unittest.TestCase):
    def test_dit_objective_and_sampler_shapes(self):
        import torch

        from induaug.models import (
            DDIMSampler,
            DiffusionSchedule,
            IndustrialDiffusionObjective,
            IndustrialDiT,
        )

        model = IndustrialDiT(
            latent_channels=2,
            hidden_size=64,
            depth=2,
            num_heads=4,
            patch_size=2,
            category_sizes={
                name: 4 for name in ("product", "part", "material", "process", "defect")
            },
            adapter_rank=8,
        )
        batch = 2
        latent = torch.randn(batch, 2, 8, 8)
        categorical = {
            name: torch.zeros(batch, dtype=torch.long)
            for name in ("product", "part", "material", "process", "defect")
        }
        continuous = torch.rand(batch, 5)
        reference = torch.randn_like(latent)
        control = torch.rand(batch, 1, 8, 8)
        schedule = DiffusionSchedule(timesteps=10)
        losses = IndustrialDiffusionObjective(schedule)(
            model,
            latent,
            torch.rand(batch, 1, 8, 8),
            categorical,
            continuous,
            reference,
            control,
            timesteps=torch.tensor([2, 7]),
        )
        self.assertTrue(torch.isfinite(losses["loss"]))
        sample, mask = DDIMSampler(schedule).sample(
            model,
            latent.shape,
            categorical,
            continuous,
            reference,
            control,
            steps=3,
        )
        self.assertEqual(tuple(sample.shape), tuple(latent.shape))
        self.assertEqual(tuple(mask.shape), (batch, 1, 8, 8))


if __name__ == "__main__":
    unittest.main()
