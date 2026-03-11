import unittest

from flax import nnx
import jax
import jax.numpy as jnp

from jasmine.models.dreamer_nnx import Decoder, Dynamics, Encoder


class DreamerNNXTest(unittest.TestCase):
    def test_encoder_decoder_shapes(self):
        encoder = Encoder(
            d_model=32,
            n_latents=8,
            n_patches=16,
            n_heads=4,
            depth=2,
            d_bottleneck=12,
            d_patch=48,
            rngs=nnx.Rngs(0),
        )
        patches = jnp.ones((2, 4, 16, 48), dtype=jnp.float32)
        z, (patch_mask, keep_prob) = encoder(
            patches, deterministic=False, mae_rng=jax.random.key(1)
        )
        self.assertEqual(z.shape, (2, 4, 8, 12))
        self.assertEqual(patch_mask.shape, (2, 4, 16, 1))
        self.assertEqual(keep_prob.shape, (2, 4, 1))

        decoder = Decoder(
            d_model=32,
            n_heads=4,
            depth=2,
            n_latents=8,
            n_patches=16,
            d_bottleneck=12,
            d_patch=48,
            rngs=nnx.Rngs(2),
        )
        recon = decoder(z, deterministic=True)
        self.assertEqual(recon.shape, (2, 4, 16, 48))
        self.assertTrue(jnp.isfinite(recon).all())

    def test_dynamics_shapes(self):
        dynamics = Dynamics(
            d_model=64,
            d_bottleneck=12,
            d_spatial=24,
            n_spatial=8,
            n_register=2,
            n_agent=1,
            n_heads=4,
            depth=2,
            k_max=8,
            rngs=nnx.Rngs(3),
        )
        x1_hat, h_t = dynamics(
            actions=jnp.zeros((2, 4), dtype=jnp.int32),
            step_idxs=jnp.zeros((2, 4), dtype=jnp.int32),
            signal_idxs=jnp.zeros((2, 4), dtype=jnp.int32),
            packed_enc_tokens=jnp.ones((2, 4, 8, 24), dtype=jnp.float32),
            deterministic=True,
        )
        self.assertEqual(x1_hat.shape, (2, 4, 8, 24))
        self.assertEqual(h_t.shape, (2, 4, 1, 64))
        self.assertTrue(jnp.isfinite(x1_hat).all())
        self.assertTrue(jnp.isfinite(h_t).all())


if __name__ == "__main__":
    unittest.main()
