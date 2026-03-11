import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from jasmine.models.dreamer_tokenizer import TokenizerDreamer


class DreamerTokenizerTest(unittest.TestCase):
    def test_forward_shapes(self):
        tokenizer = TokenizerDreamer(
            image_height=32,
            image_width=32,
            in_dim=3,
            model_dim=64,
            latent_dim=16,
            num_latents=8,
            patch_size=4,
            num_blocks=2,
            num_heads=4,
            dropout=0.0,
            max_mask_ratio=0.75,
            param_dtype=jnp.float32,
            dtype=jnp.float32,
            rngs=nnx.Rngs(0),
        )
        batch = {
            "videos": jnp.ones((2, 4, 32, 32, 3), dtype=jnp.float32),
            "rng": jax.random.key(1),
        }
        outputs = tokenizer(batch, training=True)
        self.assertEqual(outputs["z"].shape, (2, 4, 8, 16))
        self.assertEqual(outputs["recon"].shape, (2, 4, 32, 32, 3))
        self.assertEqual(outputs["patch_mask"].shape, (2, 4, 64, 1))

    def test_optimizer_step(self):
        tokenizer = TokenizerDreamer(
            image_height=32,
            image_width=32,
            in_dim=3,
            model_dim=64,
            latent_dim=16,
            num_latents=8,
            patch_size=4,
            num_blocks=2,
            num_heads=4,
            dropout=0.0,
            max_mask_ratio=0.75,
            param_dtype=jnp.float32,
            dtype=jnp.float32,
            rngs=nnx.Rngs(2),
        )
        optimizer = nnx.ModelAndOptimizer(tokenizer, optax.adam(1e-3))
        batch = {
            "videos": jnp.ones((2, 4, 32, 32, 3), dtype=jnp.float32),
            "rng": jax.random.key(3),
        }

        def loss_fn(model):
            outputs = model(batch, training=True)
            patch_mask = outputs["patch_mask"].astype(jnp.float32)
            patch_sqerr = jnp.square(
                outputs["patches"].astype(jnp.float32)
                - outputs["patch_recon"].astype(jnp.float32)
            )
            denom = jnp.maximum(
                patch_mask.sum() * patch_sqerr.shape[-1],
                jnp.asarray(1.0, dtype=jnp.float32),
            )
            return jnp.sum(patch_sqerr * patch_mask) / denom

        before = optimizer.model.encoder.latents[...].copy()
        loss, grads = nnx.value_and_grad(loss_fn)(optimizer.model)
        optimizer.update(grads)
        after = optimizer.model.encoder.latents[...]
        self.assertTrue(jnp.isfinite(loss))
        self.assertFalse(jnp.allclose(before, after))


if __name__ == "__main__":
    unittest.main()
