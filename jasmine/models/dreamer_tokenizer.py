from typing import Dict, Tuple

from flax import nnx
import jax
import jax.numpy as jnp

from jasmine.models.dreamer_nnx import Decoder, Encoder
from jasmine.utils.preprocess import patchify, unpatchify


class TokenizerDreamer(nnx.Module):
    """Dreamer-style continuous latent tokenizer with native NNX modules."""

    def __init__(
        self,
        image_height: int,
        image_width: int,
        in_dim: int,
        model_dim: int,
        latent_dim: int,
        num_latents: int,
        patch_size: int,
        num_blocks: int,
        num_heads: int,
        dropout: float,
        max_mask_ratio: float,
        *,
        min_mask_ratio: float = 0.0,
        mlp_ratio: float | None = None,
        time_every: int = 4,
        param_dtype: jnp.dtype,
        dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        self.image_height = image_height
        self.image_width = image_width
        self.in_dim = in_dim
        self.model_dim = model_dim
        self.latent_dim = latent_dim
        self.num_latents = num_latents
        self.patch_size = patch_size
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.dropout = dropout
        self.max_mask_ratio = max_mask_ratio
        self.min_mask_ratio = min_mask_ratio
        self.mlp_ratio = (
            mlp_ratio if mlp_ratio is not None else float(model_dim * 4) / float(model_dim)
        )
        self.time_every = time_every
        self.param_dtype = param_dtype
        self.dtype = dtype
        self.n_patches = (self.image_height // self.patch_size) * (
            self.image_width // self.patch_size
        )
        self.d_patch = self.in_dim * self.patch_size**2

        self.encoder = Encoder(
            d_model=self.model_dim,
            n_latents=self.num_latents,
            n_patches=self.n_patches,
            n_heads=self.num_heads,
            depth=self.num_blocks,
            d_bottleneck=self.latent_dim,
            d_patch=self.d_patch,
            dropout=self.dropout,
            mlp_ratio=self.mlp_ratio,
            time_every=self.time_every,
            mae_p_min=self.min_mask_ratio,
            mae_p_max=self.max_mask_ratio,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.decoder = Decoder(
            d_model=self.model_dim,
            n_heads=self.num_heads,
            depth=self.num_blocks,
            n_latents=self.num_latents,
            n_patches=self.n_patches,
            d_bottleneck=self.latent_dim,
            d_patch=self.d_patch,
            dropout=self.dropout,
            mlp_ratio=self.mlp_ratio,
            time_every=self.time_every,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )

    def __call__(
        self, batch: Dict[str, jax.Array], training: bool = True
    ) -> Dict[str, jax.Array]:
        videos_BTHWC = batch["videos"]
        rng = batch.get("rng")
        outputs = self.mask_and_encode(videos_BTHWC, rng=rng, training=training)
        recon_BTNP = self.decoder(outputs["z"], deterministic=not training)
        recon_BTHWC = unpatchify(recon_BTNP, self.patch_size, self.image_height, self.image_width)
        outputs["patch_recon"] = recon_BTNP
        outputs["recon"] = recon_BTHWC.astype(jnp.float32)
        return outputs

    def mask_and_encode(
        self,
        videos: jax.Array,
        rng: jax.Array | None,
        training: bool = True,
    ) -> Dict[str, jax.Array]:
        patch_BTNP = patchify(videos, self.patch_size).astype(self.dtype)
        z_BTNL, (patch_mask_BTNP1, keep_prob_BT1) = self.encoder(
            patch_BTNP,
            deterministic=not training,
            mae_rng=rng,
        )
        outputs = {
            "z": z_BTNL,
            "patches": patch_BTNP,
            "patch_mask": patch_mask_BTNP1,
            "keep_prob": keep_prob_BT1,
        }
        return outputs

    def decode(self, z_BTNL: jax.Array, video_hw: Tuple[int, int]) -> jax.Array:
        recon_BTNP = self.decoder(z_BTNL, deterministic=True)
        return unpatchify(recon_BTNP, self.patch_size, *video_hw).astype(jnp.float32)
