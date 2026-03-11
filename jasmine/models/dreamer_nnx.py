import math
from enum import IntEnum
from typing import Any, Optional, Tuple

import flax
from flax import nnx
import jax
import jax.numpy as jnp


class Modality(IntEnum):
    LATENT = -1
    IMAGE = 0
    ACTION = 1
    PROPRIO = 2
    REGISTER = 3
    SPATIAL = 4
    SHORTCUT_SIGNAL = 5
    SHORTCUT_STEP = 6
    AGENT = 7


@flax.struct.dataclass
class TokenLayout:
    n_latents: int
    segments: Tuple[Tuple[Modality, int], ...]

    def S(self) -> int:
        return self.n_latents + sum(n for _, n in self.segments)

    def modality_ids(self) -> jax.Array:
        parts = []
        if self.n_latents > 0:
            parts.append(
                jnp.full((self.n_latents,), int(Modality.LATENT), dtype=jnp.int32)
            )
        for modality, count in self.segments:
            if count > 0:
                parts.append(jnp.full((count,), int(modality), dtype=jnp.int32))
        if parts:
            return jnp.concatenate(parts, axis=0)
        return jnp.zeros((0,), dtype=jnp.int32)

    def slices(self) -> dict[Modality, slice]:
        idx = 0
        out: dict[Modality, slice] = {}
        if self.n_latents > 0:
            out[Modality.LATENT] = slice(idx, idx + self.n_latents)
            idx += self.n_latents
        for modality, count in self.segments:
            if count > 0 and modality not in out:
                out[modality] = slice(idx, idx + count)
            idx += count
        return out


def sinusoid_table(
    n: int,
    d: int,
    base: float = 10000.0,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    pos = jnp.arange(n, dtype=dtype)[:, None]
    i = jnp.arange(d, dtype=dtype)[None, :]
    k = jnp.floor(i / 2.0)
    div = jnp.power(base, -(2.0 * k) / jnp.maximum(1.0, jnp.asarray(d, dtype=dtype)))
    angles = pos * div
    table = jnp.where((i % 2) == 0, jnp.sin(angles), jnp.cos(angles))
    return table.astype(dtype)


def add_sinusoidal_positions(tokens_btSd: jax.Array) -> jax.Array:
    _, T, S, D = tokens_btSd.shape
    pos_t = sinusoid_table(T, D, dtype=tokens_btSd.dtype)
    pos_s = sinusoid_table(S, D, dtype=tokens_btSd.dtype)
    scale = 1.0 / jnp.sqrt(jnp.asarray(D, dtype=tokens_btSd.dtype))
    return tokens_btSd + scale * (pos_t[None, :, None, :] + pos_s[None, None, :, :])


def _make_causal_mask(batch_size: int, length: int) -> jax.Array:
    mask = jnp.tril(jnp.ones((length, length), dtype=jnp.bool_))
    return jnp.broadcast_to(mask[None, None, :, :], (batch_size, 1, length, length))


class MAEReplacer(nnx.Module):
    def __init__(
        self,
        d_model: int,
        p_min: float = 0.0,
        p_max: float = 0.9,
        *,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.p_min = p_min
        self.p_max = p_max
        self.param_dtype = param_dtype
        self.mask_token = nnx.Param(
            jax.nn.initializers.normal(0.02)(rngs.params(), (self.d_model,), self.param_dtype)
        )

    def __call__(
        self,
        patches_btnd: jax.Array,
        *,
        rng: Optional[jax.Array],
        training: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        if not training:
            keep_prob = jnp.ones((*patches_btnd.shape[:2], 1), dtype=patches_btnd.dtype)
            patch_mask = jnp.zeros((*patches_btnd.shape[:3], 1), dtype=jnp.bool_)
            return patches_btnd, patch_mask, keep_prob

        if rng is None:
            raise ValueError("MAEReplacer requires an rng when training=True.")

        B, T, Np, _ = patches_btnd.shape
        p_rng, m_rng = jax.random.split(rng)
        p_bt = jax.random.uniform(
            p_rng,
            (B, T),
            minval=self.p_min,
            maxval=self.p_max,
            dtype=patches_btnd.dtype,
        )
        keep_prob_bt1 = 1.0 - p_bt[..., None]
        keep = jax.random.bernoulli(m_rng, keep_prob_bt1, (B, T, Np))[..., None]
        replaced = jnp.where(
            keep,
            patches_btnd,
            self.mask_token[...].reshape(1, 1, 1, self.d_model).astype(patches_btnd.dtype),
        )
        patch_mask = (~keep).astype(jnp.bool_)
        return replaced, patch_mask, keep_prob_bt1


class MLP(nnx.Module):
    def __init__(
        self,
        d_model: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        swiglu: bool = True,
        parity_2over3: bool = False,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout
        self.swiglu = swiglu
        self.parity_2over3 = parity_2over3
        self.dtype = dtype
        self.param_dtype = param_dtype

        mult = self.mlp_ratio
        if self.swiglu and self.parity_2over3:
            mult = self.mlp_ratio * (2.0 / 3.0)
        self.hidden = int(self.d_model * mult)

        fc_in_out = 2 * self.hidden if self.swiglu else self.hidden
        self.fc_in = nnx.Linear(
            in_features=self.d_model,
            out_features=fc_in_out,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.fc_out = nnx.Linear(
            in_features=self.hidden,
            out_features=self.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.drop1 = nnx.Dropout(self.dropout_rate, rngs=rngs)
        self.drop2 = nnx.Dropout(self.dropout_rate, rngs=rngs)

    def __call__(self, x: jax.Array, *, deterministic: bool) -> jax.Array:
        if self.swiglu:
            pre = self.fc_in(x)
            u, v = jnp.split(pre, 2, axis=-1)
            h = u * jax.nn.silu(v)
        else:
            h = jax.nn.gelu(self.fc_in(x))

        h = self.drop1(h, deterministic=deterministic)
        y = self.fc_out(h)
        y = self.drop2(y, deterministic=deterministic)
        return y


class SpaceSelfAttentionModality(nnx.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        modality_ids: jax.Array,
        n_latents: int,
        mode: str = "encoder",
        dropout: float = 0.0,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.n_heads = n_heads
        self.modality_ids = modality_ids
        self.n_latents = n_latents
        self.mode = mode
        self.dropout = dropout
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.modality_mask = self._build_modality_mask()
        self.attn = nnx.MultiHeadAttention(
            num_heads=self.n_heads,
            in_features=self.d_model,
            qkv_features=self.d_model,
            out_features=self.d_model,
            dropout_rate=self.dropout,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )

    def _build_modality_mask(self) -> jax.Array:
        S = int(self.modality_ids.shape[0])
        q_idx = jnp.arange(S)[:, None]
        k_idx = jnp.arange(S)[None, :]

        is_q_lat = q_idx < self.n_latents
        is_k_lat = k_idx < self.n_latents
        q_mod = self.modality_ids[q_idx]
        k_mod = self.modality_ids[k_idx]
        same_mod = q_mod == k_mod

        if self.mode == "encoder":
            allow_lat_q = jnp.ones((S, S), dtype=bool)
            allow_nonlat_q = same_mod
            mask = jnp.where(is_q_lat, allow_lat_q, allow_nonlat_q)
        elif self.mode == "decoder":
            allow_lat_q = is_k_lat
            allow_nonlat_q = jnp.logical_or(same_mod, is_k_lat)
            mask = jnp.where(is_q_lat, allow_lat_q, allow_nonlat_q)
        elif self.mode in ("wm_agent", "wm_agent_isolated"):
            is_agent_q = q_mod == int(Modality.AGENT)
            is_agent_k = k_mod == int(Modality.AGENT)
            is_action_q = q_mod == int(Modality.ACTION)
            is_action_k = k_mod == int(Modality.ACTION)
            is_obs_k = (
                (k_mod == int(Modality.SPATIAL))
                | (k_mod == int(Modality.REGISTER))
                | (k_mod == int(Modality.SHORTCUT_SIGNAL))
                | (k_mod == int(Modality.SHORTCUT_STEP))
            )
            is_obs_q = (
                (q_mod == int(Modality.SPATIAL))
                | (q_mod == int(Modality.REGISTER))
                | (q_mod == int(Modality.SHORTCUT_SIGNAL))
                | (q_mod == int(Modality.SHORTCUT_STEP))
            )
            allow_for_agent_q = jnp.where(
                self.mode == "wm_agent",
                jnp.ones((S, S), dtype=bool),
                jnp.zeros((S, S), dtype=bool),
            )
            allow_for_action_q = is_action_k
            allow_for_obs_q = is_obs_k | is_action_k
            allow_nonagent = jnp.where(
                is_action_q,
                allow_for_action_q,
                jnp.where(is_obs_q, allow_for_obs_q, jnp.zeros((S, S), dtype=bool)),
            )
            allow_nonagent = jnp.where(is_agent_k, False, allow_nonagent)
            mask = jnp.where(is_agent_q, allow_for_agent_q, allow_nonagent)
        else:
            raise ValueError(f"Unknown mode {self.mode}")

        return mask[None, None, :, :]

    def __call__(self, x: jax.Array, *, deterministic: bool) -> jax.Array:
        B, T, S, D = x.shape
        x_ = x.reshape(B * T, S, D)
        mask = jnp.broadcast_to(self.modality_mask, (B * T, 1, S, S))
        y_ = self.attn(
            x_, x_, mask=mask, deterministic=deterministic, decode=False
        )
        return y_.reshape(B, T, S, D)


class TimeSelfAttention(nnx.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        latents_only: bool = True,
        n_latents: int = 0,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.n_heads = n_heads
        self.dropout = dropout
        self.latents_only = latents_only
        self.n_latents = n_latents
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.attn = nnx.MultiHeadAttention(
            num_heads=self.n_heads,
            in_features=self.d_model,
            qkv_features=self.d_model,
            out_features=self.d_model,
            dropout_rate=self.dropout,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, *, deterministic: bool) -> jax.Array:
        B, T, S, D = x.shape
        if self.latents_only:
            if not (0 < self.n_latents <= S):
                raise ValueError("n_latents must be in (0, S] when latents_only=True")
            lat = x[:, :, : self.n_latents, :]
            lat_btld = lat.transpose(0, 2, 1, 3).reshape(B * self.n_latents, T, D)
            causal = _make_causal_mask(B * self.n_latents, T)
            out = self.attn(
                lat_btld,
                lat_btld,
                mask=causal,
                deterministic=deterministic,
                decode=False,
            )
            out = out.reshape(B, self.n_latents, T, D).transpose(0, 2, 1, 3)
            return x.at[:, :, : self.n_latents, :].set(out)

        x_bstd = x.transpose(0, 2, 1, 3).reshape(B * S, T, D)
        causal = _make_causal_mask(B * S, T)
        out = self.attn(
            x_bstd, x_bstd, mask=causal, deterministic=deterministic, decode=False
        )
        return out.reshape(B, S, T, D).transpose(0, 2, 1, 3)


class BlockCausalLayer(nnx.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_latents: int,
        modality_ids: jax.Array,
        space_mode: str,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        layer_index: int = 0,
        time_every: int = 4,
        latents_only_time: bool = True,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.layer_index = layer_index
        self.time_every = time_every
        self.space_norm = nnx.RMSNorm(
            num_features=d_model,
            epsilon=1e-6,
            dtype=param_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.space_attn = SpaceSelfAttentionModality(
            d_model=d_model,
            n_heads=n_heads,
            modality_ids=modality_ids,
            n_latents=n_latents,
            mode=space_mode,
            dropout=dropout,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.space_drop = nnx.Dropout(dropout, rngs=rngs)
        self.time_norm = nnx.RMSNorm(
            num_features=d_model,
            epsilon=1e-6,
            dtype=param_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.time_attn = TimeSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            latents_only=latents_only_time,
            n_latents=n_latents,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.time_drop = nnx.Dropout(dropout, rngs=rngs)
        self.mlp_norm = nnx.RMSNorm(
            num_features=d_model,
            epsilon=1e-6,
            dtype=param_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.mlp = MLP(
            d_model=d_model,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.mlp_drop = nnx.Dropout(dropout, rngs=rngs)

    def __call__(self, x: jax.Array, *, deterministic: bool) -> jax.Array:
        y = self.space_norm(x)
        y = self.space_attn(y, deterministic=deterministic)
        x = x + self.space_drop(y, deterministic=deterministic)

        if (self.layer_index + 1) % self.time_every == 0:
            y = self.time_norm(x)
            y = self.time_attn(y, deterministic=deterministic)
            x = x + self.time_drop(y, deterministic=deterministic)

        y = self.mlp_norm(x)
        y = self.mlp(y, deterministic=deterministic)
        x = x + self.mlp_drop(y, deterministic=deterministic)
        return x


class BlockCausalTransformer(nnx.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        depth: int,
        n_latents: int,
        modality_ids: jax.Array,
        space_mode: str,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        time_every: int = 4,
        latents_only_time: bool = True,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.layers = nnx.List(
            [
            BlockCausalLayer(
                d_model=d_model,
                n_heads=n_heads,
                n_latents=n_latents,
                modality_ids=modality_ids,
                space_mode=space_mode,
                dropout=dropout,
                mlp_ratio=mlp_ratio,
                layer_index=i,
                time_every=time_every,
                latents_only_time=latents_only_time,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            for i in range(depth)
            ]
        )

    def __call__(self, x: jax.Array, *, deterministic: bool) -> jax.Array:
        for layer in self.layers:
            x = layer(x, deterministic=deterministic)
        return x


class Encoder(nnx.Module):
    def __init__(
        self,
        d_model: int,
        n_latents: int,
        n_patches: int,
        n_heads: int,
        depth: int,
        d_bottleneck: int,
        d_patch: int,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        time_every: int = 4,
        latents_only_time: bool = True,
        mae_p_min: float = 0.0,
        mae_p_max: float = 0.9,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.n_latents = n_latents
        self.n_patches = n_patches
        self.n_heads = n_heads
        self.depth = depth
        self.d_bottleneck = d_bottleneck
        self.d_patch = d_patch
        self.dropout = dropout
        self.mlp_ratio = mlp_ratio
        self.time_every = time_every
        self.latents_only_time = latents_only_time
        self.dtype = dtype
        self.param_dtype = param_dtype

        self.patch_proj = nnx.Linear(
            in_features=self.d_patch,
            out_features=self.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.bottleneck_proj = nnx.Linear(
            in_features=self.d_model,
            out_features=self.d_bottleneck,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.layout = TokenLayout(
            n_latents=self.n_latents,
            segments=((Modality.IMAGE, self.n_patches),),
        )
        self.modality_ids = self.layout.modality_ids()
        self.transformer = BlockCausalTransformer(
            d_model=self.d_model,
            n_heads=self.n_heads,
            depth=self.depth,
            n_latents=self.n_latents,
            modality_ids=self.modality_ids,
            space_mode="encoder",
            dropout=self.dropout,
            mlp_ratio=self.mlp_ratio,
            time_every=self.time_every,
            latents_only_time=self.latents_only_time,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.latents = nnx.Param(
            jax.nn.initializers.normal(0.02)(
                rngs.params(), (self.n_latents, self.d_model), self.param_dtype
            )
        )
        self.mae = MAEReplacer(
            d_model=self.d_model,
            p_min=mae_p_min,
            p_max=mae_p_max,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        patch_tokens: jax.Array,
        *,
        deterministic: bool = True,
        mae_rng: Optional[jax.Array] = None,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        proj_patches = self.patch_proj(patch_tokens)
        proj_patches_masked, patch_mask, keep_prob = self.mae(
            proj_patches,
            rng=mae_rng,
            training=not deterministic,
        )
        B, T = proj_patches_masked.shape[:2]
        latents = jnp.broadcast_to(
            self.latents[None, None, ...],
            (B, T, self.n_latents, self.d_model),
        ).astype(proj_patches_masked.dtype)
        tokens = jnp.concatenate([latents, proj_patches_masked], axis=2)
        tokens = add_sinusoidal_positions(tokens)
        encoded_tokens = self.transformer(tokens, deterministic=deterministic)
        latent_tokens = encoded_tokens[:, :, : self.n_latents, :]
        proj_tokens = jnp.tanh(self.bottleneck_proj(latent_tokens))
        return proj_tokens, (patch_mask, keep_prob)


class Decoder(nnx.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        depth: int,
        n_latents: int,
        n_patches: int,
        d_bottleneck: int,
        d_patch: int,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        time_every: int = 4,
        latents_only_time: bool = True,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.n_heads = n_heads
        self.depth = depth
        self.n_latents = n_latents
        self.n_patches = n_patches
        self.d_bottleneck = d_bottleneck
        self.d_patch = d_patch
        self.dropout = dropout
        self.mlp_ratio = mlp_ratio
        self.time_every = time_every
        self.latents_only_time = latents_only_time
        self.dtype = dtype
        self.param_dtype = param_dtype

        self.layout = TokenLayout(
            n_latents=self.n_latents,
            segments=((Modality.IMAGE, self.n_patches),),
        )
        self.modality_ids = self.layout.modality_ids()
        self.up_proj = nnx.Linear(
            in_features=self.d_bottleneck,
            out_features=self.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.patch_queries = nnx.Param(
            jax.nn.initializers.normal(0.02)(
                rngs.params(), (self.n_patches, self.d_model), self.param_dtype
            )
        )
        self.patch_head = nnx.Linear(
            in_features=self.d_model,
            out_features=self.d_patch,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.transformer = BlockCausalTransformer(
            d_model=self.d_model,
            n_heads=self.n_heads,
            depth=self.depth,
            n_latents=self.n_latents,
            modality_ids=self.modality_ids,
            space_mode="decoder",
            dropout=self.dropout,
            mlp_ratio=self.mlp_ratio,
            time_every=self.time_every,
            latents_only_time=self.latents_only_time,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )

    def __call__(self, z: jax.Array, *, deterministic: bool = True) -> jax.Array:
        B, T, N_l, _ = z.shape
        latents = jnp.tanh(self.up_proj(z))
        patches = jnp.broadcast_to(
            self.patch_queries[None, None, ...],
            (B, T, self.n_patches, self.d_model),
        ).astype(latents.dtype)
        tokens = jnp.concatenate([latents, patches], axis=2)
        tokens = add_sinusoidal_positions(tokens)
        x = self.transformer(tokens, deterministic=deterministic)
        x_patches = x[:, :, N_l:, :]
        return jax.nn.sigmoid(self.patch_head(x_patches))


class ActionEncoder(nnx.Module):
    def __init__(
        self,
        d_model: int,
        n_keyboard: int = 5,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.n_keyboard = n_keyboard
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.base_emb = nnx.Param(
            jax.nn.initializers.normal(0.02)(
                rngs.params(), (self.d_model,), self.param_dtype
            )
        )
        self.emb_key = nnx.Embed(
            self.n_keyboard,
            self.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        actions: Optional[jax.Array],
        batch_time_shape: Optional[Tuple[int, int]] = None,
        as_tokens: bool = True,
    ) -> jax.Array:
        if actions is None:
            if batch_time_shape is None:
                raise ValueError("batch_time_shape is required when actions is None")
            B, T = batch_time_shape
            out = jnp.broadcast_to(self.base_emb[...], (B, T, self.d_model))
        else:
            out = self.emb_key(actions) + self.base_emb[...]
        if as_tokens:
            out = out[:, :, None, :]
        return out


class Dynamics(nnx.Module):
    def __init__(
        self,
        d_model: int,
        d_bottleneck: int,
        d_spatial: int,
        n_spatial: int,
        n_register: int,
        n_agent: int,
        n_heads: int,
        depth: int,
        k_max: int,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        time_every: int = 4,
        space_mode: str = "wm_agent_isolated",
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        if d_spatial % d_bottleneck != 0:
            raise ValueError("d_spatial must be divisible by d_bottleneck")
        self.d_model = d_model
        self.d_bottleneck = d_bottleneck
        self.d_spatial = d_spatial
        self.n_spatial = n_spatial
        self.n_register = n_register
        self.n_agent = n_agent
        self.n_heads = n_heads
        self.depth = depth
        self.k_max = k_max
        self.dropout = dropout
        self.mlp_ratio = mlp_ratio
        self.time_every = time_every
        self.space_mode = space_mode
        self.dtype = dtype
        self.param_dtype = param_dtype

        self.spatial_proj = nnx.Linear(
            in_features=self.d_spatial,
            out_features=self.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.register_tokens = nnx.Param(
            jax.nn.initializers.normal(0.02)(
                rngs.params(), (self.n_register, self.d_model), self.param_dtype
            )
        )
        self.action_encoder = ActionEncoder(
            d_model=self.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )

        segments = [
            (Modality.ACTION, 1),
            (Modality.SHORTCUT_SIGNAL, 1),
            (Modality.SHORTCUT_STEP, 1),
            (Modality.SPATIAL, self.n_spatial),
            (Modality.REGISTER, self.n_register),
        ]
        if self.n_agent > 0:
            segments.append((Modality.AGENT, self.n_agent))
        self.layout = TokenLayout(n_latents=0, segments=tuple(segments))
        slices = self.layout.slices()
        self.spatial_slice = slices[Modality.SPATIAL]
        self.agent_slice = slices.get(Modality.AGENT, slice(0, 0))
        self.modality_ids = self.layout.modality_ids()

        self.transformer = BlockCausalTransformer(
            d_model=self.d_model,
            n_heads=self.n_heads,
            depth=self.depth,
            n_latents=0,
            modality_ids=self.modality_ids,
            space_mode=self.space_mode,
            dropout=self.dropout,
            mlp_ratio=self.mlp_ratio,
            time_every=self.time_every,
            latents_only_time=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.num_step_bins = int(math.log2(self.k_max)) + 1
        self.step_embed = nnx.Embed(
            self.num_step_bins,
            self.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.signal_embed = nnx.Embed(
            self.k_max + 1,
            self.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.flow_x_head = nnx.Linear(
            in_features=self.d_model,
            out_features=self.d_spatial,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=jax.nn.initializers.zeros,
            bias_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )

    def __call__(
        self,
        actions: Optional[jax.Array],
        step_idxs: jax.Array,
        signal_idxs: jax.Array,
        packed_enc_tokens: jax.Array,
        *,
        agent_tokens: Optional[jax.Array] = None,
        deterministic: bool = True,
    ) -> tuple[jax.Array, Optional[jax.Array]]:
        spatial_tokens = self.spatial_proj(packed_enc_tokens)
        action_tokens = self.action_encoder(
            actions,
            batch_time_shape=spatial_tokens.shape[:2],
            as_tokens=True,
        )
        B, T = spatial_tokens.shape[:2]
        register_tokens = jnp.broadcast_to(
            self.register_tokens[None, None, ...],
            (B, T, self.n_register, self.d_model),
        ).astype(spatial_tokens.dtype)
        step_tok = self.step_embed(step_idxs)[:, :, None, :]
        signal_tok = self.signal_embed(signal_idxs)[:, :, None, :]

        if self.n_agent > 0:
            if agent_tokens is None:
                agent_tokens = jnp.zeros(
                    (B, T, self.n_agent, self.d_model), dtype=spatial_tokens.dtype
                )
            toks = [
                action_tokens,
                signal_tok,
                step_tok,
                spatial_tokens,
                register_tokens,
                agent_tokens,
            ]
        else:
            toks = [action_tokens, signal_tok, step_tok, spatial_tokens, register_tokens]

        tokens = jnp.concatenate(toks, axis=2)
        tokens = add_sinusoidal_positions(tokens)
        x = self.transformer(tokens, deterministic=deterministic)
        spatial_out = x[:, :, self.spatial_slice, :]
        x1_hat = self.flow_x_head(spatial_out)
        h_t = x[:, :, self.agent_slice, :] if self.n_agent > 0 else None
        return x1_hat, h_t


class TaskEmbedder(nnx.Module):
    def __init__(
        self,
        d_model: int,
        n_agent: int = 1,
        use_ids: bool = True,
        n_tasks: int = 128,
        d_task: int = 64,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.n_agent = n_agent
        self.use_ids = use_ids
        self.n_tasks = n_tasks
        self.d_task = d_task
        self.dtype = dtype
        self.param_dtype = param_dtype
        if self.use_ids:
            self.task_table = nnx.Embed(
                self.n_tasks,
                self.d_model,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                rngs=rngs,
            )
            self.task_proj = None
        else:
            self.task_proj = nnx.Linear(
                in_features=self.d_task,
                out_features=self.d_model,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                rngs=rngs,
            )
            self.task_table = None
        self.agent_base = nnx.Param(
            jax.nn.initializers.normal(0.02)(
                rngs.params(), (self.d_model,), self.param_dtype
            )
        )

    def __call__(self, task: jax.Array, B: int, T: int) -> jax.Array:
        if self.use_ids:
            if self.task_table is None:
                raise ValueError("task_table is not initialized")
            emb = self.task_table(task)
        else:
            if self.task_proj is None:
                raise ValueError("task_proj is not initialized")
            emb = self.task_proj(task)
        x = emb + self.agent_base[None, :]
        return jnp.broadcast_to(x[:, None, None, :], (B, T, self.n_agent, self.d_model))


class PolicyHeadMTP(nnx.Module):
    def __init__(
        self,
        d_model: int,
        action_dim: int,
        L: int = 8,
        kind: str = "categorical",
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        swiglu: bool = True,
        parity_2over3: bool = False,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.kind = kind
        self.projector = MLP(
            d_model=d_model,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            swiglu=swiglu,
            parity_2over3=parity_2over3,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.out = nnx.LinearGeneral(
            in_features=d_model,
            out_features=(L, action_dim),
            axis=-1,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, h_t: jax.Array, *, deterministic: bool = True) -> jax.Array:
        return self.out(self.projector(h_t, deterministic=deterministic))


class RewardHeadMTP(nnx.Module):
    def __init__(
        self,
        d_model: int,
        L: int = 8,
        num_bins: int = 101,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        swiglu: bool = True,
        parity_2over3: bool = False,
        log_low: float = -8.0,
        log_high: float = 8.0,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.projector = MLP(
            d_model=d_model,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            swiglu=swiglu,
            parity_2over3=parity_2over3,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.out = nnx.LinearGeneral(
            in_features=d_model,
            out_features=(L, num_bins),
            axis=-1,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.centers_log = jnp.linspace(log_low, log_high, num_bins)

    def __call__(
        self,
        h_t: jax.Array,
        *,
        deterministic: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        logits = self.out(self.projector(h_t, deterministic=deterministic))
        return logits, self.centers_log


class ValueHead(nnx.Module):
    def __init__(
        self,
        d_model: int,
        num_bins: int = 101,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        swiglu: bool = True,
        parity_2over3: bool = False,
        log_low: float = -8.0,
        log_high: float = 8.0,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.projector = MLP(
            d_model=d_model,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            swiglu=swiglu,
            parity_2over3=parity_2over3,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.out = nnx.LinearGeneral(
            in_features=d_model,
            out_features=num_bins,
            axis=-1,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.centers_log = jnp.linspace(log_low, log_high, num_bins)

    def __call__(
        self,
        h_t: jax.Array,
        *,
        deterministic: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        logits = self.out(self.projector(h_t, deterministic=deterministic))
        return logits, self.centers_log
