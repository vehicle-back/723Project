from __future__ import annotations

from typing import Optional, Dict, Any, Tuple

import torch.nn as nn
from tensordict import TensorDict
from torch import Tensor

from rl4co.envs import RL4COEnvBase
from rl4co.models.zoo.aminterpret_student.encoder import AttentionModelEncoderInterpretStudent
from rl4co.models.zoo.aminterpret_student.decoder import (
    AttentionModelDecoderInterpretStudent,
    PrecomputedCache,
)


class StudentModel(nn.Module):
    """
    Student model for supervised/distillation.
    Pure nn.Module, no RL4CO Policy. 
    External code controls rollout + loss.
    """

    def __init__(
        self,
        env_name: str = "tsp",
        embed_dim: int = 128,
        num_encoder_layers: int = 3,
        num_heads: int = 8,
        normalization: str = "batch",
        feedforward_hidden: int = 512,

        # decoder options
        mask_inner: bool = True,
        out_bias_pointer_attn: bool = False,
        linear_bias: bool = False,
        use_graph_context: bool = True,
        check_nan: bool = True,
        sdpa_fn=None,
        moe_kwargs: Optional[Dict[str, Any]] = None,
        save_interpretation: bool = True,
        max_interpretation_steps: int = 200,
        sparse_attention: bool = True,

        # optional injected modules
        init_embedding: nn.Module | None = None,
        net: nn.Module | None = None,
        context_embedding: nn.Module | None = None,
        dynamic_embedding: nn.Module | None = None,
        pointer: nn.Module | None = None,

        # pass-through kwargs
        encoder_kwargs: Optional[Dict[str, Any]] = None,
        decoder_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()

        if encoder_kwargs is None:
            encoder_kwargs = {}
        if decoder_kwargs is None:
            decoder_kwargs = {}

        # support passing env instance
        if isinstance(env_name, RL4COEnvBase):
            env_name = env_name.name
        self.env_name = env_name

        # ---- Encoder (static node embeddings) ----
        self.encoder = AttentionModelEncoderInterpretStudent(
            embed_dim=embed_dim,
            init_embedding=init_embedding,
            env_name=env_name,
            num_heads=num_heads,
            num_layers=num_encoder_layers,
            normalization=normalization,
            feedforward_hidden=feedforward_hidden,
            net=net,
            sdpa_fn=sdpa_fn,
            moe_kwargs=moe_kwargs or {},
            **encoder_kwargs,
        )

        # ---- Decoder (per-step logits) ----
        self.decoder = AttentionModelDecoderInterpretStudent(
            embed_dim=embed_dim,
            num_heads=num_heads,
            env_name=env_name,
            context_embedding=context_embedding,
            dynamic_embedding=dynamic_embedding,
            mask_inner=mask_inner,
            out_bias_pointer_attn=out_bias_pointer_attn,
            linear_bias=linear_bias,
            use_graph_context=use_graph_context,
            check_nan=check_nan,
            sdpa_fn=sdpa_fn,
            pointer=pointer,
            moe_kwargs=moe_kwargs or {},
            save_interpretation=save_interpretation,
            max_interpretation_steps=max_interpretation_steps,
            sparse_attention=sparse_attention,
            **decoder_kwargs,
        )

    # ---------------------------------------------------
    # Encoder wrapper
    # ---------------------------------------------------
    def encode(
        self,
        td: TensorDict,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Run encoder.
        Returns:
            embeddings: [B, N, D]  (static)
            init_h:     [B, N, D]  (for interpretation)
        """
        embeddings, init_h = self.encoder(td, mask)
        return embeddings, init_h

    # ---------------------------------------------------
    # Precompute decoder KV cache (static)
    # ---------------------------------------------------
    def precompute_cache(
        self,
        embeddings: Tensor,
        num_starts: int = 0,
    ) -> PrecomputedCache:
        """
        Compute KV cache once per instance.
        Used for fast and stable multi-step decoding.
        """
        return self.decoder._precompute_cache(embeddings, num_starts=num_starts)

    # ---------------------------------------------------
    # Single decoding step
    # ---------------------------------------------------
    def decode_step(
        self,
        td: TensorDict,
        cache: PrecomputedCache,
        num_starts: int = 0,
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute logits/mask for one step.
        cache contains static K/V + graph context.
        """
        logits, mask = self.decoder(td, cache, num_starts=num_starts)
        return logits, mask

    # ---------------------------------------------------
    # Convenience forward (encode → cache → decode once)
    # ---------------------------------------------------
    def forward(
        self,
        td: TensorDict,
        mask: Optional[Tensor] = None,
        num_starts: int = 0,
        cache: Optional[PrecomputedCache] = None,
    ) -> Tuple[Tensor, Tensor, PrecomputedCache]:
        """
        If cache=None:
            encode + precompute cache + decode one step.
        Else:
            decode only (no re-encoding).
        """
        if cache is None:
            embeddings, _ = self.encode(td, mask)
            cache = self.precompute_cache(embeddings, num_starts=num_starts)

        logits, action_mask = self.decode_step(td, cache, num_starts=num_starts)
        return logits, action_mask, cache

