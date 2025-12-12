from __future__ import annotations

from typing import Optional, Dict, Any, Tuple

import torch.nn as nn
from tensordict import TensorDict
from torch import Tensor

from rl4co.envs import RL4COEnvBase
from rl4co.models.zoo.aminterpret_student.encoder import AttentionModelEncoderInterpretStudent
from rl4co.models.zoo.am.decoder import (
    AttentionModelDecoder,
)
import torch

class GatingNet(nn.Module):
    """
    Gating network using AM-Interpreter-Student style encoder + context embedding.
    Output: per-sample gating probability over student models.

    This reuses the exact structure used by AM Decoder to form its Query:
        Q = step_context + graph_context
    """

    def __init__(
        self,
        env_name: str = "tsp",
        embed_dim: int = 64,
        num_encoder_layers: int = 3,
        num_heads: int = 3,
        normalization: str = "batch",
        feedforward_hidden: int = 64,

        # gating output
        num_students: int = 3,

        # decoder options (for embedding only; we do not do pointer attention here)
        linear_bias: bool = False,
        use_graph_context: bool = True,
  
        sdpa_fn=None,
        moe_kwargs: Optional[Dict[str, Any]] = None,
        

        # optional injected modules
        init_embedding: nn.Module | None = None,
        net: nn.Module | None = None,
        context_embedding: nn.Module | None = None,
        dynamic_embedding: nn.Module | None = None,
        pointer: nn.Module | None = None,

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
        self.embed_dim = embed_dim
        self.num_students = num_students
        self.use_graph_context = use_graph_context

        # ----------------------------------------------------
        # 1. Static Encoder (same as StudentModel encoder)
        # ----------------------------------------------------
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

        # ----------------------------------------------------
        # 2. Context embedding (same as decoder constructor)
        # ----------------------------------------------------
        self.context_embedding = (
            context_embedding
            if context_embedding is not None
            else AttentionModelDecoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                env_name=env_name,
                context_embedding=None,  # AMStudent handles this
                dynamic_embedding=None,
                pointer=None,
                use_graph_context=use_graph_context,
            ).context_embedding
        )

        # ----------------------------------------------------
        # 3. Dynamic embedding (same as decoder)
        # ----------------------------------------------------
        self.dynamic_embedding = (
            dynamic_embedding
            if dynamic_embedding is not None
            else AttentionModelDecoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                env_name=env_name,
            ).dynamic_embedding
        )

        # ----------------------------------------------------
        # 4. Graph context projection (same as decoder)
        # ----------------------------------------------------
        self.project_fixed_context = nn.Linear(embed_dim, embed_dim, bias=linear_bias)

        # ----------------------------------------------------
        # 5. Final router → student probabilities
        # ----------------------------------------------------
        self.router = nn.Linear(embed_dim, num_students)


    # ============================================================
    # Forward: compute Q = step_context + graph_context, then softmax
    # ============================================================
    def forward(self, td: TensorDict) -> Tensor:
        """
        Inputs:
            td: TensorDict containing environment state
        Output:
            probs: [B, num_students] softmax gating weights
        """

        B = td.batch_size[0]

        # ----------------------------------------------------
        # 1. Encode static embeddings
        # ----------------------------------------------------
        embeddings, _ = self.encoder(td)                 # [B, N, D]

        # ----------------------------------------------------
        # 2. Compute static graph context (same as decoder)
        # ----------------------------------------------------
        if self.use_graph_context:
            graph_context = self.project_fixed_context(embeddings.mean(1))   # [B, D]
        else:
            graph_context = torch.zeros_like(embeddings[:, 0, :])            # [B, D]

        # ----------------------------------------------------
        # 3. step_context = context_embedding(node_embeds, td)
        # ----------------------------------------------------
        step_context = self.context_embedding(embeddings, td)   # [B, D]

        # ----------------------------------------------------
        # 4. Combine to form query: Q = step_context + graph_context
        # ----------------------------------------------------
        Q = step_context + graph_context                        # [B, D]

        # ----------------------------------------------------
        # 5. Router → softmax over students
        # ----------------------------------------------------
        logits = self.router(Q)                                 # [B, num_students]
        probs = torch.softmax(logits, dim=-1)                   # [B, num_students]

        return probs
