"""
amp_ldm/models/esm_encoder.py
==============================
Thin wrapper around HuggingFace ESM-2 that:
  • Tokenises raw AA strings or pre-tokenised integer tensors
  • Returns per-position embeddings [B, L, D_esm]
  • Optionally fine-tunes the last N transformer layers; freezes the rest
"""

from __future__ import annotations
import logging
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


class ESMEncoder(nn.Module):
    """
    Parameters
    ----------
    model_name       : HuggingFace model ID, e.g. "facebook/esm2_t6_8M_UR50D"
    freeze_encoder   : if True, freeze all but `finetune_last_n_layers`
    finetune_last_n_layers : number of last transformer blocks to fine-tune
    """

    def __init__(
        self,
        model_name: str = "facebook/esm2_t6_8M_UR50D",
        freeze_encoder: bool = True,
        finetune_last_n_layers: int = 2,
    ):
        super().__init__()
        try:
            from transformers import EsmModel, EsmTokenizer
        except ImportError:
            raise ImportError("Install transformers: pip install transformers")

        log.info(f"Loading ESM model: {model_name}")
        self.tokenizer = EsmTokenizer.from_pretrained(model_name)
        self.esm       = EsmModel.from_pretrained(model_name)
        self.esm_dim   = self.esm.config.hidden_size

        # ── Freezing strategy ────────────────────────────────────────────
        if freeze_encoder:
            for param in self.esm.parameters():
                param.requires_grad = False
            # Unfreeze last N encoder layers
            if finetune_last_n_layers > 0 and hasattr(self.esm, "encoder"):
                layers = self.esm.encoder.layer
                for layer in layers[-finetune_last_n_layers:]:
                    for param in layer.parameters():
                        param.requires_grad = True
            trainable = sum(p.numel() for p in self.esm.parameters() if p.requires_grad)
            log.info(f"ESM frozen; trainable params = {trainable:,}")

    # ------------------------------------------------------------------
    def tokenize(
        self,
        sequences: List[str],
        max_length: int = 52,        # +2 for BOS/EOS tokens
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """Tokenise a list of AA strings using the ESM tokenizer."""
        enc = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding="max_length",
            max_length=max_length,
            truncation=True,
        )
        if device is not None:
            enc = {k: v.to(device) for k, v in enc.items()}
        return enc

    # ------------------------------------------------------------------
    def forward(
        self,
        sequences: Optional[List[str]] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        max_length: int = 52,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        last_hidden : [B, L_esm, D_esm]   per-position embeddings (incl. BOS/EOS)
        attn_mask   : [B, L_esm]           True for real tokens
        """
        if sequences is not None:
            device = next(self.esm.parameters()).device
            enc = self.tokenize(sequences, max_length=max_length, device=device)
            input_ids    = enc["input_ids"]
            attention_mask = enc["attention_mask"]

        assert input_ids is not None, "Provide either sequences or input_ids"

        out = self.esm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )
        return out.last_hidden_state, attention_mask.bool()

    # ------------------------------------------------------------------
    def embed_sequences(
        self,
        sequences: List[str],
        max_length: int = 52,
        strip_special: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convenience wrapper that strips BOS/EOS tokens so the output
        length matches the input peptide length (padded to max_length-2).

        Returns
        -------
        hidden : [B, max_length-2, D_esm]
        mask   : [B, max_length-2]   True = real AA position
        """
        hidden, mask = self.forward(sequences=sequences, max_length=max_length)
        if strip_special:
            # ESM adds BOS at position 0 and EOS at the last real position.
            # Slice [1 : max_length-1] to remove them.
            hidden = hidden[:, 1:max_length - 1, :]
            mask   = mask[:, 1:max_length - 1]
        return hidden, mask
