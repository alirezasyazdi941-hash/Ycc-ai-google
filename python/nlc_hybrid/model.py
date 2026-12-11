"""YCCA NLC Hybrid-Plus Modular 10-Subsystem PyTorch Architecture.

Subsystems:
1. Persian-first Bilingual Tokenizer (python/nlc_hybrid/tokenizer.py)
2. Transformer-based Language Encoder
3. Independent Causal Language Decoder (autoregressive generation, distinct from classification heads)
4. Semantic Representation Engine
5. Relation Extraction Heads
6. Multi-Task Reasoning Heads
7. Uncertainty Estimation Head
8. Context & Neural Memory
9. Experience Learning Adapter
10. Continual Learning Controller (python/nlc_hybrid/continual.py)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - surfaced clearly when PyTorch is absent
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


NLC_PRESETS: Dict[str, Dict[str, Any]] = {
    "small": {
        "d_model": 256,
        "n_heads": 4,
        "n_layers": 2,
        "d_ff": 768,
        "vocab_capacity": 2048,
        "max_seq_len": 128,
        "mem_slots": 512,
        "reasoning_max_steps": 3,
        "adapter_rank": 16,
    },
    "medium": {
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 4,
        "d_ff": 1536,
        "vocab_capacity": 4096,
        "max_seq_len": 128,
        "mem_slots": 1024,
        "reasoning_max_steps": 4,
        "adapter_rank": 32,
    },
    "large": {
        "d_model": 640,
        "n_heads": 8,
        "n_layers": 6,
        "d_ff": 2048,
        "vocab_capacity": 8192,
        "max_seq_len": 128,
        "mem_slots": 2048,
        "reasoning_max_steps": 4,
        "adapter_rank": 32,
    },
    "xl": {
        "d_model": 640,
        "n_heads": 8,
        "n_layers": 8,
        "d_ff": 2304,
        "vocab_capacity": 8192,
        "max_seq_len": 128,
        "mem_slots": 2048,
        "reasoning_max_steps": 4,
        "adapter_rank": 32,
    },
}


def require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for python/nlc_hybrid/model.py execution. "
            "Install dependencies via: pip install -r python/nlc_hybrid/requirements.txt"
        ) from _TORCH_IMPORT_ERROR


@dataclass
class HybridConfig:
    preset: str = "small"
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 768
    vocab_capacity: int = 2048
    max_seq_len: int = 128
    mem_slots: int = 512
    reasoning_max_steps: int = 3
    adapter_rank: int = 16
    num_categories: int = 12
    num_relations: int = 9
    num_reasoning_classes: int = 3
    dropout: float = 0.1

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "HybridConfig":
        if preset not in NLC_PRESETS:
            raise ValueError(f"Unknown NLC preset '{preset}'. Expected one of {list(NLC_PRESETS)}")
        base = dict(NLC_PRESETS[preset])
        base.update(overrides)
        return cls(preset=preset, **base)


if nn is not None:

    class TransformerLanguageEncoder(nn.Module):
        """Subsystem 2: Bidirectional/masked Transformer language encoder."""

        def __init__(self, cfg: HybridConfig) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(cfg.vocab_capacity, cfg.d_model, padding_idx=0)
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.n_heads,
                dim_feedforward=cfg.d_ff,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
            self.norm = nn.LayerNorm(cfg.d_model)
            self.mlm_head = nn.Linear(cfg.d_model, cfg.vocab_capacity, bias=False)

        def forward(
            self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            bsz, seqlen = input_ids.shape
            pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
            h = self.tok_emb(input_ids) + self.pos_emb(pos)
            pad_mask = (attention_mask == 0) if attention_mask is not None else (input_ids == 0)
            h = self.encoder(h, src_key_padding_mask=pad_mask)
            return self.norm(h)

    class CausalLanguageDecoder(nn.Module):
        """Subsystem 3: Independent causal Transformer decoder with autoregressive generation."""

        def __init__(self, cfg: HybridConfig) -> None:
            super().__init__()
            self.max_seq_len = cfg.max_seq_len
            self.tok_emb = nn.Embedding(cfg.vocab_capacity, cfg.d_model, padding_idx=0)
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            dec_layers = max(1, cfg.n_layers // 2)
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.n_heads,
                dim_feedforward=cfg.d_ff,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.decoder = nn.TransformerEncoder(layer, num_layers=dec_layers)
            self.norm = nn.LayerNorm(cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_capacity, bias=False)
            self.lm_head.weight = self.tok_emb.weight  # weight tying

        def forward(
            self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            bsz, seqlen = input_ids.shape
            pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
            h = self.tok_emb(input_ids) + self.pos_emb(pos)
            causal_mask = torch.triu(
                torch.full((seqlen, seqlen), float("-inf"), device=input_ids.device),
                diagonal=1,
            )
            pad_mask = (attention_mask == 0) if attention_mask is not None else (input_ids == 0)
            h = self.decoder(h, mask=causal_mask, src_key_padding_mask=pad_mask)
            h = self.norm(h)
            logits = self.lm_head(h)
            return logits, h

        @torch.no_grad()
        def generate(
            self,
            prompt_ids: torch.Tensor,
            max_new_tokens: int = 24,
            temperature: float = 0.7,
            top_k: int = 8,
            eos_token_id: int = 3,
        ) -> torch.Tensor:
            out = prompt_ids.clone()
            for _ in range(max_new_tokens):
                ctx = out[:, -self.max_seq_len :]
                logits, _ = self.forward(ctx)
                next_logits = logits[:, -1, :]
                if temperature <= 0.0:
                    next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / max(1e-5, temperature)
                    if top_k > 0 and top_k < scaled.shape[-1]:
                        vals, _ = torch.topk(scaled, top_k, dim=-1)
                        scaled = scaled.masked_fill(scaled < vals[:, [-1]], float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)
                out = torch.cat([out, next_id], dim=-1)
                if bool((next_id == eos_token_id).all()):
                    break
            return out

    class SemanticRepresentationEngine(nn.Module):
        """Subsystem 4: Attention-pooled semantic embedding + L2 normalization + domain head."""

        def __init__(self, cfg: HybridConfig) -> None:
            super().__init__()
            self.attn_pool = nn.Linear(cfg.d_model, 1)
            self.proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.category_head = nn.Linear(cfg.d_model, cfg.num_categories)

        def forward(
            self, hidden: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            scores = self.attn_pool(hidden).squeeze(-1)
            if attention_mask is not None:
                scores = scores.masked_fill(attention_mask == 0, -1e9)
            weights = F.softmax(scores, dim=-1).unsqueeze(-1)
            pooled = torch.sum(hidden * weights, dim=1)
            sem_vec = F.normalize(self.proj(pooled), p=2, dim=-1)
            cat_logits = self.category_head(sem_vec)
            return sem_vec, cat_logits

    class RelationExtractionHead(nn.Module):
        """Subsystem 5: Multi-label semantic relation extraction head."""

        def __init__(self, cfg: HybridConfig) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model // 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.d_model // 2, cfg.num_relations),
            )

        def forward(self, sem_vec: torch.Tensor) -> torch.Tensor:
            return self.net(sem_vec)

    class MultiTaskReasoningHead(nn.Module):
        """Subsystem 6: Iterative multi-step reasoning state refinement + task heads."""

        def __init__(self, cfg: HybridConfig) -> None:
            super().__init__()
            self.max_steps = cfg.reasoning_max_steps
            self.step_cell = nn.GRUCell(cfg.d_model, cfg.d_model)
            self.halt_proj = nn.Linear(cfg.d_model, 1)
            self.reasoning_head = nn.Linear(cfg.d_model, cfg.num_reasoning_classes)
            self.qa_proj = nn.Linear(cfg.d_model, cfg.d_model)

        def forward(
            self, sem_vec: torch.Tensor, memory_ctx: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
            state = sem_vec
            steps_used = 0
            halt_probs: List[torch.Tensor] = []
            for _ in range(self.max_steps):
                state = self.step_cell(memory_ctx, state)
                steps_used += 1
                hp = torch.sigmoid(self.halt_proj(state))
                halt_probs.append(hp)
            reasoning_logits = self.reasoning_head(state)
            qa_repr = F.normalize(self.qa_proj(state), p=2, dim=-1)
            mean_halt = torch.stack(halt_probs, dim=0).mean(dim=0)
            return reasoning_logits, qa_repr, mean_halt, steps_used

    class UncertaintyEstimationHead(nn.Module):
        """Subsystem 7: Calibrated confidence & epistemic uncertainty estimation."""

        def __init__(self, cfg: HybridConfig) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(cfg.d_model + cfg.num_categories, 64),
                nn.GELU(),
                nn.Linear(64, 2),  # [confidence_logit, epistemic_var_logit]
            )
            self.temperature = nn.Parameter(torch.ones(1))

        def forward(
            self, sem_vec: torch.Tensor, cat_logits: torch.Tensor
        ) -> Dict[str, torch.Tensor]:
            scaled_logits = cat_logits / torch.clamp(self.temperature, min=0.25, max=5.0)
            probs = F.softmax(scaled_logits, dim=-1)
            entropy = -torch.sum(probs * torch.log(torch.clamp(probs, min=1e-9)), dim=-1)
            norm_entropy = entropy / math.log(cat_logits.shape[-1])
            feats = torch.cat([sem_vec, probs], dim=-1)
            raw = self.net(feats)
            confidence = torch.sigmoid(raw[:, 0])
            epistemic_uncertainty = torch.sigmoid(raw[:, 1])
            return {
                "confidence": confidence,
                "epistemic_uncertainty": epistemic_uncertainty,
                "normalized_entropy": norm_entropy,
                "calibrated_probs": probs,
            }

    class ContextNeuralMemory(nn.Module):
        """Subsystem 8: Differentiable external key-value neural memory slots."""

        def __init__(self, cfg: HybridConfig) -> None:
            super().__init__()
            self.keys = nn.Parameter(torch.randn(cfg.mem_slots, cfg.d_model) * 0.02)
            self.values = nn.Parameter(torch.randn(cfg.mem_slots, cfg.d_model) * 0.02)
            self.gate = nn.Linear(cfg.d_model * 2, cfg.d_model)

        def forward(self, query: torch.Tensor) -> torch.Tensor:
            qn = F.normalize(query, p=2, dim=-1)
            kn = F.normalize(self.keys, p=2, dim=-1)
            attn = F.softmax((qn @ kn.t()) * 8.0, dim=-1)
            retrieved = attn @ self.values
            g = torch.sigmoid(self.gate(torch.cat([query, retrieved], dim=-1)))
            return query + g * retrieved

    class ExperienceLearningAdapter(nn.Module):
        """Subsystem 9: Gated low-rank residual adapter for continual verified experience learning."""

        def __init__(self, d_model: int, rank: int = 16) -> None:
            super().__init__()
            self.down = nn.Linear(d_model, rank, bias=False)
            self.up = nn.Linear(rank, d_model, bias=False)
            nn.init.zeros_(self.up.weight)
            self.alpha = nn.Parameter(torch.tensor(0.25))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            delta = self.up(F.gelu(self.down(x)))
            return x + torch.tanh(self.alpha) * delta

    class NLCHybridModel(nn.Module):
        """Complete 10-subsystem YCCA NLC Hybrid-Plus PyTorch Model."""

        def __init__(self, cfg: HybridConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.encoder = TransformerLanguageEncoder(cfg)
            self.causal_decoder = CausalLanguageDecoder(cfg)
            self.semantic_engine = SemanticRepresentationEngine(cfg)
            self.relation_head = RelationExtractionHead(cfg)
            self.reasoning_head = MultiTaskReasoningHead(cfg)
            self.uncertainty_head = UncertaintyEstimationHead(cfg)
            self.memory = ContextNeuralMemory(cfg)
            self.experience_adapter = ExperienceLearningAdapter(cfg.d_model, cfg.adapter_rank)

        def parameter_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            decoder_input_ids: Optional[torch.Tensor] = None,
            use_experience_adapter: bool = True,
        ) -> Dict[str, Any]:
            enc_hidden = self.encoder(input_ids, attention_mask)
            if use_experience_adapter:
                enc_hidden = self.experience_adapter(enc_hidden)

            sem_vec, cat_logits = self.semantic_engine(enc_hidden, attention_mask)
            mem_ctx = self.memory(sem_vec)
            rel_logits = self.relation_head(mem_ctx)
            reasoning_logits, qa_repr, halt_prob, steps_used = self.reasoning_head(sem_vec, mem_ctx)
            uncertainty = self.uncertainty_head(sem_vec, cat_logits)

            dec_ids = decoder_input_ids if decoder_input_ids is not None else input_ids
            clm_logits, _ = self.causal_decoder(dec_ids, attention_mask)
            mlm_logits = self.encoder.mlm_head(enc_hidden)

            return {
                "clm_logits": clm_logits,
                "mlm_logits": mlm_logits,
                "semantic_embedding": sem_vec,
                "category_logits": cat_logits,
                "relation_logits": rel_logits,
                "reasoning_logits": reasoning_logits,
                "qa_embedding": qa_repr,
                "halt_prob": halt_prob,
                "reasoning_steps": steps_used,
                **uncertainty,
            }

        @torch.no_grad()
        def generate(
            self,
            prompt_ids: torch.Tensor,
            max_new_tokens: int = 24,
            temperature: float = 0.7,
            top_k: int = 8,
            eos_token_id: int = 3,
        ) -> torch.Tensor:
            return self.causal_decoder.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_token_id=eos_token_id,
            )
