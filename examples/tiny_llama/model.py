"""A complete, small Llama decode model for compiler demonstrations.

The architecture follows the existing Llama decoder example. Its dimensions
and deterministic random weights keep the complete token-to-logits path small
enough to inspect. The weights are not trained and do not generate language.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.export.graph_signature import InputKind

from examples.llama_70b.annotations import semantic_annotations
from examples.llama_70b.config import LlamaConfig
from examples.llama_70b.model import LlamaDecoderLayer
from vllm_cent.frontend import aloi, export_model, import_exported_program
from vllm_cent.ir import (
    AnnotateRolesAndAxes,
    Function,
    TensorAnnotation,
    TensorRole,
)

__all__ = ["TinyLlama", "TinyLlamaDemo", "build_demo"]


class TinyLlama(nn.Module):
    """Run embeddings, two decoder layers, final normalization and logits.

    Attributes:
        config: Dimensions and numerical constants shared by both layers.
        embed_tokens: Vocabulary table indexed by token IDs.
        layers: The two decoder layers, each with its own weights and cache.
        norm: Final normalization before the vocabulary projection.
        lm_head: Projection from hidden states to one score per vocabulary ID.
    """

    def __init__(self) -> None:
        """Create a two-layer FP32 model with eight hidden elements per token."""
        super().__init__()
        self.config = LlamaConfig(
            hidden_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            intermediate_size=12,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            rope_scaling=None,
            max_position_embeddings=8,
            dtype=torch.float32,
        )
        self.embed_tokens = nn.Embedding(16, self.config.hidden_size)
        self.layers = nn.ModuleList(LlamaDecoderLayer(self.config) for _ in range(2))
        self.norm = aloi.RMSNorm(self.config.hidden_size, self.config.rms_norm_eps)
        self.lm_head = aloi.Linear(self.config.hidden_size, 16)

    def forward(
        self, token_ids: Tensor, positions: Tensor, *caches: Tensor
    ) -> tuple[Tensor, ...]:
        """Produce logits and updated caches for one new token.

        Args:
            token_ids: Integer vocabulary IDs with shape ``(batch, 1)``.
            positions: Position of each token, with shape ``(batch, 1)``.
                Each must be the last slot of its cache: no mask hides an
                unused cache tail in this demonstration.
            caches: Key then value cache for each layer, in layer order.
                Each has shape ``(batch, context, kv_heads, head_dim)``.

        Returns:
            Logits with shape ``(batch, 1, vocabulary_size)``, followed by
            updated key/value caches in the same order as ``caches``.
        """
        hidden = self.embed_tokens(token_ids)
        updated: list[Tensor] = []
        for index, layer in enumerate(self.layers):
            hidden, keys, values = layer(
                hidden, positions, caches[2 * index], caches[2 * index + 1]
            )
            updated.extend((keys, values))
        logits = self.lm_head(self.norm(hidden))
        return (logits, *updated)


@dataclass(frozen=True, slots=True)
class TinyLlamaDemo:
    """Keep the model, its numerical inputs, and its exported graph together.

    Attributes:
        model: Deterministically initialized CPU model in evaluation mode.
        arguments: Token IDs, positions, then key/value caches in layer order.
        semantic_ir: Annotated function whose parameters include real weights.
        runtime_inputs: Numerical tensors keyed by Semantic IR argument name.
            These include parameters, constant rotary tables and user inputs.
    """

    model: TinyLlama
    arguments: tuple[Tensor, ...]
    semantic_ir: Function
    runtime_inputs: dict[str, Tensor]


def build_demo(*, seed: int = 7, context: int = 1) -> TinyLlamaDemo:
    """Build and export a complete tiny model with reproducible numerical data.

    Args:
        seed: Random seed for model weights and existing cache entries.
        context: Cache length including the new token. One starts from an
            empty cache; larger values include deterministic synthetic history.

    Returns:
        Model, runtime data and annotated Semantic IR for one decode step.

    Raises:
        ValueError: If ``context`` is outside the model's supported 1..8 range.
    """
    if not 1 <= context <= 8:
        raise ValueError("context must be between 1 and 8")
    # Preserve the notebook's global random state while making this example
    # reproducible. ALOI layers allocate parameters but do not initialize them.
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = TinyLlama().eval()
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim == 1:
                    parameter.fill_(1.0)
                else:
                    parameter.normal_(mean=0.0, std=0.15)
        token_ids = torch.tensor([[3]], dtype=torch.int64)
        positions = torch.tensor([[context - 1]], dtype=torch.int64)
        caches = tuple(torch.randn(1, context, 1, 4) * 0.1 for _ in range(4))
        # The last slot has no previous token. It is overwritten by this pass.
        for cache in caches:
            cache[:, -1].zero_()
        arguments = (token_ids, positions, *caches)

    exported = export_model(model, arguments)
    imported = import_exported_program(exported, module_name="tiny_llama")
    annotations = _annotations(model)
    runtime_inputs: dict[str, Tensor] = {}
    model_tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    user_index = 0
    for spec in exported.graph_signature.input_specs:
        if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER):
            name = str(spec.target)
            runtime_inputs[name] = model_tensors[name].detach().clone()
        elif spec.kind is InputKind.USER_INPUT:
            name = spec.arg.name
            runtime_inputs[name] = arguments[user_index].detach().clone()
            if user_index == 0 or user_index == 1:
                annotations[name] = TensorAnnotation(
                    TensorRole.ACTIVATION, ("batch", "seq_len")
                )
            else:
                annotations[name] = TensorAnnotation(
                    TensorRole.KV_CACHE,
                    ("batch", "context", "kv_head", "head_dim"),
                )
            user_index += 1
    semantic = AnnotateRolesAndAxes(annotations).run(imported).functions[0]
    return TinyLlamaDemo(model, arguments, semantic, runtime_inputs)


def _annotations(model: TinyLlama) -> dict[str, TensorAnnotation]:
    """Name parameter axes, reusing the existing decoder's annotations.

    Args:
        model: Model whose layer count determines the parameter prefixes.

    Returns:
        Weight and rotary-table annotations; user inputs are added at export.
    """
    weight = TensorRole.WEIGHT
    annotations = {
        "embed_tokens.weight": TensorAnnotation(weight, ("vocabulary", "hidden")),
        "norm.weight": TensorAnnotation(weight, ("hidden",)),
        "lm_head.weight": TensorAnnotation(weight, ("vocabulary", "hidden")),
    }
    layer_annotations = semantic_annotations()
    for index in range(len(model.layers)):
        for name, annotation in layer_annotations.items():
            if annotation.role is weight:
                annotations[f"layers.{index}.{name}"] = annotation
    return annotations
