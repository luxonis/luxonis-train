"""Strict provenance lookup for training-only per-sample loss weights."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
from luxonis_ml.data.utils import SourceDatasetWeighting
from torch import Tensor


def validate_source_dataset_metadata(
    metadata: Iterable[Mapping[str, Any]], weights: Mapping[str, float]
) -> list[str]:
    """Validate provenance and return source names in sample order.

    Shared by native metadata-only loader preflight and per-batch validation.
    Unknown names are collected before raising so remote configurations can be
    corrected together instead of failing once per rare source.
    """
    weighting = SourceDatasetWeighting(weights, strict=True)
    sample_sources = []
    for sample in metadata:
        sources = weighting.sources(sample)
        if len(sources) != 1:
            raise ValueError(
                "source_dataset_weights cannot weight cross-source batch augmentations: "
                + ", ".join(sorted(sources))
            )
        sample_sources.append(next(iter(sources)))
    unknown = set(sample_sources) - weights.keys()
    if unknown:
        raise ValueError(
            "source_dataset_weights has no configured weight for source_dataset: "
            + ", ".join(sorted(unknown))
        )
    return sample_sources


def source_dataset_weights(
    metadata: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float],
    batch_size: int,
    device: torch.device,
) -> Tensor:
    """Return weights in loader order with batch-count loss normalization.

    Same-source batch composition is safe. Cross-source compositions cannot
    assign each contributor's loss and are rejected by strict validation.
    """
    if len(metadata) != batch_size:
        raise ValueError(
            "Sample metadata count must match the training batch size"
        )
    sources = validate_source_dataset_metadata(metadata, weights)
    return torch.tensor([weights[source] for source in sources], device=device)
