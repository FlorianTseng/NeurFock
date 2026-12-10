"""Grassmannian metric: square-root factors of the AO overlap matrix."""
import torch


def metric_factors(overlap):
    """(S^1/2, S^-1/2): density matrices are mapped to occupation-one projectors with them."""
    values, vectors = torch.linalg.eigh(overlap)
    if float(values.min()) <= 1e-10:
        raise ValueError('Full positive overlap metric required; no basis truncation')
    return (vectors * values.sqrt()) @ vectors.T, (vectors * values.rsqrt()) @ vectors.T
