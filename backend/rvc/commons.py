"""Shared neural-network helpers for the RVC architecture."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def init_weights(m, mean: float = 0.0, std: float = 0.01) -> None:
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def sequence_mask(length: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(length.max())
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def rand_slice_segments(
    x: torch.Tensor, x_lengths: torch.Tensor | None = None, segment_size: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    b, _, t = x.size()
    if x_lengths is None:
        x_lengths = torch.tensor([t] * b, device=x.device)
    ids_str_max = x_lengths - segment_size + 1
    ids_str_max = torch.clamp(ids_str_max, min=1)
    ids_str = (torch.rand([b], device=x.device) * ids_str_max).to(dtype=torch.long)
    ret = slice_segments(x, ids_str, segment_size)
    return ret, ids_str


def slice_segments(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int = 4) -> torch.Tensor:
    ret = torch.zeros_like(x[:, :, :segment_size])
    for i in range(x.size(0)):
        idx_str = int(ids_str[i])
        idx_end = idx_str + segment_size
        chunk = x[i, :, idx_str:idx_end]
        ret[i, :, : chunk.shape[1]] = chunk
    return ret


def slice_segments2(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int = 4) -> torch.Tensor:
    ret = torch.zeros_like(x[:, :segment_size])
    for i in range(x.size(0)):
        idx_str = int(ids_str[i])
        idx_end = idx_str + segment_size
        chunk = x[i, idx_str:idx_end]
        ret[i, : chunk.shape[0]] = chunk
    return ret


def fused_add_tanh_sigmoid_multiply(
    input_a: torch.Tensor, input_b: torch.Tensor, n_channels: torch.Tensor
) -> torch.Tensor:
    n_channels_int = int(n_channels[0])
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_channels_int, :])
    s_act = torch.sigmoid(in_act[:, n_channels_int:, :])
    return t_act * s_act


def kl_divergence(m_p, logs_p, m_q, logs_q):
    kl = (logs_q - logs_p) - 0.5
    kl = kl + 0.5 * (torch.exp(2.0 * logs_p) + ((m_p - m_q) ** 2)) * torch.exp(-2.0 * logs_q)
    return kl


def clip_grad_value_(parameters, clip_value, norm_type=2):
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = list(filter(lambda p: p.grad is not None, parameters))
    norm_type = float(norm_type)
    clip_value = float(clip_value) if clip_value is not None else None
    total_norm = 0.0
    for p in parameters:
        param_norm = p.grad.data.norm(norm_type)
        total_norm += param_norm.item() ** norm_type
        if clip_value is not None:
            p.grad.data.clamp_(min=-clip_value, max=clip_value)
    return total_norm ** (1.0 / norm_type)


__all__ = [
    "init_weights",
    "get_padding",
    "sequence_mask",
    "rand_slice_segments",
    "slice_segments",
    "slice_segments2",
    "fused_add_tanh_sigmoid_multiply",
    "kl_divergence",
    "clip_grad_value_",
    "F",
]
