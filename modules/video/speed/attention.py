"""Dense attention for heads of 128 without a mask: the own kernel in place of PyTorch's.  Everything else goes where it went before."""
import comfy.ops
import torch

from . import native

_before = comfy.ops.scaled_dot_product_attention


def scaled_dot_product_attention(q, k, v, *args, **kwargs):
    fits = (not args and kwargs.get("attn_mask") is None and not kwargs.get("dropout_p") and not kwargs.get("is_causal") and not torch.is_grad_enabled()
            and q.dim() == 4 and q.shape[-1] == 128 and q.shape[1] == k.shape[1] == v.shape[1] and q.is_cuda
            and all(t.dtype == torch.bfloat16 and t.stride(3) == 1 and t.stride(1) == 128 for t in (q, k, v)))
    if not fits:
        return _before(q, k, v, *args, **kwargs)
    # [batch, heads, tokens, 128] views of [tokens, heads, 128] memory
    return torch.stack([native.attention(a.transpose(0, 1), b.transpose(0, 1), c.transpose(0, 1), kwargs.get("scale")).transpose(0, 1) for a, b, c in zip(q, k, v)]) if q.shape[0] > 1 \
        else native.attention(q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1), kwargs.get("scale")).transpose(0, 1)[None]


def install():
    comfy.ops.scaled_dot_product_attention = scaled_dot_product_attention
