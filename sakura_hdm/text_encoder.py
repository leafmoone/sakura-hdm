from itertools import accumulate
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .config import ConnectorConfig, QwenConfig


def _install_dtk_kernels() -> None:
    from fla.modules.conv import causal_conv1d
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    def gated_delta(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, g: torch.Tensor,
                    beta: torch.Tensor, initial_state: torch.Tensor | None, output_final_state: bool,
                    use_qk_l2norm_in_kernel: bool, cu_seqlens: torch.Tensor | None,
                    **extra: object) -> tuple[torch.Tensor, torch.Tensor | None]:
        return chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=initial_state,
                                     output_final_state=output_final_state,
                                     use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, cu_seqlens=cu_seqlens)

    def varlen_conv(hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                    *, activation: str | None, **extra: object) -> torch.Tensor:
        # DeltaNet still needs this boundary after convolution; do not consume it.
        cu = extra.get('cu_seq_lens_q')
        if isinstance(cu, torch.Tensor):
            out, _ = causal_conv1d(hidden.transpose(1, 2).contiguous(), weight, bias,
                                  activation=activation, backend='triton', cu_seqlens=cu)
            return out.transpose(1, 2)
        out = F.conv1d(hidden.to(weight.dtype), weight.unsqueeze(1), bias,
                       padding=weight.shape[-1] - 1, groups=hidden.shape[1])[..., :hidden.shape[-1]]
        return (out if activation is None else qwen.ACT2FN[activation](out)).to(hidden.dtype)

    qwen.torch_chunk_gated_delta_rule = gated_delta
    qwen.causal_conv1d_fn = varlen_conv


def flat_token_indices(lengths: tuple[int, ...], width: int, device: torch.device) -> torch.Tensor:
    # Worker-supplied lengths make the gather size known without CUDA nonzero/synchronization.
    return torch.tensor([row * width + col for row, n in enumerate(lengths) for col in range(n)],
                        dtype=torch.long, device='cpu').to(device, non_blocking=True)


class FrozenQwenTextEncoder(nn.Module):
    def __init__(self, qwen_dir: Path, config: QwenConfig, connector: ConnectorConfig, device: torch.device) -> None:
        super().__init__()
        from transformers import AutoConfig, Qwen3_5ForCausalLM

        if config.use_fla and device.type == 'cuda':
            _install_dtk_kernels()
        outer_config = AutoConfig.from_pretrained(qwen_dir, local_files_only=True)
        text_cfg = outer_config.get_text_config()
        if text_cfg.hidden_size != connector.input_dim:
            raise ValueError(f'Qwen text hidden size {text_cfg.hidden_size} is not {connector.input_dim}')
        attention = config.attn_implementation if device.type == 'cuda' else 'sdpa'
        self.use_varlen = device.type == 'cuda' and config.use_fla and attention == 'flash_attention_2'
        dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[config.dtype]
        causal_lm = Qwen3_5ForCausalLM.from_pretrained(qwen_dir, config=text_cfg, local_files_only=True,
                                                       attn_implementation=attention, dtype=dtype,
                                                       low_cpu_mem_usage=True)
        self.model = causal_lm.model
        del causal_lm
        self.indices = connector.layer_indices
        self.model.requires_grad_(False).to(device).eval()
        self.train(False)

    def train(self, mode: bool = True) -> 'FrozenQwenTextEncoder':
        return super().train(False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None,
                lengths: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
        if not lengths or min(lengths) < 1:
            raise ValueError('Qwen requires positive caption lengths')
        device, max_len = input_ids.device, max(lengths)
        flat = attention_mask is None
        packed = self.use_varlen and flat and len(lengths) > 1
        gathered: torch.Tensor | None = None
        position_ids: torch.Tensor | None = None
        flash: dict[str, torch.Tensor | int] = {}
        if packed:
            if input_ids.shape != (sum(lengths),):
                raise ValueError('Packed Qwen requires 1D input IDs matching the caption lengths')
            cu = torch.tensor(tuple(accumulate(lengths, initial=0)), dtype=torch.int32).to(device, non_blocking=True)
            position_ids = torch.tensor([i for length in lengths for i in range(length)], dtype=torch.long).to(device, non_blocking=True)[None]
            flash = dict(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max_len, max_length_k=max_len)
            input_ids = input_ids[None]
        elif flat and len(lengths) == 1:
            if input_ids.shape not in ((max_len,), (1, max_len)):
                raise ValueError('Single Qwen sequence must match its caption length')
            input_ids = input_ids.reshape(1, max_len)
        else:
            gathered = flat_token_indices(lengths, max_len, device)
            if attention_mask is None:
                if input_ids.shape != (sum(lengths),):
                    raise ValueError('Qwen requires 1D tokens or right-padded IDs with a mask')
                dense = input_ids.new_zeros(len(lengths) * max_len).index_copy_(0, gathered, input_ids)
                input_ids = dense.view(len(lengths), max_len)
                attention_mask = torch.arange(max_len, device=device)[None] < torch.tensor(lengths).to(device, non_blocking=True)[:, None]
            elif input_ids.shape != (len(lengths), max_len) or attention_mask.shape != input_ids.shape:
                raise ValueError('Qwen expects matching right-padded IDs and attention mask')
        captured: dict[int, torch.Tensor] = {}

        def hook(index: int) -> None:
            def capture(module: nn.Module, inputs: tuple[object, ...], output: torch.Tensor) -> None:
                captured[index] = output.squeeze(0) if gathered is None else output.flatten(0, 1).index_select(0, gathered)
            handles.append(self.model.layers[index].register_forward_hook(capture))

        handles: list[torch.utils.hooks.RemovableHandle] = []
        try:
            for index in self.indices:
                hook(index)
            with torch.inference_mode(), torch.autocast(input_ids.device.type, enabled=False):
                self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                           use_cache=False, output_hidden_states=False, **flash)
        finally:
            for handle in handles:
                handle.remove()
        return tuple(captured[index].clone() for index in self.indices)
