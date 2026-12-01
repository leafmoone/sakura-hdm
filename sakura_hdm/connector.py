import math

import torch
from torch import nn

from .config import ConnectorConfig


class SimpleTokenConnector(nn.Module):
    def __init__(self, config: ConnectorConfig) -> None:
        super().__init__()
        self.norm_eps = config.norm_eps
        self.num_layers = config.num_layers
        if config.learnable_layer_weights:
            self.layer_weights = nn.Parameter(torch.zeros(config.num_layers))
        else:
            self.register_buffer('layer_weights', torch.full((config.num_layers,), 1 / config.num_layers))
        self.norm_weight = nn.Parameter(torch.ones(config.input_dim))
        self.proj = nn.Linear(config.input_dim, config.output_dim, bias=config.bias)
        std = 1 / math.sqrt(config.input_dim) if config.init_std is None else config.init_std
        nn.init.trunc_normal_(self.proj.weight, std=std)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, flat_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        if len(flat_states) != self.num_layers or any(t.shape != flat_states[0].shape or t.ndim != 2 or t.shape[-1] != self.proj.in_features for t in flat_states):
            raise ValueError('Connector expects aligned flat states [valid_tokens, input_dim] from each selected Qwen layer')
        weights = self.layer_weights.float().softmax(dim=0)
        fused = weights[0] * flat_states[0].float()
        for i in range(1, self.num_layers):
            fused = fused + weights[i] * flat_states[i].float()
        normed = fused * torch.rsqrt(fused.square().mean(dim=-1, keepdim=True) + self.norm_eps)
        normed = normed * self.norm_weight.float()
        dtype = torch.get_autocast_dtype(normed.device.type) if torch.is_autocast_enabled(normed.device.type) else self.proj.weight.dtype
        return self.proj(normed.to(dtype=dtype))
