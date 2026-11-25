# sakura-hdm

Standalone native PyTorch `torchrun` DDP training stack for **256×256 anime text-to-image Flow Matching**:

- **Backbone (`sakura_hdm/xut_flat.py`)**: 2D flat-token `FlatXUDiT-1280` (`dim=1280, heads=20, mlp_dim=4096`, ~556M parameters, 50% TREAD token routing, widened initialization from `HDM-xut-340M-anime`, shared GEMM AdaLN expansion, FP32 residual/AdaLN spine + FP16 Tensor Core GEMMs & varlen FlashAttention).
- **Text Tower & Connector (`sakura_hdm/text_encoder.py`, `sakura_hdm/connector.py`)**: Frozen `Qwen3.5-2B` language tower (`BF16`, padding-free 1D packed `cu_seqlens` with `flash_attention_2` + `FLA` Triton `causal_conv1d` / `chunk_gated_delta_rule`, hooking only the last 4 layers `[-4, -3, -2, -1]`) feeding a 4-layer `SimpleTokenConnector` (`FP32` learnable softmax layer fusion + `FP32` `RMSNorm(2048)` + `Linear(2048 -> 1024)`).
- **Latent Encoder (`sakura_hdm/vae.py`)**: Frozen `BF16` `Mage-Flow VAE` (`16×` spatial downsample, `128` channels, folded `t=0` AdaLN, deterministic mean latents in `FP32`).
- **Optimizer (`sakura_hdm/optim.py`)**: Sync-free batched `baddbmm` NS4 `HybridCMuon` across 4 parameter groups (`xut_cmuon`, `xut_adamw`, `latent_io_adamw`, `connector_adamw`).
- **Streaming Data (`sakura_hdm/data.py`, `scripts/sds_serve.py`)**: Four-repository ModelScope SDS Unix-socket server with compact queue persistence, `580/660 GiB` cache quota, `256`-shard lookahead, and worker-side `SakuraMoon` caption dropout + single-pass `draft`/`box` square cropping.

## Launch

```bash
# 1. Start the 4-source SDS streaming server (inject MODELSCOPE_API_TOKEN via environment)
.venv/bin/python -u -m scripts.sds_serve \
  --project-root . \
  --cache-dir tmp/sds-cache

# 2. Launch 2-GPU DDP training (48 × 11 × 2 = 1,056 global batch, 32,000 steps)
.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 -m scripts.train \
  --project-root . \
  --config configs/train_256_mage_xut.yaml
```

Resume from any saved checkpoint directory (`checkpoints/step-XXXXXX`) without config-hash lockouts:

```bash
.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 -m scripts.train \
  --project-root . \
  --config configs/train_256_mage_xut.yaml \
  --resume runs/mage-xut-1280-256/checkpoints/step-001000
```

## Tests

```bash
pytest -q tests/test_smoke.py
```
