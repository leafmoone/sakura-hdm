# sakura-hdm

Standalone native PyTorch `torchrun` DDP training stack for **256×256 anime text-to-image Flow Matching**:

- **Backbone (`sakura_hdm/xut_flat.py`)**: 2D flat-token `FlatXUDiT-1280` (`dim=1280, heads=20, mlp_dim=4096`, ~556M parameters, 50% TREAD token routing, widened initialization from `HDM-xut-340M-anime`, shared GEMM AdaLN expansion, FP32 residual/AdaLN spine + BF16 Tensor Core GEMMs & varlen FlashAttention).
- **Text Tower & Connector (`sakura_hdm/text_encoder.py`, `sakura_hdm/connector.py`)**: Frozen `Qwen3.5-2B` language tower (`BF16`, padding-free 1D packed `cu_seqlens` with `flash_attention_2` + `FLA` Triton `causal_conv1d` / `chunk_gated_delta_rule`, hooking only the last 4 layers `[-4, -3, -2, -1]`) feeding a 4-layer `SimpleTokenConnector` (`FP32` learnable softmax layer fusion + `FP32` `RMSNorm(2048)` + `Linear(2048 -> 1024)`).
- **Latent Encoder (`sakura_hdm/vae.py`)**: Frozen `BF16` `Mage-Flow VAE` (`16×` spatial downsample, `128` channels, folded `t=0` AdaLN, deterministic mean latents in `FP32`).
- **Optimizer (`sakura_hdm/optim.py`)**: Sync-free batched `baddbmm` NS4 `HybridCMuon` across 4 parameter groups (`xut_cmuon`, `xut_adamw`, `latent_io_adamw`, `connector_adamw`).
- **Streaming Data (`sakura_hdm/data.py`, `scripts/sds_serve.py`)**: Four-repository ModelScope SDS Unix-socket server with compact queue persistence, `580/660 GiB` cache quota, `512`-shard lookahead, three download streams per shard, and worker-side `SakuraMoon` caption dropout + single-pass `draft`/`box` square cropping.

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

## Publish training artifacts to ModelScope

Install `modelscope-hub>=0.7.1` in the training environment and inject a write token
through `MODELSCOPE_PUBLISH_TOKEN`. The token and any proxy credentials must stay
out of version control and logs; if you use an environment file, keep it under
`tmp/` with `chmod 600`.

```bash
.venv/bin/python -u -m scripts.ms_publish loop \
  --project-root . \
  --config configs/train_256_mage_xut.yaml \
  --repo-id leafmoone/sakuram-hdm
```

Use `once` to publish a single pass. The publisher creates or verifies a private
model repo, then uploads complete checkpoints newest-first and publishes preview
grids. It verifies remote file sizes before tracking an upload or pruning an
older checkpoint. By default it polls every 15 seconds, keeps the same number of
checkpoints as training, and uploads changed metrics at most every five minutes
unless an artifact is newly verified. `latest.json` under the run prefix lists the
latest verified checkpoint and available previews.

Keep `tmp/ms-publish-state` across restarts. The upload tracker lives there, and an
exclusive lock prevents two publishers from managing the same state directory.
Use a separate `--state-dir` for each destination. The state directory and training
output must share a filesystem so the publisher can pin the one artifact it is
uploading without copying gigabytes of weights.

## Tests

```bash
pytest -q tests/test_smoke.py
```
