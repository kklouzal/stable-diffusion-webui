# NHWC GroupNorm adopted, 2026-12-29

The layout work parked on 2026-10-07 ([performance pass 2](performance-pass-2-2026-10-07.md)) was measured again. The owner
named the host's voltage setting (`vboost`) as the cause of the October lockups. It was 3 then, and is 2 since 2026-10-30.
Driver (580.196.07) and firmware (BIOS 5.0.0) are newer as well. The NHWC GroupNorm kernels are now the deploy default.

## What changed

- `gb10/run.sh` passes `OPENCLAW_NHWC_GROUPNORM=all`. `off` restores the NCHW GroupNorm path and its pixels.
- The kernels add the convolution bias and the timestep embedding while they read the activations, each rounded on its own,
  so the result is that of the separate adds. The skip convolution's bias is added with the skip.
- The tuned ControlNet decoder join accepts NHWC residuals.
- `OPENCLAW_LAYOUT_FOLDS=0` also holds for the NHWC forwards.

## Whole requests

Fixed seed, neutral prompts, warm. Repeats were pixel-identical in every row, and the kernels never fell back.

| Request | Before | After | Change |
| --- | ---: | ---: | ---: |
| Plain txt2img 1024² | 3.710 s | 3.457 s | -7.0% |
| Plain txt2img 1280² | 6.029 s | 5.618 s | -7.0% |
| Everyday img2img 1024² (14 LoRAs, depth ControlNet, PAG, multi sampler) | 8.463 s | 7.905 s | -6.6% |
| Everyday img2img 1280² | 13.749 s | 12.913 s | -6.1% |
| Hires fix, 1024² fixture (2 warm requests) | 9.96 s | 9.36 s | -6.0% |
| Hires fix, 1280² fixture (2 warm requests) | 17.01 s | 16.06 s | -5.6% |

The plain rows compare the deployed source with this one in 6 pairs, the everyday rows the switch in 4 block pairs. The
October figure of 21-30% was against an older build; the exact layout folds adopted since then took most of that gain.

**Images change at rounding level**: 39-41 dB PSNR against the old path for plain requests, 33 dB (1024²) and
27 dB (1280²) for the everyday request, with the same composition and sharpness on inspection. TeaCache moves most (21 dB, other
small details in the same scene), because rounding can flip its skip decisions. With the switch off the everyday 1024² request has the deployed pixels.
With it on, the everyday requests had the same pixels in two server processes.

Batch 2, tiling, 1032x904, Tiled VAE, only-masked inpainting, TeaCache and DPM adaptive ran with the switch off and on, with identical
repeats, and none was slower. With `lora_functional` on, GroupNorm falls back to the old path.

## Host stability

176 requests in 25 minutes with the kernels on (the two everyday and two plain requests in turn): mean 88% GPU use, up to
102 W, GPU 80 C, hottest SoC zone 93 C. No hang, no kernel message, no changed pixel and no slowdown over time. The hires-fix
requests, which hung the host in October, ran afterwards on the warm host. One of October's lockups came about
3.5 minutes into sustained load.

One of the 176 requests took 32.5 s instead of 15 s: the GPU was idle for its first 17 s. The cause was not found.

## Rejected

- **All-NCHW** (no `--opt-channelslast`): 5-60% slower than the deployed layout in every block measured.
- **PyTorch's own channels_last GroupNorm** (new in 2.15): slower in nearly every block, 7-22% in the decoder.
- **Flash or cuDNN attention in the VAE**: both refuse its head size of 512.

Raw data and scripts: `~/audit-artifacts/a1111-layout-retry-20261229/`.
