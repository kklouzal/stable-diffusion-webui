# Notes

These notes are dated records, named `topic-YYYY-MM-DD.md`. Each one describes the state on its date.

- To bring a note up to date, add an "Update YYYY-MM-DD" line. Do not rewrite its history.
- Current facts belong in [../README.md](../README.md), [../STATUS.md](../STATUS.md) and
  [../launch/README.md](../launch/README.md).

| Date | Note |
|---|---|
| 2026-12-29 | [layout-retry-2026-12-29.md](layout-retry-2026-12-29.md): NHWC GroupNorm kernels adopted, 6-7% faster requests, all-NCHW rejected |
| 2026-12-24 | [finalize-pass-2026-12-24.md](finalize-pass-2026-12-24.md): sampler, checkpoint, LoRA and extension fixes, 5-7% faster generation, loading in a quarter of the time, a smaller image |
| 2026-10-10 | [correctness-quality-speed-pass-2-2026-10-10.md](correctness-quality-speed-pass-2-2026-10-10.md): second pass: exact GroupNorm layout kernels, startup warm-up, request-lifecycle fixes, GPU A/B on the operator's current settings |
| 2026-10-09 | [correctness-quality-speed-pass-2026-10-09.md](correctness-quality-speed-pass-2026-10-09.md): end-to-end correctness, quality and speed pass, with GPU A/B on the operator's workload |
| 2026-10-09 | [cleanup-pass-2026-10-09.md](cleanup-pass-2026-10-09.md): dead code, duplication and stale surfaces removed, with the bugs fixed along the way |
| 2026-10-07 | [performance-pass-2-2026-10-07.md](performance-pass-2-2026-10-07.md): exact performance changes, plus the parked NHWC GroupNorm and all-NCHW work |
| 2026-10-07 | [correctness-audit-2026-10-07.md](correctness-audit-2026-10-07.md): numerics, API currency and its live verification |
| 2026-10-06 | [performance-static-pass-2026-10-06.md](performance-static-pass-2026-10-06.md): static performance pass |
| 2026-06-01 | [latest-quantization-selector-2026-06-01.md](latest-quantization-selector-2026-06-01.md): MXFP8/NVFP4 selector on `latest` |
| 2026-05-07 | [mxfp8-lora-final-merge-2026-05-07.md](mxfp8-lora-final-merge-2026-05-07.md): merge-then-quantize LoRA preparation |
| 2026-05-06 | [mxfp8-img2img-final-baseline-2026-05-06.md](mxfp8-img2img-final-baseline-2026-05-06.md), [mxfp8-dynamic-linear-coverage-2026-05-06.md](mxfp8-dynamic-linear-coverage-2026-05-06.md) |
| 2026-04-30 | [a1111-modern-runtime-compat-audit-2026-04-30.md](a1111-modern-runtime-compat-audit-2026-04-30.md): the CUDA-nightly-era runtime compatibility audit |
