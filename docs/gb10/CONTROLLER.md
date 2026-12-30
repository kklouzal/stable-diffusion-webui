# a1111-controller

A LAN-side controller for the GB10 AUTOMATIC1111 runtime. It wraps the headless A1111 API with a focused workflow surface for img2img, txt2img, tiled/upscale runs, prompt/preset management, model conversion/merge helpers, training dataset prep, and runtime performance controls.

## What It Covers

- img2img with shared cached input, gallery source selection, crop/inpaint helpers, and last-result comparison.
- img2vid: a short video with sound from the shared input picture, with a choice of video model.
- txt2img, Ultimate SD Upscale, Tiled Diffusion/MultiDiffusion, and multi-sampler chains.
- Prompt formatting helpers, preset save/load, LoRA/embedding/hypernetwork selection, and PNG info.
- Runtime performance controls for SDPA backend priority, CUDA graphs, cuDNN benchmark, and quantization options.
- A depth ControlNet on image-based runs, with an on/off switch.
- A1111 recovery helpers, backend status/progress reporting, and controller-side state persistence.

## Run

```bash
cd ~/a1111-controller
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

Default URL:

- `http://<GB10-LAN-IP>:8871`

Useful environment overrides:

- `A1111_CONTROLLER_HOST` defaults to `0.0.0.0`; set `127.0.0.1` when fronting it with a local or authenticated proxy.
- `A1111_CONTROLLER_PORT` defaults to `8871`.
- `A1111_URL` points to the running A1111 API and defaults to `http://127.0.0.1:7860`.
- `A1111_GALLERY_ROOT` and `A1111_GALLERY_THUMB_ROOT` select the source gallery and thumbnail cache.
- `A1111_HOST_ROOT` (default `/opt/gb10/stable-diffusion`) is the runtime’s host directory: saved images are read from `Outputs/img2img-images` and `Outputs/txt2img-images` below it (override with `A1111_OUTPUT_ROOT` and `A1111_TXT2IMG_OUTPUT_ROOT`), extensions from `Extensions`. `A1111_MODEL_STORE` defaults to `/models/local/stable-diffusion`; LoRA, checkpoint, VAE, embedding and hypernetwork paths use that central store. Individual `A1111_LORA_ROOT`, `A1111_MODEL_ROOT`, `A1111_VAE_ROOT` and `A1111_EXTENSIONS_ROOT` overrides remain supported. Training path conversion uses the corresponding model or state root.
- `A1111_RESTART_CMD` controls the recovery/watchdog restart command (default: `docker restart` of the container `A1111_CONTAINER_NAME`, default `gb10-a1111-latest`, logging to `A1111_RESTART_LOG`, default `/tmp/a1111-controller-reset.log`). The default keeps the deployed image, arguments and extensions; it never redeploys, so the container must exist. `A1111_RESTART_TIMEOUT_SECONDS` (default 900) bounds the command and `A1111_READY_TIMEOUT_SECONDS` (default 600) bounds the wait for A1111 to answer afterwards, so a request that triggers recovery can wait up to their sum.
- `A1111_GENERATION_TIMEOUT_SECONDS` (default 1800) bounds a single generation request.
- `A1111_PREPROCESS_CACHE_MAX_BYTES` (default 2 GiB) bounds `state/preprocess_cache`; least recently used entries are evicted.

## Tests

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q test
```

With Node.js, Playwright, and Chromium installed, `node --test test/*.test.cjs` runs the browser regressions (prompt editor, PNG Info, image buttons, gallery, run settings, img2vid) against fixture responses.

## Security Posture

This controller is intended for a trusted private LAN, not direct internet exposure. The controller serves on port 8871. Its recovery command restarts the A1111 container, so the controller’s user can control Docker on this host. Keep the controller and A1111 ports behind LAN firewalling or an authenticated reverse proxy if the host is reachable from anywhere less trusted.

## UI Doctrine

- Every visible interactive control should have a useful mouse-hover tooltip (`title`) where it adds value, especially buttons, toggles, sliders, inputs, and ambiguous controls.
- When adding or changing non-obvious controls, update the tooltip in the same change so tooltip coverage stays current instead of becoming a cleanup pass later.
- Prefer concise, human-readable tooltip wording over internal implementation names unless the implementation detail matters to the user.

## Operational Notes

- The baseline parameters come from an explicit PNG load, a preset, a model/VAE switch, or a controller run; the controller then persists the effective settings of every controller-initiated run (it never re-imports A1111 output metadata on its own).
- Image workflows reuse the staged input when no upload is selected. PNG Info keeps the exact file it inspected for **Load settings** and **Create preset**, including when another tab subsequently stages a different input.
- Generation/runtime-mutating requests are serialized at the controller layer so overlapping browser requests do not race the shared A1111 backend or controller state. While a long job holds the runtime (model conversion, checkpoint merge, LoRA `_FIX` normalization, or training), other runtime requests — including ones already waiting — answer `409 Busy` instead of waiting for hours. A queued training job can be cancelled before it starts without interrupting the current A1111 job; interrupting one that A1111 has not begun yet is refused for the same reason.
- Controller state writes are atomic read-modify-write updates; JSON state files are written durably (fsync + rename). An unreadable state file is moved aside as `<name>.corrupt-<timestamp>` instead of being silently overwritten.
- Background jobs (conversions, normalization, dataset prep, training) record their owning controller process; a job left `active` by a previous process is marked interrupted on the next status read.
- A1111 recovery: a lost connection or timeout restarts A1111 only when it no longer answers a probe (a busy A1111 is never killed and nothing is resubmitted); an HTTP 5xx restarts it only for CUDA-level faults. After a restart (its own or a concurrent one, e.g. the watchdog's) the controller re-applies its runtime settings and the selected checkpoint and retries once, then surfaces a compact error with the restart log tail. If a connection drops and the runtime already reports idle, the controller can retry once; a completed generation whose response was lost can produce a second output. Concurrent restart requests (including the progress watchdog's) are deduplicated.
- The progress watchdog judges A1111's native sampling progress (including generations the controller is waiting on); an idle A1111, A1111's long backend phases (model load, quantization, compile) and training never trigger it.
- The img2img Input pane has 90° left/right turns and a fine rotation control. Angles are clockwise. Rotation expands the canvas with white corners before the selected crop or resize. Adjustments start from the original image; Reset returns to its original orientation.
- Input and result panes have a **Save** button that downloads the image as shown (an adjusted input is rendered first). It is greyed once that image was saved, until another image takes its place; a saved result that becomes the input stays greyed there. The marks live in the page and end with a reload. **Use as input** does the same as dragging the result onto the input pane. A result file that changed since the page showed it is refused instead of being saved or reused; txt2img and img2img keep separate result files, so a run in one leaves the other's image usable.
- Images dragged inside the page carry their own identity, so a drop anywhere on the input pane works without a file from the browser, and a gallery thumbnail brings its full-size source.
- Pointing at a gallery thumbnail shows the whole image beside the column.
- Each edge of the input canvas has its own percentage field (100–150%). Drag horizontally inside a field to adjust it, or click to type an exact value. At 100% that edge has no margin. On a 1000-pixel-wide source, Left at 125% inserts 250 white pixels to its left, preserving the source pixels at their original scale. Margins are measured from the original oriented width or height and added to the displayed edges after rotation. Generation then uses the output size and resize mode you selected.
- Input preprocessing mirrors A1111's resize semantics (EXIF orientation applied, transparency flattened onto `img2img_background_color`, "Resize and fill" edge stretching), so the crop preview matches what A1111 receives. For 16-bit grayscale PNGs, the controller scales the full tonal range to 8-bit and applies any transparency key at the original precision.
- LoRA merge is an exact weighted sum of the two LoRAs' weight deltas (factors concatenated along the rank axis); both sources must be standard `lora_up`/`lora_down` LoRAs. A module keeps its precision when both sources store it alike and is written as 32-bit floats when they differ.
- The **img2vid** tab uses A1111's video API (`/sdapi/v1/video/`), which has a queue: videos can be lined up. Videos and pictures take turns on the GPU, so a picture asked for during a video starts when it is finished. The tab has its own prompt; the sidebar shows the chosen model's settings, and each model keeps the ones it was last used with in this browser. A named size keeps the start picture's shape. Finished videos and the settings beside them are read from `A1111_VIDEO_OUTPUT_ROOT` (default `Outputs/img2vid-videos` below `A1111_HOST_ROOT`). **Use frame as input** makes the frame shown the shared input, for example to continue from the last one.
- Image-based runs (img2img, inpaint, multi-sampler, upscale, tiled) send one ControlNet depth unit made from the same input, with the run's denoising strength as its weight: the more the image may change, the more firmly its depth is kept. The ControlNet switch (on by default, saved in presets) turns it off; then no ControlNet field is sent. Loading settings from a PNG leaves the switch as it is. `A1111_CONTROLNET_DEPTH_MODULE` and `A1111_CONTROLNET_DEPTH_MODEL` choose the preprocessor and the model. txt2img has no input and never uses it.
- Every run also saves the multi-sampler, upscale and tiled settings of the page, whichever workflow ran, so they survive a page reload. Loading a preset or PNG that does not mention them keeps them.
- The page has no clip skip field: a clip skip from a loaded PNG is used until a preset is loaded; a preset without one leaves it to A1111's own setting (Settings tab).
- In fixed LoRA mode only the request sent to A1111 uses the `_FIX` copies (tags are renamed where they stand); saved settings, presets and summaries keep the selected LoRA names, and tags for LoRAs A1111 does not list are sent unchanged.
- `_FIX` naming invariant: a normalized LoRA is `<root>_FIX` with exactly one suffix, where the root is the name with every trailing `_FIX` removed. A request for `X`, `X_FIX`, `X_FIX_FIX`, … (by name or alias) converts or reuses from the installed original `X` into `X_FIX`; without `X` it uses the installed `X_FIX` as-is (or, if only multi-suffix copies exist, the one with the fewest suffixes). A file whose name ends in `_FIX` is never a conversion source, and the conversion path refuses any source or output that would break the invariant. In "originals" mode a selected `X_FIX…` is sent as `X` when `X` is installed.
- The LoRA picker lists one entry per root: `X_FIX` when installed, else `X` (multi-suffix copies are hidden). Hidden names still resolve (prompt tags, saved selections, generation) to the shown entry, the shown entry's notes include those saved under the hidden names, and LoRA merge still offers the originals. The model converter lists every file.
- Duplicate cleanup: `POST /api/lora-normalization/cleanup` with `{"dry_run": true}` (the default; only a JSON `false` deletes) reports, and with `false` performs: deleting each `X_FIX_FIX…` whose tensors (names, dtypes, shapes, data; metadata ignored) are identical to a valid `X_FIX`, and converter temp files (`X_FIX.__openclaw_tmp-*`) older than an hour; keeping every other multi-suffix file with the reason; removing index entries for conversions of `_FIX` files whose output is gone; rewriting `X_FIX_FIX…` selections in the saved prompt, last settings and presets to `X_FIX` (generation records are left as history); and refreshing A1111's LoRA list once when files were deleted. It holds the runtime lock (a real run answers `409 Busy` during a long job) and only deletes inside `A1111_LORA_ROOT`. It also runs after every real normalization job (reported as `cleanup`/`cleanup_error` in the job result) and after a generation that converted a LoRA (a failure there is logged and noted on the converted rows as `cleanup_warning`, never failing the generation). The Model converter tab's "Clean up duplicate _FIX files" button previews, then asks before deleting.
- Presets are validated on save and load: a non-numeric value is rejected (400) and numbers are clamped to the generation form's ranges.
- Training dataset prep writes a flat copy into a new or empty folder (A1111 trains on everything at a dataset folder's top level, and nothing below it), keeps alpha channels (A1111 can train with alpha as the loss weight) and follows the chosen caption mode.
- The booru tag DB (downloaded on first use) carries trigram indexes for typo suggestions; a DB from an earlier version is indexed in place on first use (about 2 s).
- Results are read from the files A1111 saves whenever those are exactly the results (saving on, and "export for 4chan" off or a non-`jpg` image format with unique file names); otherwise A1111 returns the image in its response. Ultimate SD Upscale always saves its final pass.
- The Prompt tab shades every occurrence of a repeated tag in amber. A dashed outline marks the copy that stays. The duplicate count is the number of extra copies to remove. Cleanup compares effective attention weights (including nested groups and explicit weights), keeps the first occurrence on a tie, and works separately in each prompt and each `BREAK` or `AND` section.
- **Synonym cluster · group** keeps every alias and moves the group inside the emphasis of its strongest member. For example, `realistic, ((photorealistic))` becomes `((photorealistic, realistic))`. Explicit weights are respected, and groups stay within their own prompt section.
- The Embeddings rail owns which embeddings are used. An embedding typed as its own comma-separated tag is selected and stays where it was typed (its position affects the image); selected embeddings that are not in the prompt are added at its start. A name inside a longer tag or a weighted group is plain prompt text.
