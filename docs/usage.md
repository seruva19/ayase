# Using Ayase

[Back to README](../README.md)

## Command-line reference

```bash
ayase scan ./dataset                                    # default balanced pipeline
ayase scan ./dataset --deep                             # run default-eligible packaged metrics
ayase scan ./dataset --modules metadata,basic_quality   # selected modules
ayase help                                              # list every metric and provider
ayase help rqvqa_score                                  # metric/module models, config, and usage
ayase modules list                                      # show registry provenance and backend requirements
ayase modules check                                     # import/dependency readiness
ayase filter ./dataset --min-score 70 --output ./good   # filter by quality
ayase stats ./dataset                                   # dataset statistics for images/video
```

Use `ayase scan --help` for scan options and `ayase help <metric-or-module>`
for a metric's configuration, models, and usage. JSON, CSV, Markdown, and HTML
reports can be selected with `--format` and written with `--output`:

```bash
ayase scan ./dataset --modules metadata,basic_quality --format json --output report.json
```

`--deep` runs default-eligible packaged metrics and can require substantial
model downloads and compute. Select modules explicitly for a targeted run.
See the [metric catalog](../METRICS.md) for inputs, score directions, provenance,
and backend requirements. Scores from different metrics use different scales.

## Long runs and interrupted reports

```bash
ayase run ./dataset -p metadata,basic_quality -o report.json --checkpoint-every 100 --strict
ayase recover report.json.EXAMPLE.partial.jsonl -o recovered.json
```

With JSON file output, `--checkpoint-every N` appends changed sample records to
a unique `*.partial.jsonl` file beside the requested report. Ayase prints its
path at each successful checkpoint. Use the actual path in the recovery
command. The final report replaces the destination atomically, then Ayase
removes its journal. An interruption leaves earlier output intact.

Recovery includes only intervals with a complete statistics record. Later
updates for a path supersede earlier ones. The recovered report has
`run_status.complete = false` because modules may still have pending work
at shutdown. Recovery produces a partial report. Python callers that need
to resume computation can use `Pipeline.save_state()` and `load_state()`.
Pass the full dataset again when resuming distribution metrics.

Check `run_status` for the effective execution mode, excluded modules and
failures. With `--strict`, an incomplete run exits with code 2 after export.
A metric can legitimately be absent on an inapplicable sample.

For dataset accumulators, each path contributes once, including repeats
inside a batch and runs with result caching disabled. Conflicting inputs
for one path raise an error. Use distinct paths for distinct observations.
Checkpoint compatibility includes mask and style files and the effective
provenance policy. Pipelines with arbitrary Python hooks reprocess inputs
because callback state cannot be reliably fingerprinted.

## Pairwise model comparison

Run `ayase compare judgments.jsonl --draws 1000 --seed 0 -o comparison.json`.
Supply a JSON array or one JSON object per line in a `.jsonl` file.

```json
{"prompt": "prompt-001", "model_a": "model-a", "model_b": "model-b", "outcome": "tie"}
```

Use `a` or `b` for a win, or `tie` for half a win per model. The
Bradley–Terry fit uses a symmetric half-win prior per observed pair to keep
ratings finite when one model wins every comparison. Log-strengths are
centered within each connected component. If `connected` is false, the ranks
apply within their respective components.

Confidence intervals resample complete prompts with replacement. A bootstrap
draw contributes to a component only when it retains that component's
connectivity. The report includes the number of accepted draws and uses
`null` for unavailable intervals.

## Video editing inputs

For an edited video, set `Sample.source_video` to the original video path
and `Sample.edit_instruction` to the requested edit. Use the separate
`reference_path` field when a metric expects a target reference.

`Sample.video_alignment` accepts a `VideoAlignment` policy. Pass the actual
frame timestamps in seconds to `source_indices(edited_pts, source_pts)`.
The default policy, `timestamp`, matches elapsed time. `normalized` maps
the edited span onto the source span. `anchors` interpolates between
`(edited_seconds, source_seconds)` pairs and supports held frames.
Each timeline starts at its first frame. The result uses the nearest
source frame, breaking ties toward the earlier frame, and uses `None`
outside the covered range.

The edit inputs are serialized with pipeline state. A new instruction,
alignment policy, or changed source video invalidates cached results.

## Published video scores

Select `avbench_alignment` to reproduce AVBench's audio-video matching head.
`avbench_alignment_score` is its 0–1 probability of a match. The head uses video
sampled at 1 FPS and up to 9.9 seconds of mono audio. Videos without audio have
no score.

Select `wmreward` to compute `latent_prediction_reward` with the V-JEPA 2 ViT-g
encoder and predictor. The score averages `1 − cosine similarity` between
predicted and observed future tokens. It uses up to 49 uniformly sampled frames,
16-frame windows with eight context frames, and a stride of two sampled frames.
Videos with fewer than 16 frames have no score. The value measures prediction
surprise. Its relationship to perceptual video quality depends on the content.

Both modules provision their runtimes and model weights on first use.

## Configuration

`ayase.toml` in project root:

```toml
[general]
parallel_jobs = 8  # concurrent caption reads and hint for capable backends
staged_cohort_size = 256
profile_resources = false
prefetch_workers = 0  # opt-in: number of background video readers
video_decoder = "opencv"
assets_repo = "AkaneTendo25/ayase-assets"  # owner/repo or its huggingface.co URL

[pipeline]
modules = ["metadata", "basic_quality", "motion"]

[output]
default_format = "json"
artifacts_dir = "reports"
```

`video_decoder = "decord"` opts into Decord for video metrics that use
Ayase's frame readers. OpenCV is the default and the current behavior of
`"auto"`. A Decord decode failure leaves the affected frame request empty.
Resume state records the effective decoder and rejects reuse across different
decoders.

Set `prefetch_workers` above zero to overlap decoding one upcoming batch with
the current batch. Prefetch reads the fixed frame grids declared by compatible
modules and requires the shared frame cache. Module processing, hooks and
checkpoints run sequentially in input order. For video with no reliable frame
count, the normal reader handles the request when the metric runs.

Scanning sorts paths one directory at a time. `ayase scan --jobs N` limits
concurrent caption reads while preserving path order. Module execution and
dataset accumulation stay on the calling thread.

With prefetch enabled, Ayase runs its shared video readers in reusable
subprocesses with a default deadline of 120 seconds per request. A positive
`video_decode_timeout` in seconds also enables isolated reads without prefetch.
Set it to 0 for in-process decoding without a hard deadline. The default
without prefetch is in-process decoding. These limits apply to Ayase's shared
frame readers. A backend opening video through its own decoder has its own
timeout behavior. Set `AYASE_SETUP_TIMEOUT` to a positive number of seconds
to change the 1800-second limit per managed installation command.

Set `profile_resources = true` to include module times, decoding, managed
request round trips, finalization and process memory in `run_status.profile`.
Timings can overlap. RSS and PyTorch CUDA allocation peaks are lifetime
high-water marks for the reporting process. CUDA counters require an
already initialized CUDA context. Use `ayase --verbose run ...` for operation
and module logs.

For repeated Python API calls, `AyasePipeline(..., reuse_model_weights=True)`
keeps supported CLIP, FID and FVD inference weights between runs. Each run
has fresh module instances, accumulators and results. Call
`release_model_weights()` between runs to free the retained weights.

`sample_batch_size` defaults to 1. GPU profiles can use 4–16 where device
memory allows.

FVD uses FP32 by default. Set `dtype = "fp16"` or `dtype = "bf16"` in the
FVD module settings to enable CUDA autocast for I3D feature extraction.

Set `execution_mode = "staged"` under `[general]` to process an input cohort
in stages. Adjacent sample-local modules with the same stage group run
together in their original order. Each sample-local stage releases its
resources before the next stage runs.
The selected stack may include sample-local modules and supported dataset
accumulators such as FID and FVD. They release their feature extractors after
their stages, retain the features until finalization, and rebuild features
from the full input cohort after resume.
Stacks with hooks or unsupported modules fall back to sample-first execution
and log the reason. Metadata, exposure, flicker detection, color consistency,
UIQM, UCIQE and tonal dynamic range can share a CPU stage.
Each staged window holds at most `staged_cohort_size` inputs (default 256).
A smaller CLI checkpoint interval reduces this limit. Ayase commits a
window after its last stage. Smaller windows reduce intermediate memory
and can increase model reloads. The final results and accumulated features
still grow with the number of unique samples.

`assets_repo` selects the Hugging Face repository used for Ayase-managed
checkpoints and source archives. It can also be set with
`AYASE_GENERAL__ASSETS_REPO`; a module profile's `assets_repo` value takes
precedence for that module.

## Pairwise comparison

`ayase.pairwise.compare(rows, *, draws=1000, seed=0)` fits Bradley–Terry
log-strengths from pairwise preferences over shared prompts:

```python
from ayase.pairwise import compare

report = compare(
    [
        {"prompt": "p1", "model_a": "m1", "model_b": "m2", "outcome": "a"},
        {"prompt": "p2", "model_a": "m1", "model_b": "m2", "outcome": "tie"},
    ],
    draws=1000,
    seed=0,
)
```

Each row requires `prompt`, `model_a`, `model_b`, and `outcome` (`"a"`, `"b"`,
or `"tie"`, counted as half a win per side). Disconnected comparison subgraphs
are returned as separate `components` with `connected: false`, and `ci95` gives
prompt-level bootstrap 95% intervals when a component spans multiple prompts.

See [managed backends](managed_backends.md) for runtime caching and expert
backend overrides, or [the isolated client](isolated_client.md) to keep Ayase
outside an application's dependency environment.
