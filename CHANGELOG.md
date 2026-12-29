# Changelog

All notable changes to Ayase will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Added `ayase recover` for interrupted JSONL checkpoints, `ayase run --strict` for incomplete runs, versioned per-method JSONL sidecar storage (`SidecarRef` / `SidecarReader` / `recover_report`), and optional resource profiles in JSON reports.
- Added configurable time limits for managed setup and isolated video decoding, plus an in-memory RGB evaluation API (`InMemoryMedia` / `RgbVideoInput`), thread-safe `ModelWeightPool`, and isolated candidate cohort ranking (`CandidateGroup`, `GroupRankingPolicy`, `AyasePipeline.evaluate_group` / `evaluate_groups`) with tie detection and FP32 dispute re-evaluation.
- **physics_iq**: upgraded to PhysicsIQ* with strict/opt-in resampled temporal alignment, spatiotemporal `ST*` / `p00` / dataset `IQ*` aggregation, and versioned sidecar diagnostics.
- **motion_texture_reward**: added two-phase motion–texture reward filtering with lazy WMReward gating and in-memory RGB support.
- **phyprobe**: added physical consistency violation scoring (`phyprobe_violation`) using a low-memory mmap PE-Core-G14-448 vision loader, frame chunking, `clip_sec` trimming, VFR diagnostics, and managed-worker sidecar forwarding.
- **dense_reward**: added spatiotemporal video reward evaluation (`dense_reward_vq`, `dense_reward_mq`, `dense_reward_ta`) with single-pass 24 fps window decoding, `full_frame` and `grid_2x2` modes, strict/resampled cadence control, and per-window/crop sidecar maps.
- **dynsc_eval**: added dynamic multi-subject consistency evaluation (6 local/global drift and break metrics) with vendored GroundingDINO + SAM 2.1 tracking, bit-packed masks, exit/re-entry Re-ID, versioned DINOv2/DINOv3 encoders, and per-track sidecar trajectories.
- **geophys**: added latent-trajectory physical plausibility scoring (5 Gram trajectory signals + calibrated mid-rank `geophys_anomaly`), explicit `rate`/`compare`/`pick` workflows, immutable external calibration pools with SHA-256 fingerprints and feature caching, and in-memory RGB + sidecar support.

### Changed

- Scans now read sidecar captions concurrently in path order. Staged runs process bounded windows and support seven more CPU modules.
- JSON checkpoints append changed samples beside the destination. Completed reports replace the destination atomically.
- Accelerated incremental dataset statistics aggregation, distribution metrics (`FID`, `FVD`, `LPIPS`, `MMD`), shared video frame decoding/caching, adaptive prefetching, and early CLIP feature reuse across modules.
- Reduced snapshot overhead and memory retained by isolated workers.

### Fixed

- Hardened cohort accumulator recovery across checkpoint resume and duplicate inputs, content-aware cache identity, VFR frame timestamp decoding, and CLI export/filtering edge cases.
- Preserved dataset scores and deferred sample changes when managed workers shut down.
- Invalidated stale cached results after changes to masks, style references, provenance permissions or hooks.
- Counted repeated inputs consistently across batch sizes and released mounted resources after exclusion or interruption.

## [0.2.6] - 2026-12-03

### Fixed

- Added a lazy `torchaudio.load` fallback shim in `_compat.py` (using `soundfile`/`ffmpeg` when `torchcodec` is absent on `torchaudio >= 2.9`) so third-party audio packages such as `msclap` (`pam`), `scoreq`, and `silero-vad` decode audio cleanly on `torchaudio 2.10+`.
- Added a minimal lazy `scipy.misc` shim in `_compat.py` and removed dead `import scipy.misc` statements from bundled `brightvq` and `hdr_chipqa` NIQE helpers so `scikit-video` (`strred`, `viideo`, HDR NIQE) works on `SciPy >= 1.15`.
- Passed explicit `weights_only=False` to remaining checkpoint `torch.load` calls (`dino_face_identity`, `facesim`, `mc360iqa`, `opens2v`, `vfips`, `runtime`, vendored `clip`) for `PyTorch >= 2.6` compatibility.
- **viideo**: read the luminance channel (`as_grey=True`) when invoking `skvideo.io.vread` so color videos are scored instead of failing with a 3-channel error.

## [0.2.5] - 2026-12-03

### Fixed

- **maxvqa**: detect OpenCLIP 2.x/3.x/4.x text transformer layouts via `batch_first` on the transformer or its attention blocks so OpenCLIP 4.x runs batch-first without `attn_mask` shape mismatches.
- **audiobox_aesthetics**: pre-decode audio waveforms via `ayase.audio.load_audio` and pass `(tensor, sample_rate)` to `AesPredictor.forward` to avoid `torchaudio>=2.10` `torchcodec` decoding failures.

## [0.2.4] - 2026-12-03

### Added

- Reference comparisons for talking-head expression, pose, lip motion, speaker mannerisms, and face–gesture coordination using TDDFA and MediaPipe. Wrist accents can also be compared with audio onsets.
- Frame-averaged ResMem video memorability, four-frame InternVideo2 MTScore, and optional event-clause queries for AQAScore.
- FUNQUE full-reference quality and managed PEAQ Basic audio comparisons.
- Video quality estimates using the released VIDEVAL and V-BLIINDS regressors, KoNViD-calibrated RAPIQUE and ResNet models, and a LIVE-Meta Gaming GAMIVAL model.
- Audio-visual POI-Forensics identity distance with reference-set normalization, talking-head emotion agreement, learned gesture distribution distance, LIVE-HFR-calibrated FAVER spatial and temporal quality, and full-reference VGG and RankDVQA patch comparisons.
- QCN and PromptIQA image quality scores with calibrated KonIQ references and LIVE Challenge prompts.
- MaxVQA axis scores, VQAThinker ratings, C3DVQA reference comparisons, BVQI dataset-relative scores and five pretrained CRAVE branch predictions.
- Pretrained DeepWSD, MDTVSFA, CONTRIQUE, CONVIQT, CR-FIQA and ModularBVQA scores with automatic weight resolution.
- TTSDS2 corpus-level speech quality with its weighted overall score and an eleven-benchmark breakdown.

### Changed

- Motion smoothness defaults to VBench AMT-S. Object integrity uses managed MMPose by default, and OpenS2V uses the benchmark YOLO-World image-prompt detector and GME encoder for NexusScore.
- **i2i_learned** uses pretrained DINOv2 ViT-B/14 for CLS and aligned-patch similarity.

### Fixed

- The metric catalog counts each of ten formerly duplicated modules once. Their legacy registry names and Python imports still resolve.
- Repaired isolated dependency sets for OpenS2V, ITU-T P.1203, RAM++ tagging, and other managed backends, and restored `torchvision` compatibility for InternVL-based regressors.
- **asr_transcribe**: pre-decode 16 kHz mono audio before calling `faster-whisper` to avoid PyAV `metadata_errors` incompatibility on Python 3.12+ and cleanly skip media without audio.

## [0.2.3] - 2026-12-02

### Changed

- Mirrored 46 upstream model checkpoints to `AkaneTendo25/ayase-assets` (including WorldScore DROID-SLAM/RAFT, Gamma IQA, MIQA, PANNs, S3FD, CompressedVQA-HDR, PALATE DINOv2, SAM ViT-H, JEDi V-JEPA, and WMReward V-JEPA 2) and switched all evaluation modules to resolve model downloads from Hugging Face via `resolve_assets_url()`.
- **verse_bench**: switch DINOv3 to the SHA-256 verified ungated mirror (`camenduru/dinov3-vitl16-pretrain-lvd1689m`), auto-provision `FacebookAI/roberta-base`, pin PyTorch 2.7.1+cu128 and complete managed runtime dependencies, and promote to implemented.

### Added

- The module catalog documents available metrics, output fields, and backend requirements.
- **chronolock_privacy**: audit ChronoLock-style proactive video protection on visual imperceptibility, intra-chunk temporal disruption, and inter-chunk boundary discontinuity.
- **mr_iqa2**: report Actor-3 perceptual quality, visible evidence and a proposed correction.
- **head_motion_dynamics**: score published THEval inputs with FaceXFormer and preserve a separate MediaPipe fallback.
- **worldscore**: automatically provision the pinned official WorldScore CUDA 12.8 evaluator stack (DROID-SLAM/lietorch, Grounded-SAM, SEA-RAFT, SAM2, VFIMamba/Mamba) and Hugging Face checkpoints on Linux CUDA, plus import official static and dynamic scorecards.
- **verse_bench**: provision public benchmark inputs and suppress incomplete overall scores.
- **visual_chronometer**: estimate physical FPS with the published VC-Common demo checkpoint.
- **mm_pcqa**: run projection and PointNet++ fusion with the mirrored Hugging Face author WPC checkpoint.
- **p1204**: provision the legacy bitstream parser for H.264, HEVC and VP9 MOS.
- **hdr_vdp** and **compressed_vqa_hdr**: run the published HDR reference metrics with native-depth decoding.
- **kvq** and **aigvqa**: load published saliency and two-stream video quality checkpoints.
- **aigv_assessor** and **finevq_raw**: enable the author-published InternVL regressors.
- **dsg**: local scene graph decomposition and dependency-aware visual verification.
- **quasar**: score image and video quality and aesthetics using published CLIP centroid data.
- **spectra_reward**: score prompt alignment from caption token likelihood under a frozen vision-language model.
- **divid**: report six dataset-level dimensions of video diversity.
- **binaqual**: compare stereo localization cues against a reference.
- **cvtg_ocr_ned**: report how accurately image and video regions render requested text.
- **world_align_4d**: report approximate static consistency and penalize frozen camera motion.
- **scene_coverage_vggt**: estimate cross-view scene coverage and report camera errors against reference poses.
- **motion_collapse_edit**: compare source and edited video motion to detect freezing and fabricated movement.
- **phys_last_exam**: score observable physical relationships in six controlled video setups.
- **worldbench_physics**: fit visible free-fall trajectories and report calibrated gravity error and object permanence.
- **rqi_sr**: compare perceptual SR gains with an explicit reference-fidelity tolerance.
- **isovr_interventions**: generate reproducible video and audio perturbation pairs for metric calibration.
- **worldphy_reward**: score seven robotics-video criteria with the official WorldPhyReward checkpoint.
- **wbench**: evaluate five interactive-video dimensions for single or multiple turns.
- **world_embedding_bench**: measure physical prediction and retrieval from frozen video embeddings.
- **phyworldbench**: judge physical realism and adherence to counterfactual instructions.
- **iworld_bench**: measure endpoint sharpness, camera-path tolerance, and visual loop recall.
- **ivebench**: evaluate long video edits for quality, instruction compliance, and source preservation.
- **msvbench**: detect shots and score narrative, scene continuity, and shot prompt adherence.
- **directorbench**: score five long-form video dimensions and report failed diagnostic checkpoints.
- **tmd_bench**: measure music quality, pose continuity and alignment of dance accents to beats.
- **longvqubench**: evaluate long video segments and surface isolated quality drops.
- **viva_edit_reward** and **nrvbench_acc**: score video edit quality and diagnose non-rigid deformation.
- **humanscore_biomechanics**: score limb proportions, joint continuity, and stance foot sliding.
- **compressedvqa_aev** and **sg_pvr**: score compressed video quality and verify prompt claims against a temporal scene graph.
- **iqa_t1**: score images and video frames with model-requested noise, gradient, and frequency evidence.
- **tool_iqa**: score images with bounded region and exposure inspection.
- **prism_iqa**: diagnose global ordinal image defects with a zero-shot model and flag severe cases.
- **visualquality_r1** and **q_insight**: rate image quality and aggregate ratings across sampled video frames.
- **zoom_iqa**, **gamma_iqa**, and **miqa**: add region-aware perceptual and machine-oriented image quality.
- **poster_reward**: score generated posters with Lite or two-stage analysis and scoring.
- **deqa_doc**: estimate overall quality for high-resolution document images.
- **edit_reward**: score image edits against their source and instruction with optional rubric scoring.
- **evr_multiref**: verify consistency and harmony of edits against multiple references.
- **unified_reward_flex**: run Flex and Think reward checkpoints locally for images and video.
- **pref_rubric_composite**: gate learned image preference by visual prompt faithfulness.
- **dit_reward**: score near-clean DiT representations with a compatible trained reward head.
- **wise_score** and **tiif_bench**: evaluate world knowledge and verify multi-condition image prompts.
- **infographic_eval** and **omnicontext_eval**: assess infographic data and image-set consistency.
- **AV-HuBERT**: enable visual-only WER, alignment and leakage scoring, and a SAVe-inspired forgery proxy.
- **va_judger**: score video, audio, prompt alignment, coherence, and sync with VA-Judger.
- **vabench**: report core audiovisual alignment and synchronization scores, stereo balance, and reference-image alignment.
- **savgbench**: estimate horizontal alignment between visible activity and stereo audio.
- **muse_critic**: generate song critiques and report five continuous aesthetics scores.
- **meva_music**: estimate music quality from MusicGen token probabilities and sparse features.
- **cmi_rm**: evaluate musicality and alignment with text, lyrics, and reference audio.
- **urgent_mos** and **accent_mos**: assess enhanced speech and reference accent similarity.
- **utmost_emos**: integrate emotional speech assessment for access to the author checkpoint.
- **speechllm_judge**: judge speech quality and authenticity and suggest improvements.
- **full_duplex_bench**: measure turn timing, interruptions, and backchannel placement in two-track dialogue.
- **avenue_av_edit**: score targeted audiovisual edits and measure changes to the other modality.
- **msavbench** and **mtavg_bench2**: assess cross-cut audiovisual continuity and multi-talker cinematic performance.
- **savu_spatial_av** and **sarl_spatial_probe**: assess spatial AV evidence and probe labeled multichannel audio.
- **arr_av_aggregator**: balance calibrated AV quality, alignment, and synchronization rewards.
- **ttscore**: expose teacher-forced speech assessment for compatible local predictors and tokens.
- **codec_arena**: add a source-conditioned five-facet protocol for the pending CodecArena checkpoint.
- **hdr_q_beyond8bits**: detect clipping and crushed shadows in native high-bit-depth HDR video.
- **gscomp_qa**: compare compressed Gaussian scenes with their reference, using matched render scores when supplied.
- **aes3d_gs**: load Gaussian scenes and camera geometry for Aes3DGSNet checkpoint evaluation.
- **lot_pass_i2v_watermark**: measure payload recovery and survival across generated video frames.
- **rediverse_collapse**: report covariance energy concentration and effective rank across generated samples.
- **safegen_i2v_safety**: flag potential safety risks that emerge in image-to-video trajectories.
- **mute_motion_unlearning** and **mem2fair_t2v_bias**: assess action erasure and aggregate representation skew.

### Fixed

- **vendi**: use torchvision Inception features by default and support CLIP and DINOv2.
- **sfid**: compute dataset distance from spatial Inception descriptors.
- **afine**: select PyIQA's supported full-reference or no-reference model per sample.
- **deepdc**: score samples against an explicit reference.
- **scene_detection**: call the packaged TransNetV2 backend and report scene count and duration.
- **vsfa**: reshape per-frame quality predictions to `(1, 1, T)` in `_tp_pool()` to prevent 3D/2D concatenation failures during live video inference.
- **audio_isc** and **audio_kl**: pass `weights_only=False` in `panns_cnn14.load_checkpoint()` for PyTorch 2.6+ compatibility.
- **scoreq** and **kad**: resolve managed environment dependency conflicts (`numpy==2.2.6` stack for `scoreq==1.0.1`, `torch==2.5.1+cu124` stack for `kadtk==1.1.0`).
- **fid**: load `pt_inception-2015-12-05-6726825d.pth` via `download_model_file()` from the Hugging Face asset mirror instead of fetching from GitHub.
- **managed_module**: read `_active_dataset_module` safely via `getattr()` when forwarding dataset metrics to minimal pipeline objects.

## [0.2.2] - 2026-11-27

### Changed

- Transfer NIMA frame scores together and offer opt-in batched frame inference.
- Offer opt-in native Q-Align batching for images and equally sampled videos.
- Share identical DINOv2 weights between Spectral Complexity and World Consistency.
- Include the effective execution mode in staged checkpoint compatibility checks.
- Offer opt-in FP32 batching across videos for LAION aesthetic scoring.
- Allow MANIQA in staged profiles and release its weights after its stage.
- Allow staged execution with FID and FVD and replay their feature cohorts on resume.
- Add an opt-in staged pipeline for explicitly sample-local module stacks.
- Reuse stride-based video decoding in DMM, NLPD, SSIMC, TOPIQ-FR, and TReS.
- Share the original stride-based frame selection across seven image and video quality metrics.
- Add opt-in native DOVER video batching in FP32 with per-video fusion and warning checks.
- Offer opt-in CUDA autocast for native DOVER with FP32 retries near the warning threshold.
- Transfer MANIQA frame scores together and offer opt-in batched frame inference.
- Share synchronized video frame selection across ERQA, PSNR99, and PSNR-Grad with opt-in Decord support.
- Use the shared frame decoder for CLIP-SlowFast VQ while preserving its frame grid and FPS input.
- Add opt-in batching of compatible FastVQA fragments across videos, preserving per-video normalization and warning thresholds.
- Keep FVD aggregation compatible with SciPy versions that removed the `sqrtm` `disp` argument.
- Rebuild distribution metric features from the full input set when resuming a checkpoint.
- Retrieve VideoMAE action label IDs in one device transfer for weighted caption matching.
- Batch VideoMAE inference across clips and retry borderline classification decisions per clip.
- Skip VideoMAE top-k boundary retries when weighted caption matching is disabled.
- Fix AVGen-Bench Synchformer imports in isolated scratch directories and enable float32 scoring on CPU.
- Clean up VQAScore's temporary JPEG frames even when frame encoding fails partway through.
- Add an optional decoded PIL video input path for CLIP-FlanT5 VQAScore. JPEG quality 95 remains the default.
- Reuse successful FFprobe responses for repeated requests with identical media files and query arguments.
- Add source-video inputs, edit instructions and timestamp alignment policies for video editing.
- Route FVD, HPSv3, GraFIQs, face cross-similarity, OCR fidelity and motion smoothness through the shared video frame reader.
- Add `ayase compare` for prompt-bootstrapped Bradley–Terry rankings from pairwise judgments.
- Skip redundant metric snapshots in single and batch processing when no after-hook runs.
- Snapshot only the audited output fields across 67 built-in modules during sample processing.
- Load bundled CLIP, Transformers compatibility shims, and metric class exports on first use.
- Use the packaged module index to load only requested modules for named pipelines.
- Share compatible CLIP weights and cached features across CLIP metrics.
- Reuse exact decoded video frames across sampling grids and representative-frame requests in a byte-bounded cache.
- Add an opt-in Decord backend for shared video frame readers and separate its resume state from OpenCV.
- Optionally decode the next batch's declared frame grids while the current batch runs.
- Optionally reuse supported CLIP, FID and FVD inference weights across runs of the Python API.
- Batch FVD video feature extraction and vectorize CLIP temporal similarity reductions.
- Batch compatible CLIP-IQA frames and DreamSim frame pairs across samples.

### Fixed

- Disable unused TensorFlow and Flax backends in `transformers` via `_compat.py` to avoid host JAX/TF NumPy conflicts (such as on Google Colab).
- **wmreward**: cache SHA-256 checkpoint verification metadata beside `vitg.pt` and run scoring under `torch.inference_mode()`.
- Isolate managed worker subprocesses from host `site-packages` and run managed provisioning inside the caller virtualenv.
- Resolve DreamSim's device and put its mirrored DINO backbone in the cache the backend reads.
- Pass writable frame buffers to PyTorch during CLIP-IQA preprocessing.
- Preserve input signatures in checkpoints when modules update sample metadata.
- **fid**: load the official pytorch-fid Inception checkpoint and batch pool3 feature extraction.
- Release model references and reset module lifecycle state after custom cleanup and dataset finalization.
- **camera_trajectory**: keep distinct VGGT checkpoints separate in the runtime cache.
- Build catalog entries from executable loader calls and metric assignments, excluding examples, unrelated paths and sibling module definitions; preserve inherited implementations and input dependencies.
- Preserve checkpoint filenames and pinned revisions in model links, and keep distinct backend models separate when they share a documentation URL.
- Metric help includes model purpose descriptions and provider links; speed and detected GPU code are labelled as static estimates rather than hardware requirements.
- Preserve existing expert-provided backend execution separately from standard-install readiness; retain Transformers 4.45 compatibility for LLaVA model dispatch.
- Audit readiness for every packaged module with explicit reasons and source-review confidence; distinguish unavailable outputs of partial modules and exclude them from delivered metric counts.
- Correct field provenance where clipping, substituted representations or evaluation protocols differ from the cited method; expose readiness and review evidence in metric help and the generated reference.
- **psnr99**, **flolpips**: fix luma-plane extraction and optical-flow frame dimensions; omit undefined flow-weighted scores.
- **ocr_fidelity**, **vlm_phy**: correct empty-recognition errors, CER normalization and generated-answer parsing.
- **llm_descriptive_qa**, **commonsense**, **vlm_judge**: dispatch model loaders from checkpoint configuration so LLaVA and LLaVA Next use compatible architectures.

### Added

- **avbench_alignment**: score audio-video matching with the published AVBench matching head.
- **wmreward**: report the published V-JEPA 2 ViT-g latent prediction surprise for video.
- **long_code**: add an explicitly approximate X-CLIP structural score and optional three-stage narrative, causality, and identity judging; combined scores require complete semantic evidence and omit the unavailable human reference bank.

- **miescore**: add an explicitly approximate multi-source image-edit judge with separate quality, instruction-following, and attribute-preservation scores; uses a configurable vision API rather than the author's trained model.

- **visual_chronometer**: register physical-FPS estimation as `unimplemented`, explaining the available demo checkpoint and missing inference backend without substituting motion heuristics.

- **cmms**: expose the published metric as `unimplemented` until compatible trained regression weights are available; metric help distinguishes implemented, approximate, and unimplemented modules.

- **avgen_bench**: evaluate all eleven released audio-video dimensions with managed specialist backends, per-component evidence, coverage-aware dataset aggregates, and canonical benchmark annotations; adapted outputs require explicit provenance opt-in.

- **audiojudge**: evaluate individual or paired audio with published task prompts, labelled examples, and explicit quality, match, and descriptive-choice outputs.

- **videoscience_judge**: judge scientific experiment videos against authoritative expected outcomes, with optional checklists and five weighted criteria.

- **speechjudge**: compare two speech recordings against their intended text with the noncommercial SpeechJudge-GRM model and contextual ratings.

- **pqsg**: evaluate prompted videos with generated object, action, and physics question graphs, two-pass API judging, and dependency-aware scores.

- **avc_reward**: assess audio-video semantic, temporal, and event consistency with the research-use AVC-Reward model in a managed native runtime.

- **palate**: assess generation quality and training-set memorization with the original DINOv2 PALATE variant and explicit training, held-out, and generated image sets.

- **chd**: compare generated and reference image distributions with the released TiTok-L32 unigram CHD-1D distance; the paper's spatial composite is not available in the released backend.

- **vgif_score**: evaluate video instruction following with dependency-gated questions and prompt-specific quality rubrics through a Gemini-compatible API.

- **beyond_time_shifts**: score audio-video synchronization with the trained author's 60-frame and five-second-audio protocol.

- **edit_score**: assess instruction-based image edits with the released EditScore model, rejecting fabricated parser fallback scores.

- **deqa_score**: assess image quality with the released DeQA-Score Mix3 model in an isolated native runtime.

- **anyaudio_judge**: evaluate audio instruction satisfaction with the released rubric judge and caption decomposition pipeline.

- **morpheus**: evaluate physical invariants and dynamics fitting from scenario-labelled videos with SAM2 tracking and Depth Anything.

- **geneval2**: evaluate compositional image instructions with Soft-TIFA atomic probabilities and complete-benchmark GenEval2 aggregates.

- **syncreward**: score audio-video synchronization with the released human-aligned reward model, automatically managed dependencies and model downloads.

### Removed

- **tui**: remove the `ayase tui` command and Textual terminal interface; use the command-line workflows or Python API instead.

### Fixed

- **audiojudge**: download verified spoken-label assets on demand into the configured cache instead of bundling WAV files with the package.

- Metric help now shows definition classes, primary sources, and implementation differences; explicit metric descriptions take precedence over generic schema comments.
- Model discovery no longer lists Ayase module names as pyiqa models or merges different checkpoint files from one Hugging Face repository; weight links retain their purpose, size, and declared terms.

## [0.2.1] - 2026-10-22

### Added

- **jedi_official**: two-collection JEDi through the pinned author backend in a dedicated Python worker, with reference manifests and isolated feature caches.
- **videophy2_autoeval**: official VideoPhy-2 semantic/physical ratings and joint success indicator, using the bundled inference runtime and pinned checkpoint.
- **t2v_compbench_official**: all seven author evaluators with benchmark ID/prompt validation, native per-video scores and category averages.

### Changed

- **installation**: include every metric dependency in the standard install, with development tools in a separate dependency group.
- **official evaluators**: automatically provision private Python environments, pinned source snapshots and checkpoints; backend paths remain expert overrides.
- **metric runtimes**: manage isolated dependency stacks and native binaries for existing metrics without changing the application's Python environment.

### Fixed

- **brightrate**: resolve assets through configured paths and managed downloads without a machine-specific model directory.
- **vmaf**: automatically use packaged FFmpeg with libvmaf when the system binary lacks it, and resolve the built-in model correctly.
- **visqol**: provide a cross-platform managed numerical backend with the official models and require the lattice mapper for speech.
- **audio_log_f0_dtw**: remove the SPTK compiler requirement with an exact, validated NumPy transform.
- **pipeline**: reload disposed modules on subsequent runs, including custom disposal hooks and failed teardown.
- **filter**: resolve relative source paths before creating symbolic links.
- **cli**: identify the requested module when its constructor fails before pipeline execution.
- **fvd / kvd**: preserve references at the video budget boundary, reject insufficient or nonfinite distributions, and release extractor resources after scoring.
- **fvd**: request pre-softmax I3D features explicitly and use the binary checkpoint download URL.
- **kvd**: retain negative finite-sample values of the unbiased MMD estimator.
- **motion_smoothness**: honor the selected device for bundled RIFE weights and warping grids.
- Synchronize the metric schema contract and resolve import-placement and variable-name lint failures.

## [0.2.0] - 2026-10-09

### Added

- **lip_sync_syncnet**: tracked-face SyncNet LSE-C and LSE-D using S3FD detection, 25 fps preparation and an unweighted mean over eligible tracks.
- **model assets**: configurable Hugging Face asset repository through `general.assets_repo`, `AYASE_GENERAL__ASSETS_REPO`, and per-module overrides.

### Changed

- **lip sync**: separate VERSE and tracked-face protocols into `lip_sync_verse` and `lip_sync_syncnet`, each with qualified output fields and adapted provenance.
- **model assets**: use the renamed `AkaneTendo25/ayase-assets` Hugging Face repository for Ayase-managed checkpoints and source archives.

### Fixed

- **lip sync**: preserve `lip_sync` protocol inputs and historical output keys across direct, pipeline and isolated-client APIs; equivalent alias and canonical requests execute once.
- **lip sync**: verify downloaded and cached SyncNet/S3FD checkpoints against pinned SHA-256 identities.

- Module metadata isolates sibling classes' outputs and preserves inherited processing fields and dynamic metric field declarations.
- Pipeline run coverage is incomplete when requested modules are excluded by provenance policy.
- Generated metric documentation correctly interprets explicit higher/lower-is-worse descriptions, including ColorVideoVDP JOD scores.
- **clap_score**: fields describe raw audio-text cosine values in the range -1..1.
- **subject_consistency**: supports an explicit Hugging Face revision for both model and processor loading and isolates pinned revisions in the shared model cache.
- **dino_face_identity**: supports pinning DINOv2 architecture code to a full commit; separately downloaded checkpoint weights remain on the documented mutable mirror revision.
- **dreamsim**: loading preserves the process-wide PyTorch Hub cache directory for later modules and repeated pipeline runs.
- **lip_sync**: classifies the bundled VERSE-Bench face-preparation and segment aggregation as adapted SyncNet outputs, requiring explicit adapted-provenance opt-in.

## [0.1.81] - 2026-10-08

### Fixed

- **tts_system_dist**: removed unsupported per-file `ttsds2.score()`/`evaluate()` calls; the dataset-level TTSDS2 protocol is now declared unavailable and emits no substitute value.
- **clap_score**: corrects per-output source attribution for each CLAP variant and identifies Microsoft's source for MS-CLAP.
- **scoreq**: stores native ONNX checkpoints under the configured Ayase model directory instead of SCOREQ's hard-coded home cache, without changing preprocessing or predictions.
- **captioning**: selects the requested BLEU-n component from pycocoevalcap's cumulative score vector when computing EvalCrafter BLIP-BLEU.
- **text_detection**: supports PaddleOCR 2.x `ocr()` results and safely parses PaddleOCR 3.x NumPy polygon arrays.
- **audio_mcd**: corrected the documented pymcd 0.2.1 WORLD/SPTK extraction and coefficient conventions; computed values are unchanged.
- **audio_pesq**: corrected the native MOS-LQO description; valid wideband scores above 4.5 remain unchanged.

## [0.1.80] - 2026-10-07

### Added

- Field-level provenance, primary sources and protocol deviations for packaged metrics, exposed in results and generated documentation.
- **identity and motion**: CSIM, ID-Reveal, 3DMM expression/pose, gesture, lip, head-motion and action-unit measurements with explicit reference and adaptation contracts; unavailable published backends are listed separately.
- **artfid**: separate `Sample.style_reference_path` for style references.
- **dnsmos**: P.808 MOS alongside signal, background and overall MOS.
- **bd_rate**: explicit baseline codec `reference_curve` configuration.

### Changed

- Default selections admit published metrics and utility outputs; explicit module selection opts into adapted and own quantities. Module-specific opt-in no longer enables unrelated modules, and mixed modules cannot emit disallowed metric fields.
- Renamed quantities that differ from the published metrics they previously resembled. Deprecated module and model-field aliases preserve supported reads and constructor inputs; serialized output uses canonical names. See `MIGRATION.md`.
- Classified video aggregations of image metrics and materially different models or preprocessing as adaptations, including CSIM, FVD, MCD and EvalCrafter/VBench wrappers. These values must not be compared as reproductions of the cited benchmarks.
- **distribution metrics, p1203, i2i_learned, psnr99**: classified video feature sampling, synthesized session inputs, configurable encoders, pairwise CLIP scoring, resized LPIPS inputs and video aggregation as adapted; default provenance selection excludes these fields unless explicitly enabled.
- Distribution metrics require a real reference set; removed self-comparison and substitute backends that measured different quantities. Missing backends leave scores unset.
- **aesthetic**: native Aesthetic Predictor V2.5 scale replaces the 0–100 rescale; the duplicate compatibility output has the same provenance and aesthetic category.
- **ocr_fidelity**: mean OCR error replaces best-frame fidelity; lower values are better. Filtering and downstream thresholds must account for the direction change.
- **motion_amplitude**: binary motion-class agreement replaces a continuous magnitude score; CLIP consistency, flow, reconstruction and audio metrics use corrected sampling and aggregation. Detailed before/after contracts are in `MIGRATION.md`.
- **i2v_similarity**: declared as an Ayase-defined windowed-median blend, with existing field names retained.

### Fixed

- **provenance**: complete output declarations, traceable source citations, field-level gating and preservation of attribution when a module skips scoring.
- **compatibility**: legacy input translation preserves caller dictionaries and canonicalizes provenance keys.
- **tui**: failed modules, failed samples and unavailable requested backends produce a failed analysis status instead of a completion message.
- **motion_smoothness**: constructor now honors the declared all-frame default.
- **clip_temporal**: valid two-frame clips produce consecutive-frame consistency.
- **ssimulacra2**: score direction is higher-is-better in validation, filtering and documentation.
- **audio_mcd**: documentation now identifies the active pymcd MFCC/FastDTW backend rather than claiming SPTK mel cepstra.
- **audio_peaq**: uses the documented BASIC-model command interface, rejects failed executions and unsupported modes, and identifies mono-preprocessed results as adapted quantities.
- **fid, sfid**: matrix-square-root failures leave scores unset instead of emitting a different distance formula.
- **published backends**: corrected DNSMOS ordering, UTMOS API, FLIP invocation, VMAF variants, P.1203 schema, DOVER fusion and other source-specific calculations; adaptations remain explicitly labeled.
- Retained omitted upstream license notices for newly bundled evaluation code and included migration/reference documents in source distributions.

### Removed

- Non-implementable stubs and their score fields: adadqa, aigcvqa, clipvqa, fgd, fmd, presresq, qclip, sqi, t2v_compbench, t2veval, thqa, ugvq, umtscore, unified_vqa, unqa, video_atlas and videoreward. Later declarations requiring external backends are documented as unavailable.
- Unverified NIMA ONNX implementation; its module and field names now resolve through deprecated aliases to NIMA.
- Ayase-defined aggregate fields that obscured their components, including technical quality, STREAM spatial, Ref4D overall and mixed edit-reward summaries. Supported component outputs remain available; see `MIGRATION.md`.

## [0.1.79] - 2026-09-24

### Added

- **facesim**: FaceSim-Cur and FaceSim-Arc - face identity of a video against a reference face image in the CurricularFace and ArcFace spaces, ported from the official ConsisID and OpenS2V-Eval evaluation scripts (protocols `consisid` and `opens2v`); reproduces the OpenS2V demo score within the onnxruntime GPU/CPU spread.
- **speaker_sim**: SIM-o - WavLM-TDNN speaker similarity to the original reference recording, ported from the F5-TTS / seed-tts-eval evaluation code; reproduces the published ground-truth SIM-o on LibriSpeech-PC test-clean (0.695 against 0.69). The WavLM upstream of s3prl is bundled, so the metric no longer downloads s3prl through torch.hub and runs with torchaudio 2.x.

## [0.1.78] - 2026-09-24

### Added

- **exposure**: now records `underexposed_pixel_ratio` and `overexposed_pixel_ratio` (share of gray pixels below 15 / above 240) as metrics, so clipped shadows and blown highlights can be sorted and filtered, not only warned about.

### Changed

- **deduplication** / **dedup**: detects near-duplicates instead of exact pHash matches only — samples within `hamming_threshold` bits (default 4; 0 restores exact matching) are grouped transitively across the whole dataset, the sample with the best `priority_metric` (default `technical_score`) is kept, and every other member gets a `near_duplicate` warning naming it. Samples restored from a resumed run are included.

### Fixed

- **lip_sync**: videos whose path contains spaces are measured instead of being reported as having no talking face; the bundled SyncNet now calls ffmpeg with an argument list, and a failed frame or audio extraction is raised as an error rather than yielding empty LSE-D / LSE-C.

## [0.1.77] - 2026-09-20

### Added

- **imagebind_score**: added the official JavisBench raw ImageBind audio-video semantic cosine as a separate field, with explicit non-synchronization limits and compatibility preprocessing for current Torchaudio/PyTorchVideo releases.
- **hand_gesture_dynamics**: added separate DWPose hand/finger observability, articulation, openness, pinch, shape-speed, and left/right asymmetry diagnostics for unaligned single-person reference videos.
- **voice_identity_drift**: added temporal ECAPA-TDNN speaker-embedding coverage, tail, opt-in threshold-run, and normalized trend diagnostics against a reference voice set.
- **gaze_dynamics**: added separate MediaPipe eye-look activation location, amplitude, speed, binocular-disagreement, and coverage diagnostics for unaligned reference videos.
- **speech_pause_rhythm**: added transparent Silero-VAD speech-span, activity, internal-pause, and normalized timing-pattern diagnostics for matching-content reference speech.
- **cvvdp_ml_saliency**: added the official experimental saliency-weighted ColorVideoVDP learned regressor for aligned full-reference streaming-distortion assessment.
- **cvvdp_ml_transformer**: added the official experimental learned-pooling ColorVideoVDP variant for aligned full-reference streaming-distortion assessment, with its published generalization and optimization limits documented.
- **pose_heat_ssim**: added strict frame-corresponding 133-keypoint pose-heatmap SSIM and coverage using the RTMLib Wholebody backend, with explicit single-actor and reproducibility limits.
- **fvmd**: replaced the unavailable placeholder with the pinned official Apache-2.0 PIPs++ runtime, released velocity/acceleration histogram features, verified checkpoint hash, and reference-distribution Fréchet calculation.
- **face_motion_preservation**: added strict frame-corresponding landmark-pair Pearson/CCA and EAR/blink preservation diagnostics as an explicitly non-interchangeable MediaPipe adaptation of the published FaceMotionPreserve evaluation protocol.
- **prove**: added PROVE RC-S spatial and RC-T temporal removal-coherence metrics using pinned DINOv2-Giant patch features and explicit removal masks.
- **cdpam**: added the optional learned full-reference perceptual audio distance with pinned official package/checkpoint provenance and modern PyTorch compatibility.
- **squim**: added reference-free TorchAudio SQUIM estimates for STOI, wideband PESQ, and SI-SDR with explicit estimator semantics.
- **audio_log_f0_dtw**: added MFCC-DTW-aligned log-F0 error, voiced/unvoiced disagreement, and alignment coverage for matching-content reference speech.
- **distill_mos**: added the official Distill-MOS overall speech-quality estimate with bounded windowing and documented English/VoIP domain limits.
- **speech_bert_score**: added the official WavLM-Large SpeechBERTScore precision metric for matching-content reference speech.
- **body_motion_kinematics**: added separate pose-normalized speed, acceleration, jerk, range, symmetry, idle-time, and coverage diagnostics for unaligned single-person videos.
- **audio_prosody_dtw**: added DTW-aligned speech energy, voicing, duration, and path-warp diagnostics without an unsupported aggregate style score.
- **face_identity_drift**: added temporal ArcFace coverage, lower-tail, trend, and optional threshold-run diagnostics against reference face embeddings.

### Changed

- **metric documentation**: every module header now states its intended input, reference relationship, score semantics, and material applicability limits; helpers and result adapters explicitly delimit what they do not compute or validate.
- **model catalogue**: consolidated runtime-weight provenance and licence disclosures in `MODELS.md`; Ayase's own code remains MIT while downloaded weights retain their upstream terms.

### Fixed

- **audio_visual_sync**: corrected the documented lag-sign convention and distinguished it from Synchformer's native convention.
- **hdr_metadata**: corrected MaxFALL/MaxCLL wording so ordinary OpenCV uint8 results are described as code-value proxies rather than verified HDR luminance in nits.
- **watermark_classifier**: documented that the fallback predicts AI-generated imagery rather than watermark probability.
- **DWPose assets**: corrected pinned weight URL metadata.

### Removed

- **expression_similarity**: removed the Ayase-authored time-free blendshape composite and its six fields because its formula and weights lacked published validation as a measure of person-specific expression manner. Use task-specific, sourced metrics instead of treating it as an identity signal.

## [0.1.76] - 2026-09-07

### Fixed

- **pipeline**: frame sampling is independent of module order; failed final batch calculations mark runs incomplete and still release resources.
- **audio**: stereo resampling preserves the time axis and channel layout across decoding backends.
- **CLI**: reject unknown or uninitializable requested modules and invalid output formats before processing; prepare report directories before execution.
- **reports**: reject unsupported export formats explicitly and create missing parent directories.

## [0.1.75] - 2026-09-03

### Added

- **licence notice**: metrics that run non-permissive vendored code now declare it and log a notice at setup. Four components impose terms Ayase's MIT does not cover: CoTracker (CC BY-NC 4.0), ImageBind (CC BY-NC-SA 4.0), MJ-Video (no licence file upstream), and VBench 2.0, which carries GPL-3.0 (mmyolo) and CoTracker inside. README and `ayase/vendor/README.md` list which metric is affected by what. This is a disclosure, not a resolution: the plan for 1.0 is to replace these components with implementations the project can license itself.

### Fixed

- **stripped licences**: the vendored trees kept none of their upstream LICENSE and NOTICE files, which Apache-2.0, BSD and MIT all require to be retained on redistribution. Restored.

### Changed

- **no source-code downloads**: the MJ-Video, VQA2, VILA and s2wrapper runtimes are vendored in-tree (`ayase.vendor`), trimmed to what inference reaches: 126 MB of upstream snapshots become 5.4 MB, with datasets, notebooks, demo media and the training paths left out. Ayase downloads weights, never code.
- **cotracker**: the three modules that used CoTracker2 now build it from the already-vendored architecture instead of `torch.hub`, which fetched the upstream repository. Same network, same `cotracker2.pth`, no code download.
- **vbench2**: the evaluator is vendored too. The upstream snapshot is 261 MB, but 142 MB of that is four copies of one LVIS annotation file inside vendored detector repositories; scoring needs 14 MB of Python and the 0.4 MB `VBench2_full_info.json`, which is now shipped and used as the default full-info path (it previously pointed at a file that does not exist, so the module always required `full_info_path` to be set by hand).

## [0.1.74] - 2026-09-02

### Added

- **voice_identity**: added ECAPA-TDNN speaker similarity against a reference set, calibrated on real footage before use: AUC 0.984 over an exhaustive sweep of 4095 clip pairs, 91 of 91 nearest neighbours correct.
- **head_pose_similarity**: added head-motion manner comparison that reports angle and rate agreement separately, since angles carry camera placement and rates survive a camera change. AUC 0.718, 84 of 89 correct.
- **motion_manner_similarity**: added per-joint-group speed-distribution comparison. It does NOT separate people on the material it was calibrated on (AUC 0.536 against a 0.32 chance base) and a shuffle test found no temporal signal in the channel; the module documents this and must not be used as an identity discriminator.

### Changed

- **cotracker weights**: CoTracker checkpoints now come from the authors' HuggingFace copy rather than Meta's file server, shared by the three modules that load it instead of repeated in each.
- **dinov2 weights**: world_consistency takes DINOv2 weights from the same mirror `spectral` uses, so the two modules share one download.
- **expression_similarity**: output fields are assigned explicitly rather than through a setattr loop, so the docs generator sees them.

### Fixed

- **docs generator**: a relative import produced an empty package name that rendered as a stray comma in the package list of METRICS.md.

## [0.1.73] - 2026-08-28

### Added

- **id_sim**: added the public CVPR 2026 ID-Sim fine-grained visual identity distance with official MIT adapter heads and HF-only model weight loading.
- **nearid**: added the public ECCV 2026 near-distractor-aware identity similarity using the official Hugging Face model.
- **masc**: added the public masked-maxcos concept-preservation score with explicit reference-mask support and pinned SigLIP2 NaFlex weights.
- **silent_lip_stability**: added THEval's Silero-VAD-conditioned silent-mouth lip-opening MAD for detecting involuntary mouth motion during silence.
- **lip_dynamics**: added THEval's pairwise lip-landmark variation metric for measuring mouth-shape diversity in talking-head video.
- **eyebrow_dynamics**: added THEval's inter-eye-normalized eyebrow micro-expression intensity metric.
- **head_motion_dynamics**: added THEval's head-pose, derivative, and face-translation complexity equation using the pinned MediaPipe pose transform.
- **mouth_quality**: added localized MUSIQ scoring over padded lip-region crops to expose mouth defects hidden by whole-frame quality scores.
- **video_edit_motion_fidelity**: added MTBench-style dense trajectory matching between a source and edited video using HF-hosted CoTracker3.
- **temporal_risk_rate**: added the fraction of sampled video time classified as unsafe, complementing peak-frame `nsfw_score` without changing it.
- **watermark_robustness_score**: added VideoMarkBench-style watermark-strength retention under five common spatial and temporal perturbations.
- **long_form_transition_stability**: added boundary-local detection of black frames, flashes, duplicates, and freezes while allowing normal scene cuts.
- **long_form_event_fulfillment**: added absolute per-event CLIP grounding coverage alongside TC-Bench's existing temporal-order scores.

### Changed

- **quality gates**: source validation now enforces clean first-party lint and strict MyPy checks for core pipeline files.
- **external plugins**: discovery rejects Python file symlinks that resolve outside the configured trusted plugin folder.

### Fixed

- **installation**: constrained librosa to the range required by the mandatory MS-CLAP backend so a fresh `pip install ayase` resolves successfully.
- **pc_psnr**: point clouds without reference normals now retain their valid D1 score and leave the unavailable D2 score unset instead of discarding both metrics.
- **CoTracker3**: the maintained vendored runtime now uses a single bilinear sampler and valid SuperPoint/GELU definitions.

## [0.1.72] - 2026-08-20

### Added

- **isolated client**: `pip install ayase --no-deps` installs the lightweight client from the regular Ayase wheel; it creates a private version-matched runtime and exposes `run`, `results`, `stats`, and `export` over loopback.
- **wire protocol**: the Ayase wheel now includes a dependency-free shared contract for endpoints, handshake validation, errors, and result DTOs.

### Changed

- Existing `pip install ayase`, CLI, and in-process Python API remain the default.

## [0.1.71] - 2026-08-18

### Added

- **`expression_similarity`**: compares how two videos of a person emote, with no temporal alignment at all. Where `expression_following` asks whether a generation reproduced a driver frame by frame, this asks whether the person emotes in the same manner, so the two clips need not be the same take, the same length, or the same speech. Each clip is reduced to three time-free descriptions of its 52 blendshape coefficients -- the distribution of each coefficient (compared as a 1-D Wasserstein distance), the coefficient correlation matrix, and the rate of change per second -- reported as one composite score plus its three components. A fourth number, the range ratio, exposes a face that stayed still, a failure that expression-invariant identity metrics cannot see by construction. Asked to pick the matching clip out of three, it is right 80.9% of the time against 33.3% for guessing; scores of different pairs sit close together, so it ranks candidates against a shared reference rather than passing a fixed threshold.

### Changed

- **blendshape decoding is now shared**: `expression_following` and `expression_similarity` read the MediaPipe Face Landmarker through one extractor, so a change to decoding cannot reach one metric and not the other. Public names of `expression_following` are unchanged.

## [0.1.70] - 2026-08-18

### Fixed

- **paddlepaddle-gpu auto-install**: the runtime swap to the GPU paddle build silently downgraded torch's CUDA stack. The GPU wheel pins fifteen `nvidia-*-cu12` distributions with `==` at the CUDA line it was built against, torch pins the same fifteen at its own line, and no resolution satisfies both -- so the import-time install always won and left torch running against older libraries than it was built for, with nothing reporting it. The install now runs with `--no-deps`, which is safe because torch is a hard dependency (its CUDA libraries are always present, and CUDA minor releases are backward compatible) and the GPU wheel's non-CUDA requirements are identical to those of the CPU wheel already installed. The install is also serialised by a lock file, so several worker processes importing ayase at once no longer run several pip installs into one environment, and the result is verified by a real GPU op in a fresh interpreter rather than assumed.
- **build**: pinned `hatchling<1.32` in `build-system.requires`. Hatchling 1.32 emits `Metadata-Version: 2.5`, which neither twine nor PyPI accepts, so an unpinned build produced a distribution that passed the build step and then failed to upload.

## [0.1.69] - 2026-07-31

### Added

- **pose primitive** (`ayase.pose`): per-frame COCO-17 keypoints, boxes and confidences behind the same RTMPose/YOLOX weights as `rtmpose_fidelity`, which reduces them to a single score. Consumers that need the skeletons themselves -- driver comparison, contact, tracking, border-aware disappearance -- previously had no way to obtain them.
- **face primitive** (`ayase.faces`): `face_tracks` follows every face by box AND embedding together (geometry alone merges two people whenever they cross), and `identity_series` returns the per-frame similarity to a GIVEN target instead of an average over whichever face was found.
- **pose_driver_fidelity**: body-pose fidelity to a driving video (PCK over skeletons aligned by shoulder width and matched by relative time), complementing `expression_following`, which covers facial expression only.
- **multi_subject_identity**: per-subject identity in multi-person clips; tracks are assigned to the reference identities as a whole and the WORST subject is reported, since a mean hides the very failure the metric exists to catch.
- **active_speaker**: lip-sync separation between faces -- how far the best-synced face is ahead of the runner-up. A face with no detected talking mouth scores zero rather than being dropped: that is the answer, not a measurement failure.
- **object_permanence**: `object_permanence_interior_vanish`, `object_permanence_border_exit` and `object_permanence_occlusion_share` tell a track that left through the frame edge from one that vanished mid-frame; the existing score is unchanged.
- **adaface**: added `adaface_identity_similarity`, a second face-identity backbone (AdaFace, CVPR 2022) next to the ArcFace-based `identity_loss`, using the author-published CVLface checkpoints pinned by revision and a vendored MIT IResNet backbone.

### Fixed

- **identity_loss**, **dino_face_identity**: tightly cropped face chips (an aligned face filling the frame) were skipped entirely because the detector needs context around the head; detection now retries once on a replicate-padded copy (`pad_retry`, set to `0` for the previous behaviour). `identity_loss` also scores the largest detected face instead of the first one.
- **cgvqm**: declared the metric group so `cgvqm` is reported under full-reference quality instead of falling through to "other".
- **love_results**, **phyground_results**, **ref4d_results**: the registry is keyed by module name while the readiness report is keyed by file name, so these three -- the only modules whose file stem differed from their name -- were reported ready yet could not be resolved. The files now match their module names.
- **help**: asset ids in the models table are folded when the terminal is narrow, so a long checkpoint name was unreadable in captured output; the CLI contract test now pins the console width instead of depending on it.

## [0.1.68] - 2026-07-28

### Added

- Added independently validated image-edit, video-edit, image/video fidelity, music-quality, audio-distribution, rendered-video, and perceptual video-quality metrics, including CycleReward, DICE, VE-Bench, ColorVideoVDP, UVQ 1.5, VQA², CGVQM, MuQ-Eval, and MAUVE Audio Divergence.
- Added LOVE, Ref4D, and PhyGround result importers with separate module boundaries and declared dataset-level metadata.

### Changed

- **expression_following**: documented that blendshape comparison suppresses rather than removes face-shape signal, and that scores are comparable only across clips with similar framing.
- Renamed metric modules and backend identifiers to use method or model names rather than status labels; `vbench2`, `nima_onnx`, `love_results`, `ref4d_results`, and `phyground_results` now expose neutral registry names.
- Renamed the unavailable-runtime flag to `requires_external_backend` and describe those modules by their operational requirement instead of assigning an experimental status.
- **vebench**: moved all six evaluator checkpoints to a pinned Hugging Face snapshot and removed the Google Drive downloader dependency.
- Added `.artifacts/` and `.tmp/` to `.gitignore`.

### Fixed

- Corrected generated metric/model metadata for local and pip-package sources, model URL validation, MAD dataset statistics, and shared result-adapter field ownership.

## [0.1.67] - 2026-07-22

### Added

- **flow**: `raft_flow_field(prev_rgb, cur_rgb) -> (H, W, 2)` and `load_raft_flow_model`, exposing the dense RAFT-Large displacement field that `advanced_flow` / `raft_motion` compute internally and then discard. Downstream consumers that need the full field (camera-motion compensation, subject-region residual flow) can now share one RAFT backend, weights (`C_T_SKHT_V2`) and preprocessing instead of duplicating the torchvision path.

## [0.1.66] - 2026-07-20

### Added

- **expression_following**: identity-invariant driver-expression fidelity using temporally aligned MediaPipe facial blendshape trajectories, with coverage and per-frame diagnostics.

### Changed

- **worldmodelbench**: the VILA judge source now downloads as a trimmed archive containing only the inference package, cutting the fetch from 8.3 MB to 0.8 MB.

## [0.1.65] - 2026-07-13

### Added

- **vbench2**: native Apache-2.0 VBench 2.0 evaluation with setup-time checkpoint resolution, all 18 intrinsic-faithfulness dimensions, and five category aggregates.
- **worldmodelbench**: native VILA-judge evaluation for instruction following, physical adherence, commonsense, and seven component scores, with the official judge downloaded during setup.
- **mj_video**: native MJ-VIDEO-2B inference for the learned overall preference reward, five aspect rewards, and raw 28-criterion training diagnostics, with weights downloaded during setup.
- Pipeline JSON reports now expose requested, mounted, and failed module coverage through `run_status`.
- Interactive `ayase help [metric-or-module]` catalog with output semantics, owning modules, model assets, automatic-download status, dependencies, defaults, and runnable CLI/profile examples.

### Changed

- Dataset scanning indexes media and caption sidecars in one directory traversal.
- **rqvqa**: reports the released PLCC-trained raw regression output instead of clipping it to 0–1; the published score is unbounded and higher is better.
- **videoscore2**: soft ratings use the probability-weighted expectation on the documented 1–5 scale; the existing sampling default is unchanged.
- **vbench2**, **worldmodelbench**, and **mj_video**: external source archives and non-Hugging-Face checkpoints are resolved through the `AkaneTendo25/ayase-runtime-assets` mirror; native Hugging Face model repositories remain unchanged.
- Mirrored model files now use flat module directories at the repository root; the duplicate `weights/` hierarchy and all runtime references to it were removed.
- The `dev` extra now installs `pytest-asyncio`, which is required by the TUI test suite.

### Fixed

- **rqvqa**: replaced the invalid Transformers loader with the published ten-fold Swin-B/BoT ensemble and its real SlowFast, Q-Align, LIQE, and FAST-VQA feature streams; all non-Hugging-Face checkpoints are resolved through the Ayase model mirror, and stochastic FAST-VQA fragment selection is isolated for reproducible scoring.
- **depth_consistency/depth_map_quality**: strict-load all supported MiDaS Small, Hybrid, and Large checkpoints from the Ayase model mirror.
- **song_eval**: register the published attention head as a real PyTorch module and strict-load its mirrored checkpoint instead of silently leaving its parameters unusable.
- Pipeline state fingerprints now include module source, runtime versions, model declarations, and score-affecting runtime configuration; sample cache signatures include structured metadata and annotations.
- Requested modules and hooks that fail initialization or execution now mark affected samples incomplete instead of producing cacheable partial results silently.
- **videophy**: VLM judgments ignore unrelated pre-existing issues and isolate physical and semantic issue ranges from each other.

## [0.1.64] - 2026-07-10

### Added

- **VMBench motion axes** — the five perception-aligned motion metrics from VMBench (AMAP-ML, ICCV 2025) are ported faithfully and run from a plain `pip install ayase`:
  - `object_integrity` (`object_integrity_score`): bone-length / joint-angle temporal integrity on the rtmlib RTMPose backend.
  - `vmbench_mss`: motion smoothness via Q-Align per-frame quality-jump detection over centred sliding windows.
  - `vmbench_pas` (`perceptible_amplitude_score`): subject-vs-background tracked-point motion amplitude (GroundingDINO + SAM + CoTracker3).
  - `vmbench_cas` (`commonsense_adherence_score`): VideoMAEv2 ViT-giant 5-level ordinal commonsense-plausibility rating.
  - `vmbench_tcs` (`temporal_coherence_score`): implausible object vanish/emerge over SAM2-propagated masks (GroundingDINO + SAM2 + CoTracker3).
- Self-contained, pure-torch vendored backends (no new dependencies; weights auto-downloaded from Hugging Face): GroundingDINO SwinB, SAM ViT-H, SAM 2.1 Hiera-L, VideoMAEv2 ViT-giant, Q-Align (mPLUG-Owl2), and CoTracker3 (offline).

## [0.1.63] - 2026-07-10

### Added

- **clip_image_similarity**: video support — CLIP-I is averaged over sampled frames (previously image-only, videos were skipped).

## [0.1.62] - 2026-07-10

### Changed

- **lip_sync**: LSE-C / LSE-D are now computed by a bundled reference-free SyncNet (mirrored weights), removing the external `syncnet` package dependency and the need for an external evaluation dataset.

## [0.1.61] - 2026-07-10

### Added

- **rtmpose_fidelity**: RTMPose keypoint-confidence pose-plausibility metric (rtmlib backend), plus `LSE-D` and `person_count` outputs.

## [0.1.60] - 2026-07-06

### Fixed

- **dreamsim**: the reference path (`image` + `reference_path`) now accepts video inputs. It opened both paths as still images, so a video reference or a video sample raised `cannot identify image file`; it now samples frames from videos (single frame for images), pairs them by position, and averages — matching how `dino_face_identity` handles video.

## [0.1.59] - 2026-07-06

### Fixed

- **dreamsim**: the perceptual-similarity metric never populated for real inputs. `dreamsim(pretrained=True)`'s `preprocess` already returns a batched `(1, 3, H, W)` tensor, so the extra `unsqueeze(0)` made it 5-D and the model's forward raised; the CPU input tensors were also never moved onto the model's (CUDA) device. Both the reference (`image` + `reference_path`) and inter-frame (video) paths now compute a value. The failure was silent because `process()` swallows the exception and the module tests only checked that the sample was returned — those tests now assert the metric is populated when the backend is available.

## [0.1.58] - 2026-07-04

### Changed

- **dreamsim**: the base DINO ViT-B/16 backbone pulled by `dreamsim(pretrained=True)` via `torch.hub` is now pre-cached from the `AkaneTendo25/ayase-runtime-assets` HF mirror into the torch hub checkpoints directory before the model loads, matching the mirror path `dover` uses for its ConvNeXt backbone. The checkpoint (originally `dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth`) then loads offline. Metric values are unchanged — identical checkpoint.

## [0.1.57] - 2026-07-04

### Changed

- **dino_face_identity**: the DINOv2 backbone weights are now fetched from the `AkaneTendo25/ayase-runtime-assets` HF mirror instead of the torch.hub entrypoint's fbaipublicfiles original; the architecture still comes from the torch.hub repo code. This aligns the checkpoint download with the mirror the other modules already use. Metric values are unchanged — identical architecture and identical weights. Adds a `models_dir` config key (default `"models"`) so the weights land in the standard Ayase model cache.

## [0.1.56] - 2026-07-03

### Changed

- **deps**: raised the torch stack ceiling to `<2.11` (`torch>=2.1.0,<2.11`, `torchvision>=0.16.0,<0.26`, `torchaudio>=2.1.0,<2.11`; previously `torch<2.8`). torch 2.10 is the newest release whose default PyPI wheels still ship CUDA 12.x builds, so a plain `pip install ayase` keeps a GPU-working torch on CUDA 12.x drivers while allowing modern torch. torch 2.11+ default to CUDA 13 wheels, which silently fall back to CPU on 12.x drivers, so they stay excluded until the target hosts move to CUDA 13.

## [0.1.54] - 2026-06-10

### Added

- **evoquality**: added ByteDance EvoQuality self-evolving VLM no-reference quality rating (1-5) with transformers and OpenAI-compatible endpoint backends.
- **qwen_image_bench**: added Qwen-Image-Bench text-to-image judge metrics for Quality, Aesthetics, Alignment, Real-world Fidelity, Creative Generation, and overall scoring.
- **hpsv2** / **unified_reward_2** / **unified_reward_edit**: added DiffSynth image-quality metric parity for standalone HPSv2, UnifiedReward 2.0, and UnifiedReward Edit scoring.
- **release**: added `ayase release prepare VERSION` to bump both version files, promote `[Unreleased]` changelog entries, and regenerate release docs/counts in one command.

### Changed

- **metrics**: every module now declares the category of the metrics it produces via a `metric_groups` class attribute, folded into `QualityMetrics._FIELD_GROUPS` at discovery time. The central grouping table is now empty — adding a self-describing module needs no edit to `models.py`. Added consistency tests that fail loudly if a metric field is ungrouped or a module declares a metric/group for a non-existent field.

### Removed

- **models**: dropped three placeholder `QualityMetrics` fields that no module produced (`human_preference_score`, `engagement_score`, `perceptual_hash`). Resume/state caches written by older versions still load — unknown metric keys are dropped with a warning instead of discarding the cached sample.

## [0.1.45]

### Fixed

- **_compat.ensure_paddle_gpu**: probe paddle presence via `importlib.metadata` instead of `import paddle` — the latter cached the CPU build in `sys.modules` and prevented the lazy GPU swap from taking effect in the same process.

## [0.1.44]

### Changed

- **deps**: only pin CPU `paddlepaddle>=3.0` (PyPI forbids direct URLs to GPU wheels). The OCR modules detect CUDA at first `setup()` and lazily install the matching `paddlepaddle-gpu==3.3.1` wheel from paddle.org index via subprocess — so `pip install ayase` followed by OCR usage just works on CUDA hosts without extra flags.

## [0.1.43]

### Changed

- **deps**: GPU paddle wheel is now pinned via PEP 508 direct URL for Linux + Python 3.10 + x86_64 (CUDA 12.6 build of paddlepaddle-gpu 3.3.1). Other platforms fall back to plain `paddlepaddle>=3.0`. Removes the manual extra step required to get GPU OCR working.

### Removed

- **ayase-bootstrap** CLI (introduced in 0.1.42) — no longer needed now that paddle-gpu is resolved by pip directly.

## [0.1.42]

### Changed

- **deps**: require `paddleocr>=3.0` and `paddlepaddle>=3.0`; removed paddleocr 2.x compatibility branches in `ocr_fidelity` and `text_detection`.
- **ocr_fidelity** / **text_detection**: accept `text_recognition_model_name` in module config to bypass `lang`-based auto-routing (e.g. force `cyrillic_PP-OCRv5_mobile_rec` instead of the default `eslav_PP-OCRv5_mobile_rec`, which hangs on init in PaddleOCR 3.5.0).

### Added

- **ayase-bootstrap** CLI: `ayase-bootstrap --gpu` auto-detects CUDA and installs the matching `paddlepaddle-gpu` wheel from paddle.org index (CUDA 11.8 / 12.0 / 12.3 / 12.6). Required for GPU OCR inference, which standard `pip install` cannot resolve from `pyproject.toml`.

## [0.1.41]

### Fixed

- **text_detection**: PaddleOCR 2.x is now supported alongside 3.x (the module previously called `.predict()` unconditionally and silently produced `None` on 2.x).

## [0.1.40]

### Changed

- **text_detection**: `lang` is now read from module config (defaults to `"en"`); previously hard-coded to English.

## [0.1.39]

### Fixed

- **ocr_fidelity**: aggregate frames via per-frame best NED (EvalCrafter "rendered correctly at least once" semantics).

## [0.1.38]

### Fixed

- **background_consistency**: fixed `F.cosine_similarity` 1D crash on the 2D embedding tensor returned by `cached_clip_image_features`; the metric reports values again instead of silently falling back to `None`.
- **i2v_similarity**: stripped OpenAI-CLIP metadata keys (`context_length`, `input_resolution`, `vocab_size`) before `open_clip` `load_state_dict`, allowing the bundled `.safetensors` checkpoint to load.
- **clip_temporal**: reverted `face_consistency` to consecutive-pair averaging (EvalCrafter rolling window) after the 0.1.37 switch to first-frame similarity caused unexpected drops on long clips with camera motion.

## [0.1.37]

### Added

- **pipeline**: added runtime timing, per-sample frame/feature caching, shared pipeline-scoped model resources, and optional attention backend config for faster inference.
- **pipeline**: added optional dataset-level sample batching via `sample_batch_size`, `Pipeline.process_samples()`, and overridable module `process_batch()` hooks.
- **examples**: added `examples/benchmark_inference.py` for comparing inference throughput across `sample_batch_size` values.
- **audio_isc** and **audio_kl**: added optional dataset-level audio distribution metrics with PANNs/PaSST backends.
- **clap_score**, **imagebind_score**, and **nima_onnx**: added first-class optional CLAP/ImageBind audio-text alignment and NIMA ONNX modules.

### Changed

- **video modules**: batched selected CLIP/DINO/VLM frame inference paths and reused shared frame sampling to reduce duplicate video decoding.
- **CLIP VQA modules**: extended shared CLIP model, frame, and feature reuse to Q-CLIP, VQA^2, UGVQ, VQAThinker, VQ-Insight, VideoReward, and background consistency.
- **CLIP modules**: added true cross-sample CLIP frame batching for semantic alignment, CLIP temporal consistency, and the shared-cache CLIP VQA/reward modules.
- **CLIP modules**: extended shared HuggingFace CLIP/X-CLIP loading, feature caching, and batch feature paths across temporal, safety, compositional, distribution, and dataset-analytics modules.
- **OpenAI CLIP modules**: shared `clip.load()` resources and cached OpenAI CLIP text/image features across LMM-VQA, PreResQ, VQAScore fallback, MD-VQA, ModularBVQA, and Unified-VQA.
- **fad**: added PANNs CNN14 and PaSST backbone support while preserving the legacy VGGish-compatible dataset metric aliases.

### Fixed

- **OpenAI CLIP modules**: fixed RGB/BGR frame conversion on LMM-VQA and PreResQ CLIP paths.
- **metrics docs**: declared CLAP, ImageBind, legacy NIMA, FAD-backbone, audio ISC, and audio KL outputs so generated docs and dataset stats match module behavior.

## [0.1.36]

### Added

- **fvd**: added `content_debiased` and `dinov2` backbones (Ge et al. CVPR 2024 + rFVD); legacy `r3d18` remains the default.
- **audio_nisqa**: added NISQA multidimensional speech quality (MOS, noisiness, coloration, discontinuity, loudness) with vendored upstream source and auto-downloaded weights to avoid the `pip install nisqa` dependency cascade.
- **audio_peaq**: added reference-based ITU-R BS.1387 audio codec quality (ODG, DI) with peaqb/Bark-band/log-spectral-distance tiers.
- **geneval**: added GenEval T2I compositional benchmark (NeurIPS 2024) with mmdetection/YOLO/CLIP tiers.
- **tc_bench**: added TC-Bench temporal compositionality scoring for text-to-video.
- **videophy**: added VideoPhy-2 VLM-based physics adherence (LLaVA-NeXT-Video / vlm_judge / trajectory tiers).
- **entitybench**: added cross-shot identity/appearance consistency batch metric (DINOv2+InsightFace / CLIP / histogram tiers).

### Changed

- **deps**: tightened pins so fresh installs get GPU-working torch on CUDA 12.x drivers - `torch<2.8`, added `torchaudio<2.8`, capped `transformers<5.0` and `huggingface-hub<2.0`, dropped deprecated `typer[all]` extra.

## [0.1.31]

### Added

- **blip_score**: added BLIP caption-alignment scoring for visual samples.
- **cmmd**: added dataset CMMD distribution scoring with model and proxy backends.
- **prdc_dinov2**: added precision, recall, density, and coverage dataset metrics.
- **fid**: added dataset FID scoring with Inception and proxy feature backends.
- **asr_cer** and **asr_wer**: added cached ASR transcript error-rate metrics.
- **scoreq**, **ttsds2**, and **audio_utmos_v2**: added speech-quality scoring modules with graceful proxy fallbacks.
- **human_clap** and **pam**: added CLAP-based audio-text relevance and anti-prompt metrics.
- **kad**: added Kernel Audio Distance dataset scoring.
- **aqascore**: added opt-in audio question-answering quality scoring.
- **image**: added public `ayase.image` loading and frame-sampling helpers for downstream image adapters.

### Changed

- **semantic_alignment**: added configurable OpenCLIP backend support for legacy image-to-image adapter compatibility.
- **fad**: added optional FAD∞ extrapolation mode alongside the existing FAD dataset metric.

### Fixed

- **dnsmos**: fixed torchmetrics backend detection to use `DeepNoiseSuppressionMeanOpinionScore`.
- **audio_visual_sync**: added configurable segment sizing and an optional Synchformer backend hook while preserving the energy-correlation default.

## [0.1.30]

### Added

- **unified_vqa**: added a dedicated `unified_vqa_score` metric while preserving the legacy `dover_score` compatibility alias when unset.
- **kandinsky_motion**: added declared camera, object, and dynamics motion metrics and model metadata.

### Changed

- Generated docs now use packaged-only module discovery by default, document DatasetStats outputs, and keep README counts aligned with the docs generator.
- `METRICS.md` now always includes static per-module test coverage links, even when generated without live pytest status collection.
- Model docs now classify CLIP variants separately from HuggingFace repositories and support offline deterministic regeneration.

### Fixed

- Pipeline module and hook execution now rejects non-`Sample` returns without corrupting the current sample.
- Dataset-level modules and vendored/third-party model modules now declare required `metric_info` / `models` metadata for docs generation.
- Core config and pipeline typing now pass the configured strict MyPy target.

- Core config loading now lets `AYASE_*` environment overrides take precedence over TOML values
- Pipeline cache and resume state now validate caption/reference context, reject stale persisted entries, and keep aggregate stats consistent when entries are replaced or skipped
- Resume state now records a pipeline fingerprint, rejects incompatible or legacy untrusted caches, and rolls back partial module registrations from failed imports
- Resume loading now replaces prior in-memory state, fingerprints effective `test_mode`, makes `modules check` mount modules with the loaded runtime config for real readiness, hard-fails unknown `run`/`stats` format values, guarantees TUI pipeline cleanup after execution errors, and resets `AyasePipeline.run()` state between runs
- Corrupt state files now leave the current in-memory pipeline state intact, and plugin readiness no longer keeps stale entries after broken plugin files are removed
- External plugins now reload when their source files change, unregister when removed, and repeated low-level `Pipeline.start()`/`stop()` cycles begin with a fresh run state
- `AyasePipeline.run()` now preserves caller-installed pipeline hooks and public module-config overrides across fresh run rebuilds, and external plugin readiness entries are namespaced by plugin file path so same-named plugins in different folders no longer overwrite each other
- Required model/weight downloads now reject path-escaping filenames and save atomically
- TUI and CLI file execution paths now attach sidecar captions consistently and inject the same runtime config (`models_dir`, `parallel_jobs`) as the profile/API path
- `ayase stats` now counts image-only datasets, `filter --mode list` no longer requires `--output`, and `scan`/`run` no longer create hidden artifact reports when stdout or explicit `--output` is used
- Duplicate module names now fail fast during auto-registration instead of silently overwriting each other
- Install/runtime docs no longer reference nonexistent extras, and the legacy `requirements-lock.txt` workflow was removed to keep `pip install ayase` as the single supported install path

## [0.1.29]

### Changed

- Replace all heuristic fallback backends with real ML implementations across 79 modules
- Modules now gracefully skip when ML backend is unavailable instead of computing proxy values
- CLIP weights on AkaneTendo25/ayase-runtime-assets converted from .pt to .safetensors
- Fix model references: KVQ (lero233/KVQ), AIGV-Assessor (IntMeGroup/), SenseVoice (FunAudioLLM/)

### Added

- **dino_face_identity**: DINOv2 face identity fields in QualityMetrics
- **test_docs_integrity**: 327 new tests verifying module documentation, field writes, model references, and no-heuristic enforcement
- Paper-accurate implementations: VSFA (quality-aware temporal pooling), VIDEVAL (60 hand-crafted features), VIIDEO/V-BLIINDS (scikit-video backend), face IQA (CR-FIQA/MagFace/SER-FIQ/GraFIQs via InsightFace), ModularBVQA (Laplacian+SlowFast rectifiers), Zoom-VQA (dual-branch IQA+VQA)

## [0.1.26]

### Added

- **videoscore2**: VideoScore2 generative video evaluation with visual quality, text-video alignment, and physical/common-sense consistency outputs
- 3 new QualityMetrics fields for VideoScore2: `videoscore2_visual`, `videoscore2_alignment`, `videoscore2_physical`
- **verse_bench**: native Ayase Verse-Bench aggregation over vendored inferencers, with dataset-level outputs stored in `DatasetStats` when a materialized benchmark dataset is provided
- 3 new DatasetStats fields for Verse-Bench: `verse_bench_overall`, `verse_bench_metrics`, `verse_bench_breakdown`
- `models` and `metric_info` class-level declarations on `PipelineModule` for explicit model/metadata documentation in `MODELS.md` and `METRICS.md`
- Module-level docstrings added to 46 modules that were missing them

### Changed

- **verse_bench**: added missing runtime dependencies to the base install (`moviepy`, `pyloudnorm`, `python_speech_features`, `wget`) so `pip install ayase` includes the vendored benchmark inferencer requirements
- `PipelineModule.get_metadata()` now returns `models` and `metric_info` fields
- `MODELS.md` generator reads `cls.models` declarations in addition to regex scanning
- `METRICS.md` generator merges `cls.metric_info` descriptions into auto-inferred output fields
- Removed unused vendor files from `verse_bench`: `aesthetic/musiq/` training code, `aesthetic/manica_utils/process.py`

## [0.1.19] - 2026-03-28

### Added

- **pickscore**: PickScore prompt-conditioned preference scoring
- **hpsv3**: HPSv3 prompt-conditioned preference scoring
- **chipqa**: ChipQA no-reference video quality scoring
- **hdr_chipqa**: HDR-ChipQA no-reference HDR video quality scoring
- **hdrmax**: HDRMAX full-reference HDR video quality scoring
- **brightrate**: BrightRate no-reference HDR video quality scoring
- 2 new QualityMetrics fields for prompt-conditioned reward scoring: `pickscore_score`, `hpsv3_score`
- 4 new QualityMetrics fields for ChipQA, HDR-ChipQA, HDRMAX, and BrightRate: `chipqa_score`, `hdr_chipqa_score`, `hdrmax_score`, `brightrate_score`
- 3 new modules: **creativity** (VBench-2.0 artistic novelty), **chronomagic** (ChronoMagic-Bench MTScore + CHScore), **t2v_compbench** (T2V-CompBench 7 compositional sub-metrics)
- 13 new QualityMetrics fields for VBench-2.0 faithfulness, ChronoMagic-Bench, and T2V-CompBench coverage
- 4 upgraded modules with tiered backends and QM scoring: **physics** (`physics_score`), **human_fidelity** (`human_fidelity_score`), **commonsense** (`commonsense_score`), **dynamics_controllability** (CoTracker + camera motion classification)
- 6 new modules: **identity_loss**, **tifa**, **tonal_dynamic_range**, **nemo_curator**, **umap_projection**, **vlm_judge presets**
- `resolve_model_path()` and `download_model_file()` utilities in `config.py`
- Explicit config params for evaluation: `ocr_fidelity.expected_text`, `motion_amplitude.expected_motion`, `action_recognition.expected_action`

### Changed

- Base installation now includes the shared runtime dependencies used by bundled metrics
- HPSv3 loads directly through the Qwen2-VL reward path used by the bundled inference code
- README metrics table redesigned as 5-column API reference
- Removed `enable_ml` flag from all modules — ML auto-detected via tiered backend pattern
- TUI: Windows drive letter support, `Path.home()` as default start directory

### Removed

- `quality.py` and `video.py` legacy files

## [0.1.18]

### Added

- **kid**: Kernel Inception Distance batch distribution metric (clean-fid/native)
- **image_reward**: ImageReward human preference scoring for text-to-image
- **image_lpips**: LPIPS perceptual distance + dataset diversity metric
- **concept_presence**: Concept detection via face detection + CLIP
- **face_cross_similarity**: Pairwise ArcFace cosine similarity matrix across dataset

### Fixed

- Fix 14 field collisions (each module now writes to unique QualityMetrics field)
- Fix 3 wrong HuggingFace model IDs (kandinsky, VideoReward, vjepa)
- Fix on_mount vs setup lifecycle in 12 modules
- Fix pyiqa device detection in 27 modules (fragile next(parameters).device)
- Fix 7 format string crashes on None values
- Fix algorithm bugs: t2v_compbench CLIP sim, commonsense scoring, chronomagic inversion
- Fix deepfake FFT spectral check (was triggering on all images)
- Fix SSIM negative variance in ws_ssim/pu_metrics
- Fix CPP-PSNR (was fabricated, now proper projection)
- Fix HDR metadata PQ EOTF applied to SDR content
- Add frame limits to 7 modules that read entire videos
- Add try/finally for VideoCapture in 5 modules
- Add audio extraction from video for audio_estoi, audio_si_sdr
- Remove async from process_sample (no await, adds overhead)
- Fix stale cache in pipeline load_state
- Fix path traversal in config.py
- Security: replace eval() with getattr(), default trust_remote_code=False

### Changed

- METRICS.md: metric-centric info panels, seaborn charts, clickable nav, source links
- MODELS.md: info panels, pyiqa as table, URL validation, weight file grouping
- Remove 21 orphaned QualityMetrics fields (batch-only moved to DatasetStats)
- Remove deprecated property aliases (fid_score, kid_score, etc.)
- Remove test_golden_values.py (fragile, superseded by integration tests)

## [0.1.14]

### Added

- **audio_estoi**: ESTOI speech intelligibility (full-reference, pystoi)
- **audio_mcd**: Mel Cepstral Distortion for TTS/voice conversion (librosa)
- **audio_si_sdr**: Scale-Invariant Signal-to-Distortion Ratio (numpy, no ML deps)
- **audio_lpdist**: Log-Power Spectral Distance (librosa)
- **audio_utmos**: UTMOS no-reference MOS prediction (SpeechMOS)

## [0.1.13]

### Fixed

- **temporal_flickering**: RAFT padding fix — pad frames to multiple of 8 before inference, crop results back. Fixes crash on 1080p video (540px height not divisible by 8)
- **ocr_fidelity**: added CER (Character Error Rate) and WER (Word Error Rate) alongside NED

## [0.1.10]

### Added

- **dover**: ONNX backend (tier 2) with configurable `preferred_backend` ("native" / "onnx" / "pyiqa")
- **action_recognition**: `matching_mode` config ("weighted" top-K or "top1" direct similarity); open_clip as preferred CLIP backend
- **motion_smoothness**: bundled RIFE HD v3 (vendored in `third_party/rife/`) with auto-download from HuggingFace and padding fix for non-32-aligned resolutions

### Fixed

- **clip_temporal**: `face_consistency` changed from first-frame comparison to rolling window (consecutive pairs), matching VBench methodology
- **motion_amplitude**: added `scoring_mode` config ("binary" / "continuous") for smooth 0-100 scoring
- **dover**: fixed aesthetic/technical output order in `DOVERModel.forward()` (dict key iteration)
- **dover**: ConvNeXt backbone `pretrained=False` to match original DOVER training procedure

## [0.1.8]

### Fixed

- **dover**, **fastvqa**: third-party model source code was excluded from package builds by overly broad `.gitignore` rule
- **i2v_similarity**: replaced `torch.hub.load` with `timm.create_model()` for DINOv2 — eliminates network requests when local weights are available
- **i2v_similarity**: removed `os.environ["TORCH_HOME"]` side effect that broke DOVER weight resolution on pipeline re-initialization
- `download_model_file()`: added socket timeout (300s) to prevent indefinite hangs on restricted networks

### Changed

- **dover**, **i2v_similarity**, **aesthetic_scoring**, **fast_vqa**: model download URLs migrated to [HuggingFace Hub](https://huggingface.co/AkaneTendo25/ayase-runtime-assets) for reliable access; original URLs preserved in source comments

## [0.1.4]

### Fixed

- Pipeline `_mounted` guard: modules with missing dependencies now stay unmounted and are skipped during processing
- 8 modules had broken ML dispatch: loaded real models in `setup()` but never invoked them in `process()` — fixed for **kvq**, **rqvqa**, **p1203**, **t2v_score**, **st_lpips**, **psnr_hvs**, **hdr_sdr_vqa**, **dynamics_controllability**
- **temporal_flickering**: added `max_frames` config (default 300) to prevent OOM on long videos
- **fvd**: fixed docstring/variable naming to match actual R3D-18 backbone

### Changed

- `QualityMetrics` now uses `extra="forbid"` — typo'd field names raise `ValidationError`
- `pyiqa` minimum version bumped to `>=0.1.13`

## [0.1.0] - 2024-12-01

Initial release.

- Modular pipeline architecture with 235 modules across 198 files
- CLI (`ayase scan/run/filter/stats/tui/modules/config`)
- TUI built with Textual (6 screens)
- Profile system (JSON/TOML) for configurable module sets
- `AyaseConfig` via pydantic-settings (TOML + env vars)
- Export: JSON, CSV, HTML, Markdown + state save/resume
- `QualityMetrics` data model with ~175 metric fields in 18 groups
- Plugin auto-discovery from configurable directories
- 15 optional dependency groups for selective installation
- Python 3.9–3.12, MIT license
