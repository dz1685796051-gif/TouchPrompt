# TouchPrompt

**Sparse Unlabelled 3D Contact Guidance for Frozen Monocular Human Body Models Under Severe Occlusion** · Research code and derived development diagnostics.

The adapter conditions a frozen SAM 3D Body estimate on an unordered set of sparse metric measurements. With no valid event it returns the original cached RGB estimate. No pretrained weights, dataset samples, real recordings, calibrated robot model, paper artwork or private experiment manifests are distributed. The example with random weights tests interfaces, **not** reconstruction accuracy.

## V2.3: sample-specific probe information

[Chinese report](sprints/probe_v2_3/results/report_zh.md) · [Experiment code](sprints/probe_v2_3/scripts) · [Matched long-training results](sprints/probe_v2_3/results/long_matched_results.csv) · [Mesh comparisons](sprints/probe_v2_3/results/qualitative_comparison.png)

**Development decision: GO for knees only; NO-GO for elbows.** At ten attempted probes, correct rather than paired-swapped observations reduced hidden knee PVE by **32.76 mm** (identity-paired 95% interval 27.74–37.91) with 6000-step K2. Correct knee PVE was **173.93 mm**, 31.91 mm lower than an equally trained RGB-only K1. The elbow swap advantage was **4.06 mm**, below the 10 mm target. The separate frozen-prior residual series did not meet the targets for either family. No official test or physical validation is claimed.

For authorized local use, retain the V2.1/V2.2 environment and inputs described below (including `SPRINT21_OUTPUT`, `SPRINT22_OUTPUT`, and their historical checkpoints). Set `SPRINT23_OUTPUT` to a fresh external directory separate from both. From `sprints/probe_v2_3/scripts`, the diagnostic stages are `prepare23.py`, `probe23.py`, `convergence.py`, `score23.py cross`, `score23.py conv`, `score23.py controls` and `analysis23.py phase1`. For the residual series run `residual23.py pilot`, `score23.py pilot`, `analysis23.py select`, `residual23.py replicate`, `score23.py replicate` and `analysis23.py final`. `long23.py` and `finish23.py` produce the selected long-training comparison and final decision. The repository distributes derived results, not private inputs, weights or caches.

## V2.2: conditional kinematic chain recovery

[Chinese conclusions](sprints/probe_v2_2/results/report_zh.md) · [Code](sprints/probe_v2_2/scripts) · [Derived tables and three-view mesh comparisons](sprints/probe_v2_2/results)

On the upgraded A1/A2 development benchmark, K2 reached **190.19 mm** hidden root-relative PVE, versus **192.41 mm** for the matched RGB-only K1. Correct rather than paired-swapped probes improved K2 by only **0.19 mm** (identity-paired 95% interval 0.12–0.26). The larger absolute gain over a shared upstream bias is not evidence that probes uniquely recovered the hidden posture. The earlier compatibility benchmark is scored separately.

For an authorized rerun, export `SPRINT_MANIFEST` (original development cache manifest), `SPRINT_MHR_MODEL`, `SPRINT_BASE_NPZ` and `SPRINT22_OUTPUT` (a fresh external directory). From `sprints/probe_v2_2/scripts`, run `generate22.py`, `train22.py pilot`, `eval22.py geom`, `eval22.py pilot`, `report22.py pilot`, `train22.py replicate`, `eval22.py replicate`, then `report22.py final` using the V2 CUDA environment. Only source and de-identified derived outputs are distributed.

## V2.1: decoder recovery and paired learning

[Chinese conclusions](sprints/probe_v2_1/results/report_zh.md) · [Oracle and saturation findings](sprints/probe_v2_1/results/phase12_zh.md) · [All experiment code](sprints/probe_v2_1/scripts) · [Derived results](sprints/probe_v2_1/results)

On the same 20 development identities, with three command sets per policy, the upstream-corrected angle-supervised model (M1) reached **311.53 mm** hidden root-relative PVE, versus **411.73 mm** for the original V2. Adding paired geometry supervision (M2) increased the correct-versus-swapped gap by **3.06 mm**, but did not improve correct-input PVE (M2 − M1: **+0.66 mm**, paired 95% interval −0.11 to +1.41). M1 is the recommended minimal development model; no physical or reserved-identity evaluation is implied.

For a private rerun on authorized inputs, export `SPRINT_MANIFEST` (the V2 generated cache manifest), `SPRINT_BASE_NPZ` (generator base with `pose,rot,cam`), `SPRINT_MHR_MODEL`, `SPRINT_V2_WEIGHTS` (original full V2 checkpoints), and `SPRINT21_OUTPUT` (new external directory). Use the original 100/20 development-only protocol and matching integer group keys for a historical comparison. Run the scripts in this order: `oracles.py`, `milestone.py`, `paired.py pilot`, `eval21.py pilot`, `summarize.py pilot`, `paired.py replicate`, `eval21.py replicate`, `summarize.py final`, `paired.py fixed`, `eval21.py fixed`, `closeout.py`. Use the existing V2 environment with CUDA, SciPy and Matplotlib. `SPRINT_V2_VERIFICATION` is optional for checking separately held old artifacts. The three public oracle/decomposition/gradient tables are grouped summaries, not private per-state inputs. No weights, body meshes or caches are included.

## V2 implementation sprint: paired hidden knees and elbows

[Chinese report](sprints/probe_v2/report_zh.md) · [Data and learnability gate](sprints/probe_v2/report_24h_zh.md) · [Paired group differences](sprints/probe_v2/paired_groups.csv) · [Model and training code](sprints/probe_v2/scripts)

On 20 synthetic development validation identities, correct probes reduced hidden root-relative vertex error by 15.55 mm versus observations swapped within the same pose pair (95% paired interval: 10.69–20.58 mm). Full V2 averaged 409.44 mm absolute error. This is evidence for testing on new simulations and physical measurements, not for deployment. No official test or robot was used.

Run `python -B sprints/probe_v2/scripts/check_tables.py` from the repository root to reproduce the gate and both primary paired comparisons with NumPy alone. Only derived scores are included; this does not regenerate the licensed geometry or rerun the original training.

For training on **your own trusted caches**, set `SPRINT_MANIFEST` to an external JSON list of `{group, split, rgb, data}` records (unique integer group, `train` or `validation`, NPZ paths relative to the manifest). RGB caches need `q[1024], s, p, t0, v`; each data cache needs `pairs, seen` and `p{j}_obs`, `_angle`, `_hidden`, `_v`, `_j` per pair. Observations have shape `[2 states, policies, 12 sets, 10 commands, 10 fields]`; fields are origin XYZ, unit direction XYZ, maximum travel, actual travel (metres), hit and valid. Only the first two policies enter training; pairs 0–3 are knees, 4–7 elbows. Use a new `SPRINT_OUTPUT` outside the checkout. Run `python sprints/probe_v2/scripts/gate.py` first; only if its gate passes, set `SPRINT_MHR_MODEL` to your authorized external MHR TorchScript file and run `python sprints/probe_v2/scripts/local_fit.py` (CUDA). New results depend on your caches. We do not release the original caches, sample commands, checkpoint files or identity mapping.

### Regenerate the pairs and the individual mesh scores

The [pair generator](sprints/probe_v2/scripts/build_pairs.py), [frozen RGB cache builder](sprints/probe_v2/scripts/cache_visual.py), [full evaluator](sprints/probe_v2/scripts/reconstruct.py) and [mesh scorer](sprints/probe_v2/scripts/mesh_metrics.py) are separate from `check_tables.py`. They use the released sprint sampling, decoder and scoring logic with portable file I/O. Run from the repo root (`S=sprints/probe_v2/scripts`). Never load third-party pickle/decoder boundaries; use only local files you generated or trust.

1. **Supply authorized assets.** Create an external source JSON object with `base` (NPZ: standardized `pose,rot,cam,F`), `mapping` (NPZ: dense `mapping` from the SAM body head, first 70 rows operating on concatenated MHR vertices and native joints), and `groups` (list of `{group,split,shape}`, `shape` names an NPZ containing the body shape vector). Paths resolve relative to this JSON. Use integer group keys in both splits: they also seed command draws and determine shuffled donors. Every scored group needs a retained pair, and every retained pair index needs another eligible group in the same split; an invalid panel is rejected, not silently replaced. The original used 100 train and 20 validation groups, four knee and four elbow pairs per group, in a fixed camera. The private shape inputs, group mapping, and model weights are not redistributed. Different inputs are not a replication of the reported numbers.
2. **Generate and cache.** Set `SPRINT_MHR_MODEL` and `SAM_ASSETS` to the authorized MHR file and SAM asset directory. Run `python "$S/build_pairs.py" --sources "$SOURCES" --mhr-model "$SPRINT_MHR_MODEL" --out "$NEW_CACHE"` (Linux, CPU, C++17). The output contains the private paired meshes/observations, per-pair leakage audit and `manifest.json`. Then run `python "$S/cache_visual.py" --manifest "$NEW_CACHE/manifest.json" --sam-assets "$SAM_ASSETS"` (SAM 3D Body installed, CUDA). It caches each distinct full-frame image once and writes replay boundaries for validation. Point `SPRINT_MANIFEST` at that manifest and `SPRINT_OUTPUT` at an external training/output root; export the environment variables. Use the training procedure above or supply separately authorized checkpoints.
3. **Score from meshes, not from tables.** `python "$S/reconstruct.py" --part legacy --out "$NEW_LEGACY"` evaluates RGB, G1 and the original B4. This branch also needs `TOUCHPROMPT_WEIGHTS` (authorized P2 base **and** metric head). `python "$S/reconstruct.py" --part learned --checkpoints "$CKPTS" --gate "$GATE_JSON" --out "$NEW_LEARNED"` evaluates B0–B3 plus both V2 variants if the learnability gate passed. Both commands require CUDA and a **new** output directory. The original full run has 28,800 legacy + 128,000 learned rows. Each row identifies group, pair, state, policy, command-set index, budget, model, conditioning mode and seed. All four modes use the same target mesh; the untouched mask is fixed by the **target's correct hits**, not by hits supplied to a counterfactual model. Timing is not deterministic.
4. **Audit a mesh independently.** `python "$S/check_mesh.py"` checks analytic geometric fixtures without training data, weights or GPU (NumPy, SciPy, C++17). `python "$S/mesh_metrics.py" one_prediction.npz --camera-surface` emits the per-mesh scores. Supply `v,j` (prediction), `vg,jg` (reference), `v0,j0` (RGB), triangle indices `F`, index arrays `hidden,seen,joint_ids`, and `correct_hits[N,3]`; all positions are optical-camera metres. Root-relative errors subtract native joint 1 **separately** from each body; reported distances are mm. An empty untouched region is unavailable, not zero. The optional one-way camera-space distance queries every 32nd predicted vertex against reference **triangles**; the sprint only recorded it for ten correct attempts with the first seed. `python "$S/compare_replay.py" reference.csv replay.csv --expected-rows N` checks every key, count, missing value and geometric metric, excluding only latency. It needs external row-level references, not a published summary table. To inspect a specific row, pass `--audit-key '{"identity":1,"pair":0,"state":0,"policy":"random","n":10,"method":"V2_full","mode":"correct","train_seed":7201}'` to the corresponding reconstruction run (substitute your actual group). It writes that exact prediction and its reference to `one_prediction.npz` in the private output directory. No fixture is emitted by default.

## V2 Task 6: local geometry and contact use

[Chinese report](diagnostics/task6/report_zh.md) · [Paired local-adapter vs. translation-only scores](diagnostics/task6/local_adapter_vs_g1.csv) · [Figure](diagnostics/task6/figures/task6_diagnostics.png)

Across all 105 prepared validation views (30 synthetic identities and 15 real-image tracks with simulated touch), starting the same translation solver from the adapted mesh reduced mean untouched camera-frame surface error by 2.31 mm (95% paired interval for A5−A1: −4.26 to −0.58 mm). The improvement was concentrated in the synthetic domain. Shuffling contacts changed the prediction without establishing a consistent loss of local accuracy. The separate hidden-knee challenge tests simulated observations, not physical transfer. No official test data or large-scale retraining were used.

From the repository root, `python -B diagnostics/task6/scripts/check_tables.py` recomputes key comparisons using NumPy and the released tables alone. These tables do not reproduce model inference or licensed geometry generation.

## V2 Tasks 3–5: geometry and hybrid architecture selection

See the [Chinese report](diagnostics/task3_5/report_zh.md) and [paired results](diagnostics/task3_5/local_adapter_contribution.csv). On 14 development groups, changing only the rigid solver's starting mesh reduced mean untouched camera-frame surface error by 5.64 mm (paired 95% interval: 0.96 to 10.77 mm improvement). The corresponding intervals for translation-only and B4 refinement crossed zero. The shuffled-event controls did not establish a benefit from sample-specific contact geometry. No official test set or retraining was used.

Run `python -B diagnostics/task3_5/scripts/check_tables.py` (NumPy only) to reproduce the headline paired intervals and check the released grids. The directory also includes the geometry fitting implementation, derived per-group scores, counterfactuals, runtime measurements and two exploratory mannequin rounds. Re-running inference, scoring against reference surfaces or timing the models requires external assets that are not redistributed. Case labels are local to each task release.

## V2: measured attention and variance sensitivity

`diagnostics/task2/report_zh.md` contains the Chinese scientific report. The accompanying CSVs, full synthetic-case Jacobians and figure are derived outputs, not raw observations. At ten contacts, changing only variance from 1× to 40× worsened untouched Cam-P2S in all ten development groups (five synthetic identities and five 3DPW tracks with simulated touch). This does not establish sensor calibration or physical transfer.

From the repository root, `TASK2_OUT=../task2-check python -B diagnostics/task2/scripts/summarize_task2.py` validates the published tables and recomputes the summary and plot using NumPy and Matplotlib. No model or dataset is needed for this step.

For the model experiments, install the external dependencies below, set `TOUCHPROMPT_WEIGHTS`, `SAM_ASSETS`, `TASK2_OUT` (outside this repo), and `TASK2_MANIFEST` (trusted external JSON). Run `diagnostics/task2/scripts/attention_quality.py` or `diagnostics/task2/scripts/variance_intervention.py` with Python; variance replay uses CUDA. The manifest's `cases` array lists development views with `split` (`train`/`validation`), `domain` (`synthetic`/`real`), `key`, `group`, `view`, `path` (cache NPZ), `actual_n` and `sha256`. Mark the ten full-frame validation views with `selected: true` and supply `image`; put the synthetic Jacobian case first among selected views. Paths resolve relative to the manifest. Replay additionally needs `v0,cam_t0,K,p2_v,p2_q,p2_raw,ev,F,G,gt,mask,gtmask` in each selected cache. Quality reconstruction additionally takes `stage1_root` (historical `protocol.json`, training `data/Mxxx/<scene>/sensor.npz`, `results/training_curves.csv` and selected epoch in `results/test_lock.json`) and `mannequin_events` (local event mapping under `events`, with `round`, `confidence` and `variance_m2`). The original inputs and private manifests are not distributed.

## Start without models or data

Linux, Python 3.10+, PyTorch, NumPy and a C++17 compiler are required. Install the PyTorch build appropriate for your system and the core requirements in `requirements.txt`. From the repository root:

```sh
python -B scripts/smoke_test.py
python -B -m touchprompt.simulation --output ../synthetic_touch.npz
```

The first command checks the 515,843 local-adapter and 202,115 metric-head parameters, zero-prompt identity, valid-event forward, geometric gradients, same-pixel ray construction and two dataset averaging rules. The second generates a procedural proxy surface and simulated contacts. It is **not** a replacement for the paper's licensed human model or its 80-case benchmark.

## Components

| Task | Entry point |
| --- | --- |
| Event encoding, decoder replay, 12 rank-four LoRA projections and separate metric translation | `touchprompt/geometry.py`, `model.py`, `bridge.py` |
| RGB inference with an authorized estimator | `scripts/bridge_example.py --help` |
| Two-stage P2 training from precomputed development caches | `python -m touchprompt.train --help` |
| Simulated first intersections, shared calibration noise, position noise and gross outliers | `touchprompt/simulation.py` |
| 3DPW / PROX per-frame metrics, XYZ-only MAP and optional PROX depth ICP | `scripts/eval_3dpw.py`, `scripts/eval_prox.py` |
| Offline manual-touch event construction and pose/translation decomposition | `touchprompt/hardware.py`, `touchprompt/xleo.py` |
| Budget curves from the evaluator CSV | `scripts/plot_results.py --help` |

The 15 inputs are normalized crop UV (2), visibility in the visual-prior depth buffer (1), measured minus planned XYZ (3), repeated axial residual (1), unit approach direction (3), confidence (1), axiswise variances in m² (3), and slot validity (1). Positions are in optical-camera metres. Visibility is not the padding mask. For an unplanned real press, the same-pixel plan is retrospective: it is the first prior-mesh hit on the camera ray through the nominal fingertip. A prior normal is a proxy, not measured hand motion. The hardware module neither drives a robot nor supplies a through-cover reference surface.

## Training data interface

Only trusted local files are supported. A manifest is a JSON list of records with `split` (`train` or `val`), `domain` (`synthetic` or `real`), `group` (identity or person track) and `path` relative to that manifest. Separate groups across splits. Supply only training/validation records, never the test set. Commands below write to new external paths.

- **Stage 1**: `python -m touchprompt.train 1 --manifest "$STAGE1_MANIFEST" --sam-assets "$SAM_ASSETS" --out "$BASE" --device cuda`. Each case directory contains `features.pt` (tensor-only cache from `bridge.cache_rgb`, including `q,rawparams,features,condition,boundary,batch,output`), `sensor.npz` (`events,points,planned,direction,K,affine`) and `eval_only.npz` (`v,F,untouched`). Training uses matching mesh topology, true camera-frame reference vertices and perturbed contacts. References are used by the loss and are never passed to the adapter. The nominal synthetic historical setup used the full pre-occlusion silhouette crop and included the visible foreground mask.
- **Stage 2**: `python -m touchprompt.train 2 --manifest "$STAGE2_MANIFEST" --base "$BASE" --out "$HEAD"`. Each case path is a local `.npz` with `p2_q[1024], p2_raw[519], p2_v[V,3], ev[N,15], y[N,3], F, gt, G, mask, gtmask`. Generate queries with `bridge.metric_inputs`. `p2_v` is the pose-only mesh in camera space, i.e. conditioned local vertices plus the **original** RGB translation, not the original unconditioned mesh. Obtain it with a new zero-initialized metric head on your frozen stage-one base. Rebuild these caches when the base, crop or events change. `mask` and `gtmask` are fixed on the initial and reference surfaces respectively, more than 50 mm from every clean hit. Sampling mixes the two domains 1:1. Validation averages within groups and then weights domains equally.
- These are portable training loops, not the historical workstation's data compiler or sealed run archive. No split files or supervised caches are included. Newly trained weights are your own artifacts, not the digest-pinned published-experiment model. Restore a locally trained base with `TouchAdapter('P2-Hybrid').load_state_dict(...)`; to restore its metric head, construct `MetricAdapter(base)`, verify the saved base digest and load its head keys over the base's state dict. Do not replace a missing published checkpoint with random parameters and report accuracy.

## Evaluation with external assets

Obtain [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [DINOv3](https://github.com/facebookresearch/dinov3) and [MHR](https://github.com/facebookresearch/MHR) under their respective terms. The upstream loader expects `model_config.yaml`, `model.ckpt`, `assets/mhr_model.pt` and a local `dinov3/` checkout under `--sam-assets`. Obtain [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/), [SMPL](https://smpl.is.tue.mpg.de/) and [PROX](https://prox.is.tue.mpg.de/) independently if needed. Install optional reader dependencies as listed in `requirements.txt`.

If separately authorized to use the original adapter checkpoints, set `TOUCHPROMPT_WEIGHTS` to their **external** directory. Loading `P2-Hybrid-Metric` checks the base and metric files against pinned SHA-256 digests. P1 additionally needs its matching base supplied via `--p1-base`. This repository offers no download mechanism. Use these inputs only from trusted sources.

```sh
python -B scripts/eval_3dpw.py --sam-assets "$SAM_ASSETS" --root "$PW_ROOT" --smpl-dir "$SMPL_DIR" --mapping-dir "$MAPPING_DIR" --limit 1 --output ../pw.csv
python -B scripts/eval_prox.py --sam-assets "$SAM_ASSETS" --root "$PROX_ROOT" --limit 1 --output ../prox.csv
python -B scripts/plot_results.py ../prox.csv ../prox.pdf --dataset PROX
```

The evaluation defaults are discovery runs, **not** the publication cohorts. Pass your own ordered `--cases` manifest to fix the cohort and per-index seeds. Both benchmarks use real images but **simulated** contacts; true sensor observations are a separate experiment. Keep requested budgets and contact shortfalls. Use equal frame weights on 3DPW and equal sequence weights on PROX; multiple PROX sequences do not establish cross-subject generalization. Camera-frame untouched surface error is not aligned joint error. The full benchmark, robot acquisition, camera/robot calibration and exact qualitative paper figures are not reproduced by the asset-free smoke test.

## License

`LICENSE` covers contributors' original code only. Retain `licenses/SAM-LICENSE` where applicable. SAM materials and derivatives, body models, datasets and robot assets keep their owners' conditions; no open-source license here grants access to them. Cite the upstream methods and datasets when used. `CITATION.cff` is a software citation, not a publication claim.
