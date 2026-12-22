# TouchPrompt

**Sparse Unlabelled 3D Contact Guidance for Frozen Monocular Human Body Models Under Severe Occlusion** · Research code and derived development diagnostics.

The adapter conditions a frozen SAM 3D Body estimate on an unordered set of sparse metric measurements. With no valid event it returns the original cached RGB estimate. No pretrained weights, dataset samples, real recordings, calibrated robot model, paper artwork or private experiment manifests are distributed. The example with random weights tests interfaces, **not** reconstruction accuracy.

## V2 implementation sprint: paired hidden knees and elbows

[Chinese report](sprints/probe_v2/report_zh.md) · [Data and learnability gate](sprints/probe_v2/report_24h_zh.md) · [Paired group differences](sprints/probe_v2/paired_groups.csv) · [Model and training code](sprints/probe_v2/scripts)

On 20 synthetic development validation identities, correct probes reduced hidden root-relative vertex error by 15.55 mm versus observations swapped within the same pose pair (95% paired interval: 10.69–20.58 mm). Full V2 averaged 409.44 mm absolute error. This is evidence for testing on new simulations and physical measurements, not for deployment. No official test or robot was used.

Run `python -B sprints/probe_v2/scripts/check_tables.py` from the repository root to reproduce the gate and both primary paired comparisons with NumPy alone. Only derived scores are included; this does not regenerate the licensed geometry or rerun the original training.

For training on **your own trusted caches**, set `SPRINT_MANIFEST` to an external JSON list of `{group, split, rgb, data}` records (unique integer group, `train` or `validation`, NPZ paths relative to the manifest). RGB caches need `q[1024], s, p, t0, v`; each data cache needs `pairs, seen` and `p{j}_obs`, `_angle`, `_hidden`, `_v`, `_j` per pair. Observations have shape `[2 states, policies, 12 sets, 10 commands, 10 fields]`; fields are origin XYZ, unit direction XYZ, maximum travel, actual travel (metres), hit and valid. Only the first two policies enter training; pairs 0–3 are knees, 4–7 elbows. Use a new `SPRINT_OUTPUT` outside the checkout. Run `python sprints/probe_v2/scripts/gate.py` first; only if its gate passes, set `SPRINT_MHR_MODEL` to your authorized external MHR TorchScript file and run `python sprints/probe_v2/scripts/local_fit.py` (CUDA). New results depend on your caches. We do not release the original caches, sample commands, checkpoint files or identity mapping.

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
