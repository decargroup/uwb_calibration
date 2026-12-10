---
venue: ICRA
year: 2023
repo: decargroup__uwb_calibration
url: https://github.com/decargroup/uwb_calibration
commit: 21a2578
paper: Calibration and Uncertainty Characterization for Ultra-Wideband Two-Way-Ranging Measurements
languages: Python
ros: none (rosbags read with bagpy, no ROS install)
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py, docker/fetch_miluv_uwb_calib.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: downloaded MILUV uwb_calib.zip members bias_calibration_tags0/1 (6 rosbags, 7.4 GB, fetched by HTTP range from the 13 GB figshare+ zip) + authors' uwb_calib_results.pickle
demo: pyuwbcalib antenna-delay (L2/Huber/Cauchy) + power-correlated bias/std calibration on 2 MILUV sessions, check vs authors' released results, cross-session test, chi2 test and paper-style EKF
run_command: docker build -t osrr/decargroup__uwb_calibration:demo . && docker run --rm -u $(id -u):$(id -g) -v $DATA:/data osrr/decargroup__uwb_calibration:demo python3 /opt/demo/fetch_miluv_uwb_calib.py /data bias_calibration_tags0 bias_calibration_tags1 && docker run --rm --name osrr_uwbcalib -u $(id -u):$(id -g) -v $DATA:/data osrr/decargroup__uwb_calibration:demo
result: success
result_detail: "MILUV tags0->tags1: bias mean 12.45->6.40 (delays)->3.53 cm, std 19.29->18.05 cm (paper 11.11->5.91, 18.95->17.82); Huber delays/splines match authors' pickles to 0.000 ns; EKF RMSE -56%/-49% (paper -38%/-46%); RESULT: PASS"
fixes: pymlg needs build-essential (pybind11 C++ ext); pin pandas<2.2 (fillna(method=)); MILUV passive-listening field map (fpp1..fpp2_n) instead of repo's pr1..pr2_n; container run as host user (bagpy writes CSV next to bags); partial zip download via parallel HTTP ranges (figshare presigned URLs expire in 10 s, 13 GB archive); own EKF since repo's position_estimator is deprecated API
image_size: 898 MB
build_minutes: 4
work_minutes: 65
date: "2026-12-06"
---

## Summary

`pyuwbcalib` (the paper's library) was containerized on `python:3.10-slim` (CPU only, no ROS) and run on the authors' public UWB calibration data. The paper's own 2022 bags (`datasets/2022_09_01_tag7/...`) are not public and neither the README nor the paper links a dataset; the authors' later public **MILUV** dataset (figshare+, DOI 10.25452/figshare.plus.28386041, CC BY 4.0, no account) contains `uwb_calib.zip` with exactly the paper's set-up (3 Uvify IFO-S quadcopters x 2 DW1000 tags, same moment arms, DS-TWR, mocap ground truth, ~5 min flights). Two sessions (`bias_calibration_tags0`, `bias_calibration_tags1`) were used: train on tags0, test on tags1 (the paper trained on one 4-min flight and tested on two 1-min flights).

The repository's calibration reproduces the authors' released calibration results **exactly** (Huber loss, as in MILUV's calibration script: delays 0.000 ns and splines 0.00 cm difference), and the paper's qualitative and quantitative claims hold on this data: mean bias roughly halved by antenna-delay calibration and further reduced by the power model, std reduced ~6 %, Cauchy loss puts the mode of the bias near 0 while L2 does not, ~94-95 % chi2 inliers with the power-calibrated variance, and a 49-56 % EKF RMSE reduction. One difference: in my EKF, using the calibrated variance did not beat the calibrated measurements with a hand-tuned fixed variance (49 % vs 56 %), whereas the paper reports 46 % vs 38 %.

## Repository

- `pyuwbcalib/` (machine.py, postprocess.py, uwbcalibrate.py, utils.py), `scripts/` (extract_data, calibration, apply_calibration, calibration_w_anchors with hard-coded author paths), `config/*.config` (2 sample configs are empty), `deprecated/` (old API, includes the original position estimator), Sphinx docs skeleton. No tests, no Dockerfile, no data.
- Deps: bagpy, pymlg (git, pybind11 C++), numpy/pandas/scipy/matplotlib/seaborn. Last commit 2024-03-14.

## Steps

1. Read README/paper (arXiv 2210.05888). No dataset link in either; found MILUV (same group, same robots) on figshare+ via the MILUV devkit (`miluv/paper/calibrate_uwb.py` calls pyuwbcalib on `data/bias_calibration_{anchors,tags}{0,1}`). figshare API listing: `uwb_calib.zip` 13.1 GB.
2. `remotezip -l` listed the zip: each session = 3 bags of ~1.1-1.3 GB (they include camera images) + `uwb_calib_results.pickle` (authors' results). Sequential remotezip extraction ran at ~1 MB/s and the presigned S3 URL expires after 10 s, so I wrote a range fetcher: read local headers, download deflated members in 32 MB chunks with 16 parallel requests (each re-resolving the figshare redirect), stream-inflate, CRC check (`docker/fetch_miluv_uwb_calib.py`). 6 bags (7.4 GB) in ~40 min on the shared Wi-Fi link (4-7 MB/s), all CRC OK.
3. Dockerfile: first build failed in `pip install pymlg`: `RuntimeError: Unsupported compiler -- at least C++11 support is needed!` -> added `build-essential`. Pinned numpy 1.26.4, pandas 2.1.4 (repo uses `fillna(method="bfill")`), scipy 1.11.4, matplotlib 3.8.4, seaborn 0.13.2, bagpy 0.5.
4. Checked bag topics with bagpy: `/ifo00N/uwb/range` (uwb_ros/RangeStamped), `/ifo00N/uwb/passive`, `/ifo00N/vrpn_client_node/ifo00N/pose` - match the repo's MILUV config. The passive message has `fpp1, fpp2, fpp3, fpp1_n, fpp2_n` not `pr1...` so the repo's `LISTENING_MESSAGE` map would KeyError in `rename_fields`; used the MILUV devkit mapping (`fpp1: pr1`, ...). `PostProcess` always matches passive rows, so passive listening must stay on.
5. bagpy writes CSVs next to the bags -> data mount writable; container run with `-u $(id -u):$(id -g)` (first test created root-owned folders), `MPLCONFIGDIR=/tmp`.
6. `docker/run_demo.py`: builds the config, `RosMachine` x3 + `PostProcess` (cached pickle), `UwbCalibrate(rm_static=True)` with L2 (baseline in the paper's Fig. 3), Huber (authors' MILUV script) and Cauchy (paper) losses, `fit_power_model`, comparison with the authors' pickles, session-to-session delay repeatability, `ApplyCalibration` of tags0 results on tags1, chi2 95 % test with the std spline (paper Sec. V-A), and an EKF re-implementing the paper's Sec. V-B (one robot's position, attitude known, mocap velocity input, neighbours known, scalar range updates with 95 % NIS gate; raw/calibrated with the best fixed sigma from {5,10,20,30,50} cm as in the paper's "experimentally chosen" fixed variance, and calibrated with sigma = std_spl(lifted FPP); RMSE averaged over 5 random 0.3 m initial errors). The repo's `deprecated/position_estimator.py` uses a removed API, so it was not runnable. First EKF version (pandas iterrows + per-row pymlg) was too slow; vectorized precomputation (quaternion->DCM checked against `pymlg.SO3.from_quat`).
7. Full run: 83 s wall (host load average 4.9 at start; other replications running).

## Result

```
[demo]   read ifo001: 8791 TWR msgs, 30784 mocap poses (5 s)  ...  PostProcess done: 26471 range measurements, 24 pairs (43 s)
=== session bias_calibration_tags0 (training) ===
  raw bias                     : mean  12.36 cm  std  20.11 cm  median   7.86 cm  (n=21049)
  L2     antenna-delay calib : mean  -0.00 cm  std  19.62 cm  median  -4.55 cm
  L2     + power calib       : mean   3.47 cm  std  18.64 cm  median  -0.84 cm
  Huber  antenna-delay calib : mean   4.55 cm  std  19.64 cm  median  -0.06 cm
  Huber  + power calib       : mean   3.50 cm  std  18.65 cm  median  -0.89 cm
  Cauchy antenna-delay calib : mean   6.32 cm  std  19.65 cm  median   1.68 cm
  Cauchy + power calib       : mean   3.51 cm  std  18.67 cm  median  -0.90 cm
  mode of delay-calibrated bias (L2): -9.5 cm / (Cauchy): -2.5 cm
  std  spline  [cm] @ lifted FPP 0.05:19.5 0.29:20.1 0.53:21.2 0.78:19.9 1.02:15.6 1.26:9.9 1.50:7.1
  |ours(L2) - authors'| delays: max 0.215 ns ; |ours(Huber) - authors'| delays: max 0.000 ns ; |ours(Cauchy) - authors'| 0.079 ns
  |ours(Huber) - authors'| bias spline max 0.00 cm, std spline max 0.00 cm
=== session bias_calibration_tags1: same pattern (raw 12.45/19.29 cm -> Cauchy full 3.22/18.04 cm), Huber = authors' pickle to 0.000 ns
=== delay repeatability tags0 vs tags1: max |diff| 0.096 ns, mean |diff| 0.028 ns (paper: within 0.03 ns, sessions 1 month apart)
=== test: apply tags0 calibration (Cauchy) to tags1 ===
  raw                 : mean  12.45 cm  std  19.29 cm  median   8.16 cm  (n=21828)
  antenna-delay calib : mean   6.40 cm  std  19.02 cm  median   2.01 cm
  fully calibrated    : mean   3.53 cm  std  18.05 cm  median  -0.78 cm
  mean |bias| reduction: delay-only 49%, full 72%; std change full -6% (paper test data: mean 11.11 -> 5.91 cm, std 18.95 -> 17.82 cm)
  chi2 95% test with power-calibrated std: inliers 94.42% (ideal 95%), inlier bias mean 0.44 cm std 11.09 cm
  max per-pair inlier |mean| 3.41 cm, max std 11.77 cm (paper: ~4 cm and ~8 cm)
=== downstream EKF on tags1 (paper Sec. V-B, Table I) ===
  robot ifo001: RMSE raw 0.4907 m (best fixed sigma 0.1), calibrated 0.2199 m (sigma 0.1), calibrated w/ variance 0.2704 m
  robot ifo002: RMSE raw 0.2878 m (best fixed sigma 0.1), calibrated 0.1479 m (sigma 0.5), calibrated w/ variance 0.1617 m
  robot ifo003: RMSE raw 0.4142 m (best fixed sigma 0.05), calibrated 0.1429 m (sigma 0.3), calibrated w/ variance 0.1683 m
  average RMSE reduction vs raw: calibrated 56%, calibrated w/ variance 49% (paper: 38% and 46%)
[demo] check OK  (6 checks)
[demo] RESULT: PASS
real 1m22.9s   (host load average 4.87)
```

Comparison with the paper:

| quantity | paper (2022 data, test) | this run (MILUV, train tags0 -> test tags1) |
|---|---|---|
| raw bias mean / std | 11.11 / 18.95 cm | 12.45 / 19.29 cm |
| mean after antenna delays | -36 % | -49 % (6.40 cm) |
| mean fully calibrated | 5.91 cm (-47 %) | 3.53 cm (-72 %) |
| std fully calibrated | 17.82 cm (-6 %) | 18.05 cm (-6 %) |
| std vs FPP | ~17 cm mid FPP, ~2.5 cm at high FPP | ~21 cm mid FPP, ~6-7 cm at lifted FPP 1.5 |
| chi2 inliers per pair | 92.5-94.8 % shown | 91.1-98.3 % (94.4 % overall) |
| inlier mean / std (worst pair) | ~4 cm / ~8 cm | 3.4 cm / 11.8 cm |
| delay repeatability | < 0.03 ns | mean 0.028 ns, max 0.096 ns |
| EKF RMSE reduction: calibrated / + variance | 38 % / 46 % | 56 % / 49 % |

Figures (bias histograms per loss, bias/std splines) in `$DATA/demo_output/*.png`.

## How to reproduce

```bash
git clone https://github.com/decargroup/uwb_calibration.git
cd uwb_calibration
docker build --progress=plain -t osrr/decargroup__uwb_calibration:demo .
DATA=/path/to/data   # writable; ~7.4 GB
docker run --rm -u $(id -u):$(id -g) -v $DATA:/data osrr/decargroup__uwb_calibration:demo \
  python3 /opt/demo/fetch_miluv_uwb_calib.py /data bias_calibration_tags0 bias_calibration_tags1   # ~7 GB
docker run --rm --name osrr_uwbcalib -u $(id -u):$(id -g) -v $DATA:/data osrr/decargroup__uwb_calibration:demo
# other train/test pair: ... python3 /opt/demo/run_demo.py /data <train_session> <test_session>
```

## Limitations / notes

- Not the paper's data: the 2022 training/testing bags are unpublished; MILUV (Jan 2024, same lab, robots and tag moment arms, different tag IDs and firmware era) is used instead, so numbers are comparable in kind, not identical. The two MILUV sessions were recorded 5 minutes apart (paper's repeatability test: one month apart).
- The test session is a second calibration flight, not a separate random-flight test like the paper's 1-min tests.
- Sample size exceeds the brief's < 2 GB guideline: the smallest public unit containing the UWB calibration data is a 3-bag session (~3.7 GB, mostly camera images); only the needed zip members are downloaded, not the 13 GB archive.
- The EKF is my re-implementation of the paper's Sec. V-B description (the repo has no current EKF); process noise, NIS gate (95 %), fixed-sigma grid and std floor (2 cm) are my choices. With these, the variance model is better than raw but slightly worse than calibrated + best tuned fixed sigma, i.e. the paper's extra 8 % from variance calibration was not reproduced.
- The authors' own MILUV results use Huber loss; the paper uses Cauchy. Both are reported; the L2 baseline gives zero mean but a -9.5 cm mode (the paper's Fig. 3 point).
- `scripts/*.py` use `matplotlib.use('Qt5Agg')` / hard-coded paths; not used directly, the demo calls the same library functions headless.
- CPU only (GPU not needed). Passive-listening matching in `PostProcess` is O(n^2) but took < 30 s per session here.
