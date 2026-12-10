"""Headless replication demo for pyuwbcalib (Shalaby et al., ICRA 2023).

usage: run_demo.py DATA_ROOT [TRAIN_SESSION] [TEST_SESSION]

DATA_ROOT/uwb_calib/<session>/ifo00{1,2,3}_bag_*.bag  (MILUV uwb_calib.zip layout,
fetched with fetch_miluv_uwb_calib.py). Defaults: train = bias_calibration_tags0,
test = bias_calibration_tags1 (skipped if absent).

Steps (all with the repository's own classes):
 1. RosMachine x3 + PostProcess  (cached as <session>/pyuwbcalib_data.pickle)
 2. UwbCalibrate(rm_static=True): antenna delays with L2 loss (baseline) and Cauchy loss
    (paper), then power-correlated bias/std splines (fit_power_model)
 3. Compare delays with the authors' released uwb_calib_results.pickle and between
    the two sessions (paper: "same result within 0.03 ns")
 4. Apply the training calibration to the test session (ApplyCalibration), report
    bias mean/std reduction and the chi-square (95%) inlier test of Sec. V-A
 5. Downstream: the paper's Sec. V-B EKF (position of one robot, known attitude,
    mocap velocity, neighbours known, NIS gating) on the test session for each of the
    3 robots: raw + fixed R / calibrated + fixed R / calibrated + power-based R.
Ends with "[demo] RESULT: PASS|FAIL".
"""
import glob, os, sys, pickle, time, configparser
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyuwbcalib.machine import RosMachine
from pyuwbcalib.postprocess import PostProcess
from pyuwbcalib.uwbcalibrate import UwbCalibrate, ApplyCalibration
from pyuwbcalib.utils import save, load
from pymlg import SO3

C_LIGHT = 299702547.0

CONFIG_TEMPLATE = """
[PARAMS]
max_ts_value = 2**32
ts_to_ns = 1e9 * (1.0 / 499.2e6 / 128.0)
ds_twr = True
passive_listening = True
fpp_exists = True
rxp_exists = False
std_exists = False

[POSE_PATH]
    directory: {directory}/
    0: {b0}
    1: {b1}
    2: {b2}

[UWB_PATH]
    directory: ${{POSE_PATH:directory}}
    0: ${{POSE_PATH:0}}
    1: ${{POSE_PATH:1}}
    2: ${{POSE_PATH:2}}

[MACHINES]
    0: ifo001
    1: ifo002
    2: ifo003

[TAGS]
    0: [10,11]
    1: [20,21]
    2: [30,31]

[MOMENT_ARMS]
    10: [0.13189,-0.17245,-0.05249]
    11: [-0.17542,0.15712,-0.05307]
    20: [0.16544,-0.15085,-0.03456]
    21: [-0.15467,0.16972,-0.01680]
    30: [0.16685,-0.18113,-0.05576]
    31: [-0.13485,0.15468,-0.05164]

[POSE_TOPIC]
    0: /${{MACHINES:0}}/vrpn_client_node/${{MACHINES:0}}/pose
    1: /${{MACHINES:1}}/vrpn_client_node/${{MACHINES:1}}/pose
    2: /${{MACHINES:2}}/vrpn_client_node/${{MACHINES:2}}/pose

[UWB_TOPIC]
    0: /${{MACHINES:0}}/uwb/range
    1: /${{MACHINES:1}}/uwb/range
    2: /${{MACHINES:2}}/uwb/range

[LISTENING_TOPIC]
    0: /${{MACHINES:0}}/uwb/passive
    1: /${{MACHINES:1}}/uwb/passive
    2: /${{MACHINES:2}}/uwb/passive

[UWB_MESSAGE]
    from_id: from_id
    to_id: to_id
    tx1: tx1
    rx1: rx1
    tx2: tx2
    rx2: rx2
    tx3: tx3
    rx3: rx3
    fpp1: fpp1
    fpp2: fpp2

[LISTENING_MESSAGE]
    my_id: my_id
    from_id: from_id
    to_id: to_id
    covariance: covariance
    rx1: rx1
    rx2: rx2
    rx3: rx3
    tx1_n: tx1_n
    rx1_n: rx1_n
    tx2_n: tx2_n
    rx2_n: rx2_n
    tx3_n: tx3_n
    rx3_n: rx3_n
    fpp1: pr1
    fpp2: pr2
    fpp3: pr3
    fpp1_n: pr1_n
    fpp2_n: pr2_n
"""

TAGS = {"ifo001": [10, 11], "ifo002": [20, 21], "ifo003": [30, 31]}
ARMS = {10: [0.13189, -0.17245, -0.05249], 11: [-0.17542, 0.15712, -0.05307],
        20: [0.16544, -0.15085, -0.03456], 21: [-0.15467, 0.16972, -0.01680],
        30: [0.16685, -0.18113, -0.05576], 31: [-0.13485, 0.15468, -0.05164]}


def log(*a):
    print("[demo]", *a, flush=True)


def load_session(sdir):
    cache = os.path.join(sdir, "pyuwbcalib_data.pickle")
    if os.path.exists(cache):
        log(f"using cached PostProcess object {cache}")
        return load(cache)
    bags = sorted(glob.glob(os.path.join(sdir, "ifo00?_bag_*.bag")))
    assert len(bags) == 3, f"expected 3 bags in {sdir}, found {bags}"
    cfg = CONFIG_TEMPLATE.format(directory=sdir, b0=os.path.basename(bags[0]),
                                 b1=os.path.basename(bags[1]), b2=os.path.basename(bags[2]))
    cfg_path = os.path.join(sdir, "pyuwbcalib.config")
    with open(cfg_path, "w") as f:
        f.write(cfg)
    parser = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
    parser.read(cfg_path)
    t0 = time.time()
    machines = {}
    for i, m in enumerate(parser["MACHINES"]):
        mid = parser["MACHINES"][m]
        machines[mid] = RosMachine(parser, i)
        log(f"  read {mid}: {len(machines[mid].df_uwb)} TWR msgs, "
            f"{len(machines[mid].df_pose)} mocap poses ({time.time()-t0:.0f} s)")
    data = PostProcess(machines)
    log(f"  PostProcess done: {len(data.df)} range measurements, "
        f"{len(data.pair_list)} pairs ({time.time()-t0:.0f} s)")
    save(data, filename=cache)
    return data


def stats(b):
    b = np.asarray(b) * 100
    return f"mean {b.mean():6.2f} cm  std {b.std():6.2f} cm  median {np.median(b):6.2f} cm  (n={b.size})"


def calibrate(data, loss):
    import copy
    calib = UwbCalibrate(copy.deepcopy(data), rm_static=True)
    raw = np.array(calib.df["bias"])
    calib.calibrate_antennas(inplace=True, loss=loss)
    ad = np.array(calib.df["bias"])
    calib.fit_power_model(inplace=True)
    full = np.array(calib.df["bias"])
    return calib, raw, ad, full


def apply_calib(data, res):
    import copy
    c = UwbCalibrate(copy.deepcopy(data), rm_static=True)
    df = c.df
    raw = df.copy()
    max_value = c.max_ts_value * c.ts_to_ns
    df = ApplyCalibration.antenna_delays(df, res["delays"], max_value=max_value)
    ad = df.copy()
    df = ApplyCalibration.power(df, res["bias_spl"], res["std_spl"], max_value=max_value)
    return raw, ad, df


# ------------------------------------------------------------------ EKF (Sec. V-B)
def _quat_to_dcm(q):
    """[x,y,z,w] quaternions (N,4) -> DCMs (N,3,3); same convention as
    pymlg SO3.from_quat(order='xyzw') (checked at runtime)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    return np.stack([
        np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], -1),
        np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], -1),
        np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1)], 1)


def ekf_inputs(df, robot):
    """Precompute everything the EKF needs for robot `robot` (rows where one of its
    tags ranges with a tag of another robot)."""
    mytags = TAGS[robot]
    sel = df[df["from_id"].isin(mytags) | df["to_id"].isin(mytags)].sort_values("time")
    t = sel["time"].to_numpy()
    r_true = np.vstack(sel["r_iw_a_" + robot])
    C = _quat_to_dcm(np.vstack(sel["q_ai_" + robot]))
    fr, to = sel["from_id"].to_numpy(), sel["to_id"].to_numpy()
    my = np.where(np.isin(fr, mytags), fr, to)
    nb = np.where(np.isin(fr, mytags), to, fr)
    arm_my = np.einsum("nij,nj->ni", C, np.array([ARMS[i] for i in my]))
    r_nb = np.zeros((len(sel), 3))
    for m in TAGS:
        if m == robot:
            continue
        rm = np.vstack(sel["r_iw_a_" + m]); Cm = _quat_to_dcm(np.vstack(sel["q_ai_" + m]))
        for tg in TAGS[m]:
            k = nb == tg
            r_nb[k] = rm[k] + Cm[k] @ np.array(ARMS[tg])
    dt = np.diff(t)
    v = np.zeros_like(r_true)
    good = dt > 1e-4
    v[:-1][good] = (np.diff(r_true, axis=0)[good].T / dt[good]).T  # mocap velocity input
    return dict(t=t, r_true=r_true, arm_my=arm_my, r_nb=r_nb, v=v,
                y=sel["range"].to_numpy(), std=sel["std"].to_numpy() if "std" in sel else None)


def run_ekf(inp, R_mode, sigma_fixed, seeds=range(5)):
    """Mean RMSE over several random initial-position errors (0.3 m std)."""
    return float(np.mean([_run_ekf(inp, R_mode, sigma_fixed, s) for s in seeds]))


def _run_ekf(inp, R_mode, sigma_fixed, seed=0):
    """Paper Sec. V-B: estimate the position of one robot; attitude known, velocity
    from mocap, neighbours' tag positions known; scalar range updates with a 95 % NIS
    gate. R is either a fixed sigma^2 or the power-calibrated std_spl(lifted FPP)^2."""
    t, r_true, arm, r_nb, v, y = (inp[k] for k in ("t", "r_true", "arm_my", "r_nb", "v", "y"))
    rng = np.random.default_rng(seed)
    x = r_true[0] + rng.normal(0, 0.3, 3)
    P = np.eye(3) * 0.3**2
    Q = np.eye(3) * 0.05**2
    I3 = np.eye(3)
    err = np.empty((len(t), 3))
    for k in range(len(t)):
        if k > 0:
            dt = t[k] - t[k - 1]
            x = x + dt * v[k - 1]
            P = P + dt * Q
        d = x + arm[k] - r_nb[k]
        yhat = np.sqrt(d @ d)
        H = d / yhat
        s = max(inp["std"][k], 0.02) if R_mode == "power" else sigma_fixed
        PH = P @ H
        S = H @ PH + s * s
        innov = y[k] - yhat
        if innov * innov / S < 3.841 or k < 10:  # NIS test, 95 %, 1 dof
            K = PH / S
            x = x + K * innov
            P = (I3 - np.outer(K, H)) @ P
        err[k] = x - r_true[k]
    return float(np.sqrt(np.mean(np.sum(err**2, axis=1))))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/data"
    train = sys.argv[2] if len(sys.argv) > 2 else "bias_calibration_tags0"
    test = sys.argv[3] if len(sys.argv) > 3 else "bias_calibration_tags1"
    base = os.path.join(root, "uwb_calib")
    outdir = os.path.join(root, "demo_output")
    os.makedirs(outdir, exist_ok=True)
    checks = []
    T0 = time.time()

    sessions = [s for s in (train, test) if glob.glob(os.path.join(base, s, "*.bag"))]
    if train not in sessions:
        log(f"no bags for training session {train} under {base}; run fetch_miluv_uwb_calib.py first")
        log("RESULT: FAIL"); sys.exit(1)

    data, calib_res = {}, {}
    for s in sessions:
        log(f"=== session {s}: reading rosbags with RosMachine/PostProcess ===")
        data[s] = load_session(os.path.join(base, s))

    for s in sessions:
        log(f"=== session {s}: calibration (training on this session) ===")
        res = {}
        for loss in ("linear", "huber", "cauchy"):
            calib, raw, ad, full = calibrate(data[s], loss)
            name = {"linear": "L2", "huber": "Huber", "cauchy": "Cauchy"}[loss]
            if loss == "linear":
                log(f"  raw bias                     : {stats(raw)}")
            log(f"  {name:6s} antenna-delay calib : {stats(ad)}")
            log(f"  {name:6s} + power calib       : {stats(full)}")
            res[loss] = {"delays": calib.delays, "bias_spl": calib.bias_spl,
                         "std_spl": calib.std_spl, "raw": raw, "ad": ad, "full": full}
        calib_res[s] = res
        r = res["cauchy"]
        log("  Cauchy delays [ns]: " + ", ".join(f"{k}:{v:.3f}" for k, v in r["delays"].items()))
        # mode of the bias after delay calibration (paper Fig. 3: mode -> 0 with Cauchy)
        for nm, key in (("L2", "linear"), ("Cauchy", "cauchy")):
            h, e = np.histogram(res[key]["ad"], bins=np.linspace(-0.5, 1, 151))
            log(f"  mode of delay-calibrated bias ({nm}): {100*0.5*(e[h.argmax()]+e[h.argmax()+1]):.1f} cm")
        x = np.linspace(0.05, 1.5, 7)
        log("  bias spline  [cm] @ lifted FPP " + " ".join(f"{xx:.2f}:{100*r['bias_spl'](xx):.1f}" for xx in x))
        log("  std  spline  [cm] @ lifted FPP " + " ".join(f"{xx:.2f}:{100*r['std_spl'](xx):.1f}" for xx in x))
        checks.append((f"{s}: |median bias| reduced by calibration",
                       abs(np.median(r["full"])) < abs(np.median(r["raw"]))))
        # authors' released results
        ap = os.path.join(base, s, "uwb_calib_results.pickle")
        if os.path.exists(ap):
            with open(ap, "rb") as f:
                a = pickle.load(f)
            log(f"  authors' uwb_calib_results.pickle delays [ns]: " +
                ", ".join(f"{k}:{v:.3f}" for k, v in a["delays"].items() if k in r["delays"]))
            for nm, key in (("L2", "linear"), ("Huber", "huber"), ("Cauchy", "cauchy")):
                dk = [res[key]["delays"][k] - a["delays"][k] for k in r["delays"] if k in a["delays"]]
                log(f"  |ours({nm}) - authors'| delays: max {np.max(np.abs(dk)):.3f} ns "
                    f"(= {np.max(np.abs(dk))*1e-9*C_LIGHT*100:.2f} cm)")
            # the authors' MILUV script (miluv/paper/calibrate_uwb.py) uses loss='huber'
            diffs = [res["huber"]["delays"][k] - a["delays"][k] for k in r["delays"] if k in a["delays"]]
            xs = np.linspace(0.1, 1.4, 50)
            for nm, key in (("Huber", "huber"), ("Cauchy", "cauchy")):
                rr = res[key]
                log(f"  |ours({nm}) - authors'| bias spline max {100*np.max(np.abs(rr['bias_spl'](xs)-a['bias_spl'](xs))):.2f} cm, "
                    f"std spline max {100*np.max(np.abs(rr['std_spl'](xs)-a['std_spl'](xs))):.2f} cm (lifted FPP 0.1-1.4)")
            checks.append((f"{s}: Huber-loss delays within 0.01 ns of authors' released pickle", np.max(np.abs(diffs)) < 0.01))

        # figure like paper Fig. 3/4
        fig, ax = plt.subplots(3, 1, figsize=(8, 10))
        bins = np.linspace(-0.5, 1, 150)
        for nm, key, a_ in (("L2", "linear", ax[0]), ("Cauchy", "cauchy", ax[1])):
            a_.hist(res[key]["raw"], bins, alpha=.5, density=True, label="Raw")
            a_.hist(res[key]["ad"], bins, alpha=.5, density=True, label="Delay calibrated")
            a_.hist(res[key]["full"], bins, alpha=.5, density=True, label="Fully calibrated")
            a_.set_title(f"{s} - {nm} loss"); a_.legend()
        xs = np.linspace(0, 1.5, 100)
        ax[2].plot(xs, 100*r["bias_spl"](xs), label="bias [cm]")
        ax[2].plot(xs, 100*r["std_spl"](xs), label="std [cm]")
        ax[2].set_xlabel("lifted avg FPP"); ax[2].legend()
        fig.tight_layout(); fig.savefig(os.path.join(outdir, f"{s}_calibration.png"))

    if len(sessions) == 2:
        d0, d1 = calib_res[train]["cauchy"]["delays"], calib_res[test]["cauchy"]["delays"]
        dd = np.array([d0[k] - d1[k] for k in d0])
        log(f"=== delay repeatability {train} vs {test}: max |diff| {np.abs(dd).max():.3f} ns, "
            f"mean |diff| {np.abs(dd).mean():.3f} ns (paper: within 0.03 ns, sessions 1 month apart)")

        log(f"=== test: apply {train} calibration (Cauchy) to {test} ===")
        res = calib_res[train]["cauchy"]
        raw, ad, full = apply_calib(data[test], res)
        b0, b1, b2 = np.array(raw["bias"]), np.array(ad["bias"]), np.array(full["bias"])
        log(f"  raw                 : {stats(b0)}")
        log(f"  antenna-delay calib : {stats(b1)}")
        log(f"  fully calibrated    : {stats(b2)}")
        log(f"  mean |bias| reduction: delay-only {100*(1-abs(b1.mean())/abs(b0.mean())):.0f}%, "
            f"full {100*(1-abs(b2.mean())/abs(b0.mean())):.0f}%; std change full {100*(b2.std()/b0.std()-1):+.0f}% "
            f"(paper test data: mean 11.11 -> 5.91 cm, std 18.95 -> 17.82 cm)")
        checks.append(("test: |mean bias| reduced by full calibration", abs(b2.mean()) < abs(b0.mean())))
        # chi-square test with the power-based std (Sec. V-A, Fig. 6)
        nis = (b2 / np.maximum(np.array(full["std"]), 1e-3))**2
        inl = nis <= 3.841
        log(f"  chi2 95% test with power-calibrated std: inliers {100*inl.mean():.2f}% "
            f"(ideal 95%), inlier bias {stats(b2[inl])}")
        full = full.copy()
        full["pair_s"] = full["pair"].astype(str)
        per = []
        for p, g in full.groupby("pair_s"):
            bb = np.array(g["bias"]); ss = np.array(g["std"]); ii = (bb/np.maximum(ss, 1e-3))**2 <= 3.841
            per.append((p, ii.mean()*100, 100*bb[ii].mean(), 100*bb[ii].std()))
        log("  per pair (inl%, mean cm, std cm): " + "; ".join(f"{p} {a:.1f}% {m:.2f} {sd:.2f}" for p, a, m, sd in per))
        log(f"  max per-pair inlier |mean| {max(abs(x[2]) for x in per):.2f} cm, max std {max(x[3] for x in per):.2f} cm "
            f"(paper: ~4 cm and ~8 cm)")

        log(f"=== downstream EKF on {test} (paper Sec. V-B, Table I) ===")
        sigmas = [0.05, 0.1, 0.2, 0.3, 0.5]
        rows = []
        qq = np.array([[0.1, -0.3, 0.2, 0.9]])
        assert np.allclose(_quat_to_dcm(qq)[0], SO3.from_quat(qq[0] / np.linalg.norm(qq), order="xyzw"))
        for robot in TAGS:
            in_raw, in_cal = ekf_inputs(raw, robot), ekf_inputs(full, robot)
            raw_best = min((run_ekf(in_raw, "fixed", s), s) for s in sigmas)
            cal_best = min((run_ekf(in_cal, "fixed", s), s) for s in sigmas)
            cal_var = run_ekf(in_cal, "power", None)
            rows.append((robot, raw_best, cal_best, cal_var))
            log(f"  robot {robot}: RMSE raw {raw_best[0]:.4f} m (best fixed sigma {raw_best[1]}), "
                f"calibrated {cal_best[0]:.4f} m (sigma {cal_best[1]}), calibrated w/ variance {cal_var:.4f} m")
        imp_cal = np.mean([1 - r[2][0]/r[1][0] for r in rows]) * 100
        imp_var = np.mean([1 - r[3]/r[1][0] for r in rows]) * 100
        log(f"  average RMSE reduction vs raw: calibrated {imp_cal:.0f}%, calibrated w/ variance {imp_var:.0f}% "
            f"(paper: 38% and 46%)")
        checks.append(("EKF: calibrated w/ variance beats raw on average", imp_var > 0))

    log(f"total demo time {time.time()-T0:.0f} s")
    for name, ok in checks:
        log(f"check {'OK  ' if ok else 'FAIL'} {name}")
    ok = all(c[1] for c in checks) and len(checks) > 0
    log(f"RESULT: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
