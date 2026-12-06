"""Fit the prespecified models and score paired retrospective hindcasts."""
import argparse
import itertools
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from feature_maps import Forecaster, circuit, sampled_features, verify_circuit
from hindcast_data import FEATURES, RESULTS, ROOT, load_stage, make_cases, segment

SEEDS = (11, 23, 37, 53, 71)
CHECKPOINTS = (300, 600, 900, 1200)
LRATES = (0.003, 0.01)
MODES = ("fourier", "ideal_quantum")
BASELINES = ("current_persistence", "trailing_max", "ridge", "hist_gradient_boosting")
MODELS = BASELINES + MODES
QUANTILES = np.array([0.1, 0.5, 0.9])
FIT_FILE = ROOT / "work" / "fitted.joblib"

def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def as_tensor(x):
    return torch.from_numpy(np.asarray(x, dtype=np.float32, order="C"))

def nn_prediction(model, x):
    with torch.no_grad():
        return torch.cat([model(batch) for batch in torch.split(as_tensor(x), 2048)]).numpy()

def fit_neural(mode, seed, lr, n_steps, x, y, checkpoints=None, u_val=None, y_val=None, scale=1):
    model = Forecaster(mode, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batches = np.random.default_rng(seed).integers(low=0, high=len(x), size=(n_steps, 192))
    metrics = {}
    for step, indices in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(model(x[indices]), y[indices])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss for {mode}, seed {seed}, step {step}")
        loss.backward()
        optimizer.step()
        if checkpoints is not None and step in checkpoints:
            scores = (nn_prediction(model, u_val) - y_val)*scale
            metrics[step] = float(np.abs(scores).mean())
    return model, metrics

def target_residual(frame):
    return (frame["target"] - frame["stage"]).to_numpy()

def fit(cases):
    t0 = time.monotonic()
    verification = verify_circuit()
    dump(RESULTS / "circuit_audit.json", verification)
    print("Circuit and parameter checks passed", verification, flush=True)
    train, val = segment(cases, "train"), segment(cases, "select")
    scaler = StandardScaler().fit(train[FEATURES])
    x_train, x_val = scaler.transform(train[FEATURES]), scaler.transform(val[FEATURES])
    y_train, y_val = target_residual(train), target_residual(val)
    center, scale = float(y_train.mean()), float(y_train.std())
    transform = lambda y: (y-center)/scale
    x_train_neural, y_train_neural = as_tensor(np.tanh(x_train)), as_tensor(transform(y_train))
    x_val_neural, y_val_neural = np.tanh(x_val), transform(y_val)
    fit_details = {
        "selection_records": [],
        "chosen": {},
        "normalization": {
            "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
            "residual_mean_ft": center, "residual_sd_ft": scale,
        },
        "software": {"Python": platform.python_version(), "NumPy": np.__version__,
                     "pandas": pd.__version__, "SciPy": scipy.__version__,
                     "scikit-learn": sklearn.__version__, "PyTorch": torch.__version__},
        "cpu_threads": torch.get_num_threads(),
    }
    trained = {}
    baseline_grid = {
        "ridge": [{"alpha": a} for a in (0.01, 1, 100)],
        "hist_gradient_boosting": [
            {"max_leaf_nodes": leaves, "max_iter": count}
            for leaves, count in itertools.product((15, 31), (100, 200))
        ],
    }
    for mode, params in baseline_grid.items():
        best_score = np.inf
        for config in params:
            if mode == "ridge":
                model = Ridge(**config)
            else:
                model = HistGradientBoostingRegressor(**config, early_stopping=False, random_state=771)
            model.fit(x_train, y_train)
            score = float(np.mean(np.abs(y_val-model.predict(x_val))))
            run = {"model": mode, **config, "validation_mae_ft": score}
            fit_details["selection_records"].append(run)
            if score < best_score:
                best_score, trained[mode], fit_details["chosen"][mode] = score, model, run
        print(f"Selected {mode}: {fit_details['chosen'][mode]}", flush=True)

    neural_weights = {}
    for mode in MODES:
        combinations = []
        for lr in LRATES:
            seed_scores = []
            for seed in SEEDS[:2]:
                _, metrics = fit_neural(mode, seed, lr, max(CHECKPOINTS),
                                        x_train_neural, y_train_neural, CHECKPOINTS,
                                        x_val_neural, y_val_neural, scale)
                seed_scores.append(metrics)
                print(mode, "tuning", lr, seed, metrics, flush=True)
            for step in CHECKPOINTS:
                scores = [d[step] for d in seed_scores]
                run = {"model": mode, "lr": lr, "steps": step, "seed_validation_mae_ft": scores,
                       "validation_mae_ft": float(np.mean(scores))}
                combinations.append(run)
                fit_details["selection_records"].append(run)
        chosen = min(combinations, key=lambda x: (x["validation_mae_ft"], x["steps"], x["lr"]))
        fit_details["chosen"][mode] = chosen
        print("Selected", chosen, flush=True)
        neural_weights[mode] = {}
        for seed in SEEDS:
            t = time.monotonic()
            model, _ = fit_neural(mode, seed, chosen["lr"], chosen["steps"], x_train_neural, y_train_neural)
            neural_weights[mode][seed] = {k: v.detach().numpy().copy() for k,v in model.state_dict().items()}
            print(f"{mode}, seed {seed}: fitting completed in {time.monotonic()-t:.1f} s", flush=True)

    fit_details["development_fit_seconds"] = time.monotonic() - t0
    fitted = (scaler, center, scale, trained, neural_weights, float(train["target"].quantile(0.9)))
    joblib.dump(fitted, FIT_FILE)
    dump(RESULTS / "fit_selection.json", fit_details)
    np.savez_compressed(RESULTS / "matched_model_weights.npz", **{
        f"{mode}_{seed}_{name}": weights for mode, model in neural_weights.items()
        for seed, values in model.items() for name, weights in values.items()
    })
    return fitted

def rebuild(mode, seed, weights):
    model = Forecaster(mode, seed)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    model.eval()
    return model

def predict(fitted, frame):
    scaler, center, scale, trained, neural_weights, _ = fitted
    x = scaler.transform(frame[FEATURES])
    stage = frame["stage"].to_numpy()
    raw = {
        "current_persistence": stage[:, None],
        "trailing_max": frame["max_24h"].to_numpy()[:, None],
    }
    for name, model in trained.items():
        raw[name] = (stage+model.predict(x))[:, None]
    for mode, seeds in neural_weights.items():
        u = np.tanh(x)
        preds = [stage+center+scale*nn_prediction(rebuild(mode, seed, weights), u) for seed, weights in seeds.items()]
        raw[mode] = np.column_stack(preds)
    assert all(values.shape[0] == len(frame) and np.isfinite(values).all() for values in raw.values())
    return raw

def pinball(y, pred):
    d = y - pred
    return np.maximum(QUANTILES*d, (QUANTILES-1)*d)

def scores(y, point, offsets):
    err = point - y[:, None]
    q = point[:, :, None] + offsets[None, :, :]
    cover = (q[:, :, 0] <= y[:, None]) & (y[:, None] <= q[:, :, 2])
    return {
        "issues": len(y), "fits": point.shape[1],
        "mae_ft": float(np.abs(err).mean()),
        "rmse_ft": float(np.mean(np.sqrt(np.mean(err**2, axis=0)))),
        "bias_ft": float(err.mean()),
        "wis_ft": float(2*pinball(y[:, None, None], q).mean()),
        "coverage80": float(cover.mean()),
        "width80_ft": float((q[:, :, 2]-q[:, :, 0]).mean()),
    }

def point_subset(label, frame, predictions):
    truth = frame["target"].to_numpy()
    return [
        {"subset": label, "model": name, "issues": len(frame),
         "mae_ft": float(np.abs(predictions[name] - truth[:, None]).mean())}
        for name in MODELS
    ]

def moving_blocks(index, d, width, draws=3000):
    daily = pd.Series(d, index=index).resample("D").agg(["sum", "size"])
    daily = daily.reindex(pd.date_range("2021-01-01","2025-12-31",freq="D",tz="UTC"), fill_value=0)
    zero = np.zeros((1,2))
    cs = np.concatenate((zero, np.cumsum(daily[["sum", "size"]].to_numpy(),axis=0)), axis=0)
    n_days = len(daily)
    blocks = (n_days+width-1)//width
    widths = np.full(blocks,width)
    widths[-1] = n_days-width*(blocks-1)
    rng = np.random.default_rng(2000+width)
    starts = rng.integers(0, n_days-widths+1, size=(draws, blocks))
    pairs = (cs[starts+widths]-cs[starts]).sum(axis=1)
    ratios = pairs[:,0]/pairs[:,1]
    return np.quantile(ratios,[0.025,0.975]).tolist()

def sampled_score(fitted, test, ideal_predictions):
    scaler, center, scale, _, model_weights, _ = fitted
    subset = test.index.hour == 0
    cases = test.loc[subset]
    u = as_tensor(np.tanh(scaler.transform(cases[FEATURES])))
    truth = cases["target"].to_numpy()
    stage = cases["stage"].to_numpy()
    results = []
    reference = ideal_predictions[subset]
    for shots in (128,256,512):
        estimates = []
        for seed, weights in model_weights["ideal_quantum"].items():
            model = rebuild("ideal_quantum", seed, weights)
            with torch.no_grad():
                state = torch.cat([circuit(batch, model.map_weights) for batch in torch.split(u, 1024)]).numpy()
            sample = sampled_features(state, shots, 200000 + shots*100 + seed)
            res = (sample @ weights["head_weights"]) + weights["head_bias"]
            estimates.append(stage+center+scale*res)
        ensemble = np.column_stack(estimates)
        results.append({
            "issues": len(cases), "fits": len(estimates), "shots_per_basis": shots,
            "ideal_mae_ft": float(np.abs(reference-truth[:,None]).mean()),
            "shot_mae_ft": float(np.abs(ensemble-truth[:,None]).mean()),
            "mean_absolute_prediction_change_ft": float(np.abs(ensemble-reference).mean()),
        })
    return results

def score(stage, cases, fitted, results=RESULTS):
    cal = segment(cases, "calibrate")
    cal_preds = predict(fitted, cal)
    residual_offsets = {
        name: np.quantile(cal["target"].to_numpy()[:, None]-values, QUANTILES, axis=0).T
        for name, values in cal_preds.items()
    }
    test = segment(cases, "test")
    truth = test["target"].to_numpy()
    test_preds = predict(fitted, test)
    overall = [{"model": name, **scores(truth, test_preds[name], residual_offsets[name])} for name in MODELS]
    pd.DataFrame(overall).to_csv(results / "overall_metrics.csv", index=False)
    errors = {name: np.abs(values - truth[:, None]) for name, values in test_preds.items()}
    pairs = errors["ideal_quantum"] - errors["fourier"]
    delta = pairs.mean(axis=1)
    primary = {
        "comparison": "ideal_quantum minus fourier MAE (ft)",
        "issues": len(truth), "years": [2021, 2022, 2023, 2024, 2025],
        "seeds": list(SEEDS), "point_estimate_ft": float(delta.mean()),
        "seed_estimates_ft": [float(x) for x in pairs.mean(axis=0)],
        "intervals_ft": {str(days): moving_blocks(test.index, delta, days) for days in (7,14,28)},
        "bootstrap_draws": 3000,
    }
    cutoff = fitted[-1]
    high = test["target"] >= cutoff
    high_times = test.index[high]
    episodes = int(len(high_times) > 0) + int((high_times.to_series().diff() > pd.Timedelta(hours=48)).sum())
    primary["high_stage_threshold_ft"] = cutoff
    primary["high_stage_issues"] = int(high.sum())
    primary["high_stage_episodes"] = episodes
    dump(results / "primary_contrast.json", primary)
    subsets = []
    def include_rows(label, mask):
        subsets.extend(point_subset(label, test.loc[mask], {name: arr[mask] for name,arr in test_preds.items()}))
    include_rows("all", np.ones(len(test), dtype=bool))
    include_rows("high_stage", high.to_numpy())
    include_rows("midnight_UTC", test.index.hour == 0)
    for year in range(2021,2026):
        include_rows(str(year), test.index.year == year)
    slots = cases.attrs['slots_per_day']
    for minimum in (int(np.ceil(0.90*slots)), int(np.ceil(0.98*slots))):
        alternate = segment(cases, "test", minimum=minimum)
        subsets.extend(point_subset(f"coverage_{minimum}_of_{slots}", alternate, predict(fitted, alternate)))
    delayed = segment(make_cases(stage, delay_hours=1, minutes=cases.attrs['cadence_minutes']), "test")
    common = test.index.intersection(delayed.index)
    subsets.extend(point_subset("aligned_no_delay", test.loc[common], predict(fitted, test.loc[common])))
    subsets.extend(point_subset("aligned_one_hour_delay", delayed.loc[common], predict(fitted, delayed.loc[common])))
    pd.DataFrame(subsets).to_csv(results / "sensitivity_metrics.csv", index=False)
    pd.DataFrame(sampled_score(fitted, test, test_preds["ideal_quantum"])).to_csv(results/"shot_sensitivity.csv",index=False)

    aligned = test[["target", "target_n"]].copy()
    calibration = {}
    for model, predictions in test_preds.items():
        offsets = residual_offsets[model]
        calibration[model] = offsets.tolist()
        names = [str(seed) for seed in SEEDS] if predictions.shape[1] == len(SEEDS) else ["base"]
        for k, name in enumerate(names):
            aligned[model+"_"+name] = predictions[:, k]
    aligned.to_csv(results/"heldout_predictions.csv.gz",compression={"method":"gzip","mtime":0})
    dump(results/"calibration_offsets.json",calibration)
    print(pd.DataFrame(overall).to_string(index=False), flush=True)
    print(json.dumps(primary, indent=2), flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reuse-fit", action="store_true", help="Reuse the fit cached by this script in this workspace")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        stage, _ = load_stage()
        cases = make_cases(stage)
        fitted = joblib.load(FIT_FILE) if args.reuse_fit else fit(cases)
        score(stage, cases, fitted)

if __name__ == "__main__":
    main()
