"""Repeat the Cedar Rapids model-selection settings at Iowa River at Iowa City."""
import json
from time import monotonic
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch

from hindcast_data import DATA, FEATURES, ROOT, RESULTS, load_stage, make_cases, record_audit, segment
from run_hindcast import MODES, SEEDS, as_tensor, dump, fit_neural, score, target_residual

def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    t0 = monotonic()
    results = RESULTS / "iowa_city"
    results.mkdir(exist_ok=True)
    settings = json.loads((RESULTS/"fit_selection.json").read_text(encoding="utf-8"))["chosen"]
    with threadpool_limits(limits=2):
        stage, qa = load_stage(DATA/"iowa_city", minutes=30)
        cases = make_cases(stage, minutes=30)
        record_audit(stage, qa, cases, results)
        train = segment(cases, "train")
        scaler = StandardScaler().fit(train[FEATURES])
        x = scaler.transform(train[FEATURES])
        y = target_residual(train)
        center, scale = float(y.mean()), float(y.std())
        ridge = Ridge(alpha=settings["ridge"]["alpha"]).fit(x, y)
        cfg = settings["hist_gradient_boosting"]
        boost = HistGradientBoostingRegressor(max_leaf_nodes=cfg["max_leaf_nodes"],
                 max_iter=cfg["max_iter"], early_stopping=False, random_state=771).fit(x,y)
        trained = {"ridge": ridge, "hist_gradient_boosting": boost}
        weights = {}
        xt, yt = as_tensor(np.tanh(x)), as_tensor((y-center)/scale)
        for mode in MODES:
            weights[mode] = {}
            cfg = settings[mode]
            for seed in SEEDS:
                model, _ = fit_neural(mode, seed, cfg["lr"], cfg["steps"], xt, yt)
                weights[mode][seed] = {k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
                print(mode, seed, "Iowa City fitted", flush=True)
        fitted = (scaler, center, scale, trained, weights, float(train["target"].quantile(0.9)))
        joblib.dump(fitted, ROOT/"work"/"iowa_fitted.joblib")
        dump(results/"fit_selection.json", {
            "chosen_at_cedar_rapids": settings,
            "iowa_city_local_fit_seconds": monotonic()-t0,
            "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
            "residual_mean_ft": center, "residual_sd_ft": scale,
        })
        np.savez_compressed(results/"matched_model_weights.npz", **{
            f"{mode}_{seed}_{name}": value for mode, model in weights.items()
            for seed, arrays in model.items() for name,value in arrays.items()
        })
        score(stage, cases, fitted, results)

if __name__ == "__main__":
    main()
