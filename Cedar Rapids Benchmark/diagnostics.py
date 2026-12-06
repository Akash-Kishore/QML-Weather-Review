"""Exploratory update-budget check and CNOT-removal comparison."""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from hindcast_data import DATA, FEATURES, ROOT, RESULTS, load_stage, make_cases, segment
from run_hindcast import SEEDS, as_tensor, fit_neural, moving_blocks, nn_prediction, target_residual

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", choices=("cedar-rapids", "iowa-city"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    iowa = args.site == "iowa-city"
    results = RESULTS/"iowa_city" if iowa else RESULTS
    data = DATA/"iowa_city" if iowa else DATA
    fit_path = ROOT/"work"/("iowa_fitted.joblib" if iowa else "fitted.joblib")
    minutes = 30 if iowa else 15
    t0 = time.monotonic()
    with threadpool_limits(limits=2):
        stage, _ = load_stage(data, minutes=minutes)
        cases = make_cases(stage, minutes=minutes)
        train, test = segment(cases, "train"), segment(cases, "test")
        scaler, center, scale, *_ = joblib.load(fit_path)
        x = as_tensor(np.tanh(scaler.transform(train[FEATURES])))
        y = as_tensor((target_residual(train)-center)/scale)
        xt = np.tanh(scaler.transform(test[FEATURES]))
        ht = test.stage.to_numpy()
        truth = test.target.to_numpy()
        frozen = pd.read_csv(results/"heldout_predictions.csv.gz", parse_dates=["issue"]).set_index("issue")
        pd.testing.assert_index_equal(frozen.index, test.index)
        out = []
        for mode, reference in (("fourier", "ideal_quantum"), ("no_cnot", "ideal_quantum")):
            preds = []
            for seed in SEEDS:
                model, _ = fit_neural(mode, seed, 0.01, 1200, x, y)
                preds.append(ht+center+scale*nn_prediction(model, xt))
            label = "fourier_1200_steps" if mode == "fourier" else mode
            errors = np.abs(np.column_stack(preds)-truth[:,None])
            base = np.abs(frozen[[reference+"_"+str(seed) for seed in SEEDS]].to_numpy()-truth[:,None])
            delta = (errors-base).mean(axis=1)
            lo, hi = moving_blocks(test.index, delta, 14)
            row = {"variant":label, "reference":reference, "issues":len(test),
                   "variant_mae_ft":float(errors.mean()), "reference_mae_ft":float(base.mean()),
                   "delta_mae_ft":float(delta.mean()), "lower95_ft":lo, "upper95_ft":hi}
            out.append(row)
            print(row, flush=True)
        pd.DataFrame(out).to_csv(results/"exploratory_ablation.csv", index=False)
        print(f"Elapsed {time.monotonic()-t0:.1f} seconds", flush=True)
if __name__ == "__main__":
    main()
