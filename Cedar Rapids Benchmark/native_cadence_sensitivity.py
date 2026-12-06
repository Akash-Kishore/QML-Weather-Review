"""Assess the Iowa City target sensitivity to observed quarter-hour values."""
import json
import numpy as np
import pandas as pd
from hindcast_data import DATA, RESULTS, calendar, load_stage

def main():
    data, qa = load_stage(DATA/"iowa_city", minutes=15)
    grid = calendar()
    path = RESULTS/"iowa_city"
    predictions = pd.read_csv(path/"heldout_predictions.csv.gz", parse_dates=["issue"]).set_index("issue")
    positions = grid.get_indexer(predictions.index)
    assert (positions >= 0).all()
    parts = np.array_split(positions, 15)
    target = np.concatenate([
        np.fmax.reduce(data[ix[:,None]+np.arange(1,97)], axis=1) for ix in parts
    ])
    existing = predictions["target"].to_numpy()
    difference = target-existing
    assert np.isfinite(target).all() and min(difference)>=-1e-12
    errors = {}
    for name in ("current_persistence","ridge","hist_gradient_boosting","fourier","ideal_quantum"):
        point = predictions.filter(regex=rf"^{name}_(?:base|[0-9]+)$").to_numpy()
        assert point.shape[1] in (1,5)
        errors[name] = float(np.abs(point-target[:,None]).mean())
    answer = {"issues": len(positions), "changed_targets": int((difference>1e-12).sum()),
              "mean_peak_change_ft": float(difference.mean()), "max_peak_change_ft": float(difference.max()),
              "frozen_prediction_mae_ft": errors, "ideal_minus_fourier_mae_ft": errors["ideal_quantum"]-errors["fourier"],
              "off_quarter_grid_approved_raw": qa["off_grid"]}
    (path/"native_cadence_sensitivity.json").write_text(json.dumps(answer,indent=2)+"\n",encoding="utf-8")
    print(answer)
if __name__ == "__main__":
    main()
