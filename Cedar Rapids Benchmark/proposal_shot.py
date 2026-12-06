"""Inference-only joint shot perturbation of the deterministic Candidate A fits."""
import json
import numpy as np
import pandas as pd
import torch

from feature_maps import circuit, sampled_features
from hindcast_data import load_stage
from proposal_pilot import OUT, SEEDS, fit_gru, forecast_nll, np_parameters, pack

def main():
    design = json.loads((OUT/"design.json").read_text(encoding="utf-8"))
    if not design["gate"]["a_ran"]:
        print("The A gate did not pass. No shot predictions to score.")
        return
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    parts,_,ny = pack(load_stage()[0])
    index,x,c,_,y = parts["test"]
    selected = index.hour == 0
    metrics = pd.read_csv(OUT/"seed_metrics.csv").set_index(["mode","seed"])
    prior = pd.read_csv(OUT/"predictions.csv.gz")
    rows = []
    for seed in SEEDS:
        model,best,_ = fit_gru("A",seed,parts,ny)
        assert best[1] == metrics.loc[("A",seed),"selected_updates"]
        model.eval()
        with torch.no_grad():
            parts_z = [model.encode(xb,cb) for xb,cb in zip(torch.split(x[selected],512),torch.split(c[selected],512),strict=True)]
            u = torch.tanh(model.bottleneck(torch.cat(parts_z)))
            state = circuit(u,model.angles).numpy()
            shot = sampled_features(state,256,411250+seed)
            raw = model.head(torch.as_tensor(shot,dtype=torch.float32))
        fit = np_parameters(raw,ny)
        base = prior.loc[selected,f"A_{seed}_location_ft"].to_numpy()
        original = prior.loc[selected,f"A_{seed}_nll"].to_numpy()
        k = metrics.loc[("A",seed),"calibration_scale"]
        loss = forecast_nll(fit,y[selected],k)
        rows.append({"seed":seed,"issues":int(selected.sum()),"shots_per_basis":256,
                     "ideal_nll":float(original.mean()),"shot_nll":float(loss.mean()),
                     "ideal_mae_ft":float(np.abs(base-y[selected]).mean()),
                     "shot_mae_ft":float(np.abs(fit[:,0]-y[selected]).mean()),
                     "mean_location_change_ft":float(np.abs(fit[:,0]-base).mean())})
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"shot_sensitivity.csv",index=False)
    print(table.to_string(index=False),flush=True)

if __name__=="__main__":
    main()
