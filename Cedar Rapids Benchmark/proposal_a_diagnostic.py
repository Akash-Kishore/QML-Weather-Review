"""Exploratory Candidate A run after a failed validation-retention gate."""
import json

import numpy as np
import pandas as pd
from scipy import optimize, stats
import torch

from feature_maps import circuit, sampled_features
from hindcast_data import load_stage
from proposal_pilot import OUT, SEEDS, batched, fit_gru, forecast_nll, np_parameters, pack
from run_hindcast import dump, moving_blocks

def main():
    design = json.loads((OUT/"design.json").read_text(encoding="utf-8"))
    if design["gate"]["a_ran"]:
        print("Candidate A already ran in the primary pilot.")
        return
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    target = OUT/"ungated_a"
    target.mkdir(exist_ok=True)
    parts,_,ny = pack(load_stage()[0])
    ix,x,c,_,y = parts["test"]
    _,_,_,_,y_cal = parts["calibrate"]
    daily = ix.hour == 0
    prior = pd.read_csv(OUT/"predictions.csv.gz", parse_dates=["issue"]).set_index("issue")
    pd.testing.assert_index_equal(prior.index,ix)
    np.testing.assert_allclose(prior.target_ft,y,rtol=0,atol=1e-12)
    saved = pd.DataFrame({"target_ft":y},index=ix)
    trials, shot_rows, history = [], [], []
    for seed in SEEDS:
        model,best,trace = fit_gru("A",seed,parts,ny)
        history.extend(trace)
        cal = np_parameters(batched(model,parts["calibrate"]),ny)
        raw = batched(model,parts["test"])
        pred = np_parameters(raw,ny)
        opt = optimize.minimize_scalar(lambda k:forecast_nll(cal,y_cal,np.exp(k)).mean(),
                                       bounds=(-2,2),method="bounded")
        assert opt.success
        k = float(np.exp(opt.x))
        loss = forecast_nll(pred,y,k)
        loc,scale,df = pred.T
        half = stats.t.ppf(.90,df)*scale*k
        saved[f"A_{seed}_nll"] = loss
        saved[f"A_{seed}_location_ft"] = loc
        trials.append({"mode":"A","seed":seed,"selected_updates":best[1],"calibration_scale":k,
                       "nll":float(loss.mean()),"mae_ft":float(np.abs(loc-y).mean()),
                       "coverage80":float((np.abs(loc-y)<=half).mean()),"width80_ft":float(2*half.mean())})
        model.eval()
        with torch.no_grad():
            z = torch.cat([model.encode(xb,cb) for xb,cb in zip(torch.split(x[daily],512),torch.split(c[daily],512),strict=True)])
            u = torch.tanh(model.bottleneck(z))
            ps = circuit(u,model.angles).numpy()
            obs = sampled_features(ps,256,411250+seed)
            shot = np_parameters(model.head(torch.as_tensor(obs,dtype=torch.float32)),ny)
        shot_rows.append({"seed":seed,"issues":int(daily.sum()),"shots_per_basis":256,
                          "ideal_nll":float(loss[daily].mean()),
                          "shot_nll":float(forecast_nll(shot,y[daily],k).mean()),
                          "ideal_mae_ft":float(np.abs(loc[daily]-y[daily]).mean()),
                          "shot_mae_ft":float(np.abs(shot[:,0]-y[daily]).mean()),
                          "mean_location_change_ft":float(np.abs(shot[:,0]-loc[daily]).mean())})
    result = pd.DataFrame(trials)
    result.to_csv(target/"seed_metrics.csv",index=False)
    result.groupby("mode")[["nll","mae_ft","coverage80","width80_ft"]].mean().to_csv(target/"overall.csv")
    pd.DataFrame(shot_rows).to_csv(target/"shot_sensitivity.csv",index=False)
    pd.DataFrame(history).to_csv(target/"development.csv",index=False)
    saved.to_csv(target/"predictions.csv.gz",compression={"method":"gzip","mtime":0})
    pairs=[]
    for comparator in ("C1","C4","MLP"):
        delta=np.column_stack([saved[f"A_{s}_nll"]-prior[f"{comparator}_{s}_nll"] for s in SEEDS])
        pairs.append({"comparison":f"A minus {comparator}","delta_nll":float(delta.mean()),
                      "interval_14d":moving_blocks(ix,delta.mean(axis=1),14),
                      "paired_seed_effects":delta.mean(axis=0).tolist()})
    dump(target/"contrasts.json",pairs)
    print(result.to_string(index=False),flush=True)
    print(pairs,flush=True)

if __name__=="__main__":
    main()
