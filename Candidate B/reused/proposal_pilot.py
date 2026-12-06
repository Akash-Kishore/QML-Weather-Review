"""Exploratory pilot of the original stage-only Student-t GRU proposal."""
from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy import optimize, stats
import torch
from torch import nn
from torch.nn import functional as F

from feature_maps import circuit, quantum_features, rotate_y, CNOTS
from hindcast_data import RESULTS, calendar, load_stage, make_cases, segment
from run_hindcast import as_tensor, dump, moving_blocks

OUT = RESULTS / "proposal_pilot"
SEEDS = (11, 23, 37)
EXPECTED = {"C1": 4707, "C3": 4755, "C4": 4783, "A": 4783, "MLP": 4879}
CHECKPOINTS = (200, 400, 600)
SCALES = (0.01, 0.03, 0.10)

def ortho(rows, cols, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((rows, cols)))
    return as_tensor(q * np.sign(np.diag(r)))

class GRUForecaster(nn.Module):
    def __init__(self, mode, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.mode = mode
        self.gru = nn.GRU(1, 32, batch_first=True)
        nn.init.xavier_uniform_(self.gru.weight_ih_l0)
        for gate in self.gru.weight_hh_l0.chunk(3, dim=0):
            nn.init.orthogonal_(gate)
        self.fusion = nn.Linear(36, 32)
        self.norm = nn.LayerNorm(32)
        self.drop = nn.Dropout(0.1)
        if mode != "C1":
            self.bottleneck = nn.Linear(32, 4)
        if mode == "C4":
            self.map = nn.Linear(4, 4, bias=False)
            self.register_buffer("expansion", ortho(8, 4, 27182))
        elif mode == "A":
            self.angles = nn.Parameter(torch.empty(16).uniform_(-0.1, 0.1))
        elif mode == "MLP":
            self.map = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 8))
        self.head = nn.Linear({"C1":32,"C3":4}.get(mode,8),3)
        assert sum(p.numel() for p in self.parameters()) == EXPECTED[mode]

    def encode(self, history, calendar_features):
        _, hidden = self.gru(history)
        return self.drop(self.norm(torch.tanh(self.fusion(torch.cat((hidden[0], calendar_features),dim=1)))))

    def readout(self, z):
        if self.mode == "C1":
            return z
        u = torch.tanh(self.bottleneck(z))
        if self.mode == "C4":
            return torch.tanh(self.map(u)) @ self.expansion.T
        if self.mode == "A":
            return quantum_features(circuit(u, self.angles))
        if self.mode == "MLP":
            return self.map(u)
        return u

    def forward(self, history, calendar_features):
        return self.head(self.readout(self.encode(history, calendar_features)))

def pack(stage):
    cases = make_cases(stage)
    parts = {}
    for name in ("train","select","calibrate","test"):
        part = segment(cases,name)
        offsets = calendar().get_indexer(part.index)
        assert (offsets>=4*72).all()
        histories = stage[offsets[:,None] + np.arange(-288,1,4)]
        include = np.isfinite(histories).all(axis=1)
        ix = part.index[include]
        phase = 2*np.pi*ix.hour.to_numpy()/24
        years = ix.year
        years_start = pd.to_datetime(years.astype(str)+"-01-01",utc=True)
        next_start = pd.to_datetime((years+1).astype(str)+"-01-01",utc=True)
        fraction = 2*np.pi*np.asarray((ix-years_start)/(next_start-years_start))
        cal = np.column_stack((np.sin(phase), np.cos(phase), np.sin(fraction), np.cos(fraction)))
        parts[name] = (ix, histories[include], cal, part.target.to_numpy()[include])
    _, x, _, y = parts["train"]
    nx = (float(x.mean()), float(x.std()))
    ny = (float(y.mean()), float(y.std()))
    tensor = {}
    for name,(ix,x,c,y) in parts.items():
        tensor[name] = (ix, as_tensor(((x-nx[0])/nx[1])[:,:,None]), as_tensor(c),as_tensor((y-ny[0])/ny[1]),y)
    assert parts["train"][0].max()+pd.Timedelta(hours=24) < parts["select"][0].min()
    return tensor, nx, ny

def nll_raw(raw,y):
    location, logscale, shape = raw.unbind(-1)
    scale = 1e-4 + F.softplus(logscale)
    df = 2.1 + F.softplus(shape)
    return -torch.distributions.StudentT(df,location,scale).log_prob(y)

def np_parameters(raw, ny):
    output = np.asarray(raw, dtype=np.float64)
    return np.stack((output[:,0]*ny[1]+ny[0],
                     (1e-4+np.logaddexp(0,output[:,1]))*ny[1],
                     2.1+np.logaddexp(0,output[:,2])),axis=1)

def forecast_nll(parameters, y, scale_factor=1):
    loc, scale, df = parameters.T
    return -stats.t.logpdf(y,df,loc=loc,scale=scale*scale_factor)

def batched(model, part, encode=False):
    _,x,c,_,_ = part
    model.eval()
    method = model.encode if encode else model
    with torch.no_grad():
        return torch.cat([method(x[i:i+512],c[i:i+512]) for i in range(0,len(x),512)])

def fit_gru(mode,seed,parts,ny):
    model = GRUForecaster(mode,seed)
    op = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    _,x,c,y,_ = parts["train"]
    rng = np.random.default_rng(seed)
    traces = []
    best = (float("inf"),0,None)
    for step,b in enumerate(rng.integers(0,len(y),size=(600,128)),1):
        model.train()
        op.zero_grad(set_to_none=True)
        loss = nll_raw(model(x[b],c[b]),y[b]).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite fit for {mode}/{seed}/{step}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1)
        op.step()
        if step in CHECKPOINTS:
            raw = batched(model,parts["select"])
            pred = np_parameters(raw,ny)
            score = float(forecast_nll(pred,parts["select"][-1]).mean())
            traces.append({"mode":mode,"seed":seed,"updates":step,"selection_nll":score})
            if score < best[0]:
                best = (score,step,deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    print(f"{mode} seed {seed} | best {best[1]} | validation NLL {best[0]:.5f}",flush=True)
    return model, best[:2], traces

def bq_features(angles):
    state = torch.zeros((1,16),dtype=torch.complex64)
    state[:,0]=1
    for q in range(4):
        state = rotate_y(state,angles[q],q)
    for perm in CNOTS:
        state = state.index_select(1,perm)
    return quantum_features(state)[0]

def linear_head(z,w):
    return F.linear(z,w[:96].reshape(3,32),w[96:])

def fit_b(head,z_train,y_train,z_val,y_val,ny,mode,seed,basis):
    torch.manual_seed(seed)
    base = torch.cat((head.weight.detach().flatten(),head.bias.detach()))
    if mode=="B0":
        return base, None, []
    rms = base.square().mean().sqrt()
    best = (np.inf,None,None)
    traces = []
    batches = np.random.default_rng(seed).integers(0,len(y_train),size=(250,128))
    n = {"B4":4,"B8":8,"BQ":4}[mode]
    for scale in SCALES:
        v = nn.Parameter(torch.zeros(n))
        if mode=="BQ":
            v.data.uniform_(-0.1,0.1,generator=torch.Generator().manual_seed(seed))
        op = torch.optim.Adam([v],lr=0.02)
        def materialize():
            f = bq_features(v) if mode=="BQ" else v
            return base+(scale*rms)*(basis[:,:len(f)]@f)
        for b in batches:
            op.zero_grad(set_to_none=True)
            loss = nll_raw(linear_head(z_train[b],materialize()),y_train[b]).mean()
            loss.backward()
            op.step()
        with torch.no_grad():
            deployed = materialize().clone()
            explicit = F.linear(z_val,deployed[:96].view(3,32),deployed[96:])
            generated = linear_head(z_val,materialize())
            assert torch.equal(explicit,generated)
            score = float(forecast_nll(np_parameters(explicit,ny),y_val).mean())
        traces.append({"mode":mode,"seed":seed,"rho_multiplier":scale,"selection_nll":score})
        if score<best[0]:
            best = (score,scale,deployed)
    print(f"{mode} seed {seed} | rho multiplier {best[1]} | validation NLL {best[0]:.5f}",flush=True)
    return best[2],best[1],traces

def evaluate(predictions, parts, ny, selection):
    y_cal,y_test = parts["calibrate"][-1],parts["test"][-1]
    combined = pd.DataFrame({"target_ft":y_test},index=parts["test"][0])
    trials = []
    for mode, seed, raw_cal, raw_test in predictions:
        c = np_parameters(raw_cal,ny)
        t = np_parameters(raw_test,ny)
        opt = optimize.minimize_scalar(lambda logk: forecast_nll(c,y_cal,np.exp(logk)).mean(),
                                      bounds=(-2,2),method="bounded")
        assert opt.success
        k = float(np.exp(opt.x))
        scores = forecast_nll(t,y_test,k)
        loc, scale, df = t.T
        half_width = stats.t.ppf(0.90,df)*scale*k
        identity1 = nll_raw(raw_test[:96],parts["test"][3][:96]).numpy()+np.log(ny[1])
        identity2 = forecast_nll(t[:96],y_test[:96])
        assert np.max(np.abs(identity1-identity2))<1e-4
        combined[f"{mode}_{seed}_nll"] = scores
        combined[f"{mode}_{seed}_location_ft"] = loc
        trials.append({"mode":mode,"seed":seed,"selected_updates":selection.get((mode,seed),np.nan),
                       "calibration_scale":k,"nll":float(scores.mean()),"mae_ft":float(np.mean(np.abs(loc-y_test))),
                       "coverage80":float(np.mean(np.abs(loc-y_test)<=half_width)),"width80_ft":float(2*half_width.mean())})
    summary = pd.DataFrame(trials)
    summary.to_csv(OUT/"seed_metrics.csv",index=False)
    overall = summary.groupby("mode",sort=False)[["nll","mae_ft","coverage80","width80_ft"]].mean()
    overall.to_csv(OUT/"overall.csv")
    combined.to_csv(OUT/"predictions.csv.gz",compression={"method":"gzip","mtime":0})
    pairs = []
    for a,b in (("C3","C1"),("A","C1"),("A","C4"),("A","MLP"),("BQ","B8"),("BQ","B0")):
        if a not in overall.index or b not in overall.index:
            continue
        d = np.column_stack([combined[f"{a}_{s}_nll"]-combined[f"{b}_{s}_nll"] for s in SEEDS])
        pairs.append({"comparison":f"{a} minus {b}", "delta_nll":float(d.mean()),
                      "interval_14d":moving_blocks(combined.index,d.mean(axis=1),14),
                      "paired_seed_effects":d.mean(axis=0).tolist()})
    dump(OUT/"contrasts.json",pairs)
    print(overall.to_string(),flush=True)
    print(pairs,flush=True)

def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    t0 = monotonic()
    parts,nx,ny = pack(load_stage()[0])
    print({k:len(v[0]) for k,v in parts.items()},flush=True)
    models, selection, traces, val = {}, {}, [], {}
    for mode in ("C1","C3","C4","MLP","A"):
        if mode=="A" and val["C3"]-val["C1"]>0.10:
            break
        val[mode] = 0.0
        for seed in SEEDS:
            model, best, history = fit_gru(mode,seed,parts,ny)
            models[mode,seed] = model
            val[mode] += best[0]/len(SEEDS)
            selection[mode,seed] = best[1]
            traces.extend(history)
    gate = {"limit_nll":0.10,"delta_raw_validation_nll":val["C3"]-val["C1"],"a_ran":"A" in val}
    print("C3 validation gate",gate,flush=True)
    predictions = [(mode,seed,batched(model,parts["calibrate"]),batched(model,parts["test"])) for (mode,seed),model in models.items()]
    basis = ortho(99,8,31415)
    for seed in SEEDS:
        model = models["C1",seed]
        z = {name:batched(model,part,encode=True) for name,part in parts.items()}
        for mode in ("B0","B4","B8","BQ"):
            w, k, history = fit_b(model.head,z["train"],parts["train"][3],z["select"],parts["select"][-1],ny,mode,seed,basis)
            traces.extend(history)
            predictions.append((mode,seed,linear_head(z["calibrate"],w),linear_head(z["test"],w)))
    pd.DataFrame(traces).to_csv(OUT/"development.csv",index=False)
    dump(OUT/"design.json",{"issue_counts":{k:len(v[0]) for k,v in parts.items()},"input_center_scale":nx,
                             "output_center_scale":ny,"gate":gate,"raw_validation_nll":val,
                             "grus_parameter_counts":EXPECTED,"seeds":list(SEEDS)})
    evaluate(predictions,parts,ny,selection)
    print(f"Elapsed {monotonic()-t0:.1f} seconds",flush=True)

if __name__=="__main__":
    main()
