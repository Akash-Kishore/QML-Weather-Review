"""Verify and typeset the proposal pilot in the principal manuscript."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from hindcast_data import ROOT
from proposal_pilot import OUT, SEEDS

DRAFT = ROOT / "manuscript"

def n(value):
    return f"{value:,}"

def ordinal(value):
    return f"{value:+.4f}"

def interval(row):
    return f"{row['interval_14d'][0]:.4f} to {row['interval_14d'][1]:.4f}"

def main():
    design = json.loads((OUT/"design.json").read_text(encoding="utf-8"))
    contrasts = {x["comparison"]: x for x in json.loads((OUT/"contrasts.json").read_text(encoding="utf-8"))}
    scores = pd.read_csv(OUT/"overall.csv",index_col="mode")
    fitted = pd.read_csv(OUT/"predictions.csv.gz")
    assert fitted["issue"].is_unique and len(fitted) == design["issue_counts"]["test"]
    gate = design["gate"]
    diagnostic = OUT/"ungated_a"
    if not gate["a_ran"]:
        diag_preds = pd.read_csv(diagnostic/"predictions.csv.gz")
        pd.testing.assert_series_equal(diag_preds["issue"], fitted["issue"])
        np.testing.assert_allclose(diag_preds.target_ft,fitted.target_ft,rtol=0,atol=1e-12)
        fitted = pd.concat([fitted,diag_preds.drop(columns=["issue","target_ft"])],axis=1)
        scores = pd.concat([scores,pd.read_csv(diagnostic/"overall.csv",index_col="mode")])
        contrasts.update({x["comparison"]:x for x in json.loads((diagnostic/"contrasts.json").read_text(encoding="utf-8"))})
    for mode, row in scores.iterrows():
        losses = fitted[[f"{mode}_{i}_nll" for i in SEEDS]].to_numpy()
        centers = fitted[[f"{mode}_{i}_location_ft" for i in SEEDS]].to_numpy()
        assert abs(losses.mean() - row.nll) < 1e-12
        assert abs(np.abs(centers-fitted.target_ft.to_numpy()[:,None]).mean() - row.mae_ft) < 1e-12
    for key, item in contrasts.items():
        a,b=key.split(" minus ")
        calc=np.column_stack([fitted[f"{a}_{s}_nll"]-fitted[f"{b}_{s}_nll"] for s in SEEDS])
        assert abs(calc.mean()-item["delta_nll"])<1e-12
    assert np.max(np.abs(scores.loc["C1"]-scores.loc["B0"])) < 1e-6

    cols = {"C1":("C1, full GRU","4,707"),"C3":("C3, four-feature head","4,755"),
            "C4":("C4, matched classical map","4,783"),"A":("A, four-qubit feature map","4,783"),
            "MLP":("MLP capacity control","4,879"),"B0":("B0, frozen reference","0"),
            "B4":("B4, four coefficients","4"),"B8":("B8, eight coefficients","8"),
            "BQ":("BQ, four-angle adapter","4")}
    if not gate["a_ran"]:
        cols["A"] = ("A, ungated circuit diagnostic","4,783")
    all_rows = []
    order = ["C1","C3","C4","MLP","A","B0","B4","B8","BQ"]
    for mode in order:
        if mode not in scores.index:
            continue
        if mode == "B0":
            all_rows.append(r"\midrule")
        row=scores.loc[mode]
        name,count=cols[mode]
        all_rows.append(f"{name} & {count} & {row.nll:.4f} & {row.mae_ft:.3f} & {100*row.coverage80:.1f} & {row.width80_ft:.3f} "+r"\\")
    defs = {
        "PilotN":n(design["issue_counts"]["test"]),
        "PilotFit":n(design["issue_counts"]["train"]),
        "PilotSelect":n(design["issue_counts"]["select"]),
        "PilotCal":n(design["issue_counts"]["calibrate"]),
        "PilotGate":ordinal(gate["delta_raw_validation_nll"]),
        "PilotBQ":ordinal(contrasts["BQ minus B8"]["delta_nll"]),
        "PilotBQInterval":interval(contrasts["BQ minus B8"]),
        "PilotRows":"\n"+"\n".join(all_rows)+"\n",
    }
    x,y = contrasts["A minus C1"], contrasts["A minus C4"]
    c3 = contrasts["C3 minus C1"]
    b0 = contrasts["BQ minus B0"]
    defs.update({"PilotACOne":ordinal(x["delta_nll"]),"PilotACOneInterval":interval(x),
                 "PilotACFour":ordinal(y["delta_nll"]),"PilotACFourInterval":interval(y),
                 "PilotCThreeTest":ordinal(c3["delta_nll"]),"PilotCThreeInterval":interval(c3),
                 "PilotBQZero":ordinal(b0["delta_nll"]),"PilotBQZeroInterval":interval(b0)})
    shot_path=(OUT if gate["a_ran"] else diagnostic)/"shot_sensitivity.csv"
    shot=pd.read_csv(shot_path)
    assert len(shot)==len(SEEDS) and shot.issues.nunique()==1
    defs.update({"PilotShotN":n(shot.issues.iloc[0]),
                 "PilotShotDelta":ordinal((shot.shot_nll-shot.ideal_nll).mean()),
                 "PilotShotLoc":f"{shot.mean_location_change_ft.mean():.3f}"})
    if gate["a_ran"]:
        defs["PilotAbstract"] = r"A follow-up Cedar Rapids pilot of the proposed Student-$t$ GRU estimated circuit-minus-matched-classical NLL of \PilotACFour{} nats."
        first = r"The average raw validation C3-minus-C1 difference of \PilotGate{} nats cleared the pilot's \(+0.10\)-nat engineering gate."
        description = "In the gated pilot"
    else:
        defs["PilotAbstract"] = r"A follow-up Cedar Rapids GRU pilot missed its validation compression gate. In a separate diagnostic, the circuit-minus-classical difference in mean negative log likelihood was \PilotACFour{} nats."
        first = r"""The average raw validation C3-minus-C1 difference was \PilotGate{} nats, above the \(+0.10\)-nat pilot tolerance. The gate stopped Candidate A. To see how the circuit behaved despite that result, we fit it separately at the same budget and scored it as an ungated diagnostic."""
        description = "In that diagnostic"
    defs["PilotFindings"] = first + " " + description + r""", calibrated A minus C1 was \PilotACOne{} nats (14-day block interval \PilotACOneInterval{}), and A minus C4 was \PilotACFour{} nats (\PilotACFourInterval{}). Calibrated C3 minus C1 was \PilotCThreeTest{} nats on test (\PilotCThreeInterval{}). The validation gate and calibrated test contrast answer different questions. The small run and reused evaluation years constrain generalization and practical conclusions.

On the \PilotShotN{} once-daily issues, replacing ideal readouts with 256 simulated shots per basis changed Candidate A's mean calibrated NLL by \PilotShotDelta{} nats relative to its exact forecasts. The mean absolute change in predicted location was \PilotShotLoc{} ft. The diagnostic preserved exact-trained weights and calibration."""
    contents = "".join("\\newcommand{\\"+key+"}{"+value+"}\n" for key,value in defs.items())
    (DRAFT/"proposal_numbers.tex").write_text(contents,encoding="utf-8")
    print("Verified proposal pilot scores and paired contrasts, then wrote the manuscript tables.")

if __name__=="__main__":
    main()
