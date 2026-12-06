"""Create manuscript tables and three vector figures from archived model outputs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hindcast_data import RESULTS, ROOT

OUT = ROOT/"manuscript"
SITES = (("Cedar", RESULTS, "Cedar Rapids"), ("Iowa", RESULTS/"iowa_city", "Iowa City"))
LABELS = {"current_persistence":"Current-stage persistence", "trailing_max":"Trailing 24-h maximum",
          "ridge":"Ridge residual regression", "hist_gradient_boosting":"Histogram gradient boosting",
          "fourier":"Fourier feature map", "ideal_quantum":"Four-qubit feature map"}
COLORS = {"Cedar":"#165d75","Iowa":"#a04c30","fourier":"#165d75","ideal_quantum":"#a04c30"}
plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#40464b", "axes.labelcolor":"#21282b",
                     "xtick.color":"#303337","ytick.color":"#303337","font.family":"DejaVu Sans",
                     "pdf.fonttype":42, "figure.dpi":140})

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def n(value):
    return format(int(value), ",")

def f(value, digits=3):
    return format(value, f".{digits}f")

def tex_rows(filename, rows):
    name = filename.split("_")[0] + "rows"
    content = "".join(
        row if isinstance(row, str) else " & ".join(map(str, row)) + r" \\" + "\n" for row in rows
    )
    slash = chr(92)
    (OUT/filename).write_text(f"{slash}newcommand{{{slash}{name}}}{{{content}}}\n", encoding="utf-8")

def save(fig, name):
    fig.savefig(OUT/f"{name}.pdf", bbox_inches="tight", facecolor="white", pad_inches=0.10)
    plt.close(fig)

def main():
    measures = {}
    macro = {}
    metrics_table, sensitivity_table, shot_table, ablation_table = [], [], [], []
    labels = {"midnight_UTC":"One issue daily at 00 UTC", "high_stage":"High stage",
              "aligned_no_delay":"Common issues, no delay", "aligned_one_hour_delay":"One-hour delay on common issues",
              "coverage_87_of_96":"90 percent completeness", "coverage_44_of_48":"90 percent completeness",
              "coverage_95_of_96":"98 percent completeness", "coverage_48_of_48":"98 percent completeness"}
    for code, folder, name in SITES:
        qa = read(folder/"data_audit.json")
        result = read(folder/"primary_contrast.json")
        overall = pd.read_csv(folder/"overall_metrics.csv").set_index("model")
        sens = pd.read_csv(folder/"sensitivity_metrics.csv")
        shots = pd.read_csv(folder/"shot_sensitivity.csv")
        tests = pd.read_csv(folder/"heldout_predictions.csv.gz", parse_dates=["issue"]).set_index("issue")
        delta = np.abs(tests[[f"ideal_quantum_{x}" for x in result["seeds"]]].to_numpy()-tests.target.to_numpy()[:,None])
        delta -= np.abs(tests[[f"fourier_{x}" for x in result["seeds"]]].to_numpy()-tests.target.to_numpy()[:,None])
        assert np.isclose(delta.mean(), result["point_estimate_ft"], atol=1e-12)
        assert np.allclose(delta.mean(axis=0), result["seed_estimates_ft"], atol=1e-12)
        assert result["issues"] == len(tests) == qa["segments"]["test"]["issues"]
        measures[code] = {"qa":qa,"result":result,"sens":sens,"tests":tests}
        point = result["point_estimate_ft"]
        lo, hi = result["intervals_ft"]["14"]
        mac = {k:n(v) for k,v in {
            "Raw":qa["raw_rows"],"Valid":qa["valid_slots"],"Expected":qa["expected_slots"],
            "OffGrid":qa["off_grid"],"Train":qa["segments"]["train"]["issues"],
            "Select":qa["segments"]["select"]["issues"],"Cal":qa["segments"]["calibrate"]["issues"],
            "Test":qa["segments"]["test"]["issues"],"HighN":result["high_stage_issues"],
            "Episodes":result["high_stage_episodes"],"Daily":shots["issues"].iloc[0],
        }.items()}
        mac.update({"Delta":f(point,4),"Lower":f(lo,4),"Upper":f(hi,4),
                    "Rel":f(point/overall.loc["fourier","mae_ft"]*100,1), "HighFt":f(result["high_stage_threshold_ft"],2),
                    "FourierMAE":f(overall.loc["fourier","mae_ft"]), "QuantumMAE":f(overall.loc["ideal_quantum","mae_ft"]),
                    "PersistenceMAE":f(overall.loc["current_persistence","mae_ft"])})
        macro.update({code+k:v for k,v in mac.items()})
        metrics_table.extend(
            [[name if j==0 else "", LABELS[model], f(row.mae_ft), f(row.rmse_ft), f(row.wis_ft),
              f(row.coverage80*100,1), f(row.width80_ft)]
              for j,(model,row) in enumerate(overall.iterrows())]
        )
        metrics_table.append("\\addlinespace[2pt]\n")
        wide = sens.pivot(index="subset",columns="model",values="mae_ft")
        for subset in labels:
            if subset in wide.index:
                vals = wide.loc[subset]
                num = sens.loc[sens.subset==subset,"issues"].iloc[0]
                sensitivity_table.append([name, labels[subset], n(num), f(vals["current_persistence"]),
                                          f(vals["fourier"]), f(vals["ideal_quantum"])])
        for row in shots.itertuples():
            shot_table.append([name if row.shots_per_basis==128 else "", row.shots_per_basis, f(row.ideal_mae_ft),
                               f(row.shot_mae_ft), f(row.mean_absolute_prediction_change_ft)])
        ablation = pd.read_csv(folder/"exploratory_ablation.csv")
        for row in ablation.itertuples():
            ablation_table.append([name, "Fourier, 1,200 updates" if row.variant.startswith("fourier") else "Circuit with CNOTs omitted",
                f(row.variant_mae_ft), f(row.delta_mae_ft,4),
                "$["+f(row.lower95_ft,4)+", "+f(row.upper95_ft,4)+"]$"])
    fine = read(RESULTS/"iowa_city"/"native_cadence_sensitivity.json")
    macro.update({"IowaExtraPeakN":n(fine["changed_targets"]), "IowaExtraMean":f(fine["mean_peak_change_ft"],4),
                  "IowaExtraMax":f(fine["max_peak_change_ft"]), "IowaExtraDelta":f(fine["ideal_minus_fourier_mae_ft"],4)})
    text = "".join(r"\newcommand{\%s}{%s}" %(key,val)+"\n" for key,val in macro.items())
    (OUT/"numbers.tex").write_text(text,encoding="utf-8")
    tex_rows("metrics_rows.tex", metrics_table[:-1])
    tex_rows("sensitivity_rows.tex", sensitivity_table)
    tex_rows("shot_rows.tex", shot_table)
    tex_rows("ablation_rows.tex", ablation_table)

    fig, ax = plt.subplots(figsize=(7.2,2.8),layout="constrained")
    years = np.arange(2008,2026)
    x = np.arange(len(years))
    for code, _, name in SITES:
        coverage = measures[code]["qa"]["per_year"]
        values = [100*d["usable_slots"]/d["expected_slots"] for d in coverage.values()]
        ax.plot(x,values,marker="o",ms=3.5,lw=1.6,label=name,color=COLORS[code])
    windows = ((-.5,9.5,"Train", "#eef3f5"),(9.5,11.5,"Select","#f8efdf"),(11.5,12.5,"Calibrate","#eaf3e9"),(12.5,17.5,"Test","#f5ebed"))
    for lo,hi,label,color in windows:
        ax.axvspan(lo,hi,color=color,zorder=-1)
        ax.text((lo+hi)/2,72.3,label,ha="center",va="center",fontsize=9)
    ax.set(xlim=(-.5,17.5),ylim=(69,102),ylabel="Approved grid coverage (%)",
           xticks=x[::2],xticklabels=years[::2])
    ax.grid(axis="y",alpha=.22)
    ax.legend(frameon=False,loc="lower right",bbox_to_anchor=(1,0.18),ncols=2)
    save(fig,"data_coverage")

    fig, ax = plt.subplots(figsize=(7.2,3.35),layout="constrained")
    ax.axvline(0,color="#636970",lw=1.1,linestyle="--")
    for j,(code,_,name) in enumerate(SITES):
        result = measures[code]["result"]
        point = result["point_estimate_ft"]
        for b,k in enumerate((7,14,28)):
            y = 6-j*4-b
            lo,hi = result["intervals_ft"][str(k)]
            ax.hlines(y,lo,hi,color=COLORS[code],lw=2.2 if k==14 else 1.25)
            ax.plot(point,y,marker="o",ms=6 if k==14 else 4,
                    markerfacecolor=COLORS[code] if k==14 else "white",color=COLORS[code])
    ax.set(yticks=[6,5,4,2,1,0],yticklabels=["Cedar Rapids, 7 d","14 d","28 d","Iowa City, 7 d","14 d","28 d"],
           ylim=(-.5,6.5),xlim=(-.001,.015),xlabel="Four-qubit MAE minus Fourier MAE (ft)")
    ax.grid(axis="x",alpha=.22)
    save(fig,"paired_contrast")

    fig, axs = plt.subplots(1,2,figsize=(7.4,2.65),layout="constrained")
    for ax,(code,_,name) in zip(axs,SITES):
        sens = measures[code]["sens"]
        year = sens.loc[sens["subset"].isin([str(x) for x in range(2021,2026)])]
        for model,legend,col,linestyle in [
            ("current_persistence","Persistence","#676e73","--"),
            ("fourier","Fourier",COLORS["fourier"],"-"),
            ("ideal_quantum","Four-qubit",COLORS["ideal_quantum"],"-")]:
            vals = year.loc[year.model==model]
            ax.plot(vals.subset.astype(int),vals.mae_ft,marker="o",ms=3.7,lw=1.4,label=legend,c=col,ls=linestyle)
        ax.set(title=name,xticks=list(range(2021,2026)),ylim=(.065,.205))
        ax.grid(axis="y",alpha=.22)
    axs[0].set_ylabel("Mean absolute error (ft)")
    axs[1].legend(frameon=False,fontsize=8,loc="upper left")
    save(fig,"annual_errors")

if __name__ == "__main__":
    main()
