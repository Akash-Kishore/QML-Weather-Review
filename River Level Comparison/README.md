# Code and results

Material for the paper "Gains and losses of quantum machine learning for river level prediction: a controlled comparison with classical models".

Author: Akash Kishore, ORCID [0009-0005-8128-5355](https://orcid.org/0009-0005-8128-5355). Repository: https://github.com/Akash-Kishore/QML-Weather-Review. Archived copy: https://doi.org/10.5281/zenodo.25589811. Licenses: MIT for the code, CC BY 4.0 for the result files; `LICENSES.md` gives the details and the exceptions.

All quantum circuits were simulated on an ordinary computer. None was run on quantum hardware.

## Check the package

Install the packages in `requirements.txt` (Python 3.13), then run in this folder:

```
python -B run_checks.py
```

This works on a temporary copy (about 550 MB) and changes nothing in the folder. On our laptop it takes about two minutes. It

1. compares every file with `CHECKSUMS.sha256`;
2. compares the rules and the scoring code with the checksums stored before scoring;
3. rebuilds the result tables of all six experiments from the saved results, and compares them with the saved tables;
4. runs separately written programs that recompute the comparisons, and compares their differences and river counts with the saved tables;
5. recomputes every number used in the paper and compares it with `paper/numbers.csv`.

`python -B run_checks.py quick` does steps 1, 2 and 5 only.

On Zenodo, this folder is split into many small, ordinary zip files. Unpack all of them into the same place, and they fill one folder, `code-and-results`.

Some large files are stored in parts (`.part1`, `.part2` and so on): `experiments/fresh-rivers/features.npz` on GitHub, which takes no file above 100 MiB, and on Zenodo also `experiments/fresh-rivers/fresh_hourly.npz` and `experiments/new-rivers/new_hourly.npz`. `run_checks.py` reads the parts as they are. Run `python -B join_parts.py` once before you use the scripts of the experiments yourself.

## What is where

| Folder or file | Content |
| --- | --- |
| `experiments/RULES*.md` | Rules of each experiment, written before scoring |
| `experiments/RULES*.sha256`, `CODE-*.sha256` | Checksums stored before scoring |
| `experiments/DEVLOG.md` | Log of choices, events and checks |
| `experiments/*.py` | Code of the experiments and of the checks (`check_*`, `verify_*`) |
| `experiments/new-rivers` | River set A: levels, selection log, results of Experiments 2 and 3 |
| `experiments/fresh-rivers` | River set B: levels, inputs, selection log, results of Experiments 1 and 4 |
| `experiments/cost` | Rebuilt memories and results of Experiment 5 |
| `experiments/repeat` | Memories and scores of Experiment 6 |
| `experiments/pilot`, `experiments/dev-runs` | Pilot and trial runs on the eight development rivers |
| `paper/numbers.csv` | Every number used in the paper, with the result file it comes from |
| `paper/facts.py`, `check_numbers.py` | Recompute each number and compare it with the printed result |
| `paper/published.json` | Values taken from the cited papers, with page and exact words |
| `paper/figures.py` | Draws the figures |

## Which script gives which result

Run the commands in `experiments`. When the results are already there, each scoring command only rebuilds its table. To train again, give an empty output folder instead. The number after the folders (5, 6, 8 or 9) is the number of parallel processes; choose one that suits your computer. Recorded times are from the laptop described in Sect. 4.8 and depend on that number.

| In the paper | Command | Saved output | Recorded time |
| --- | --- | --- | --- |
| Table 4, Fig. 2 (Experiment 1) | `python -B exp1_final.py fresh-rivers/features.npz fresh-rivers/exp1 5` | `fresh-rivers/exp1.txt` | 4,252 s |
| Table 5, Fig. 3, set A (Experiment 2) | `python -B exp2.py new-rivers/new_hourly.npz new-rivers/exp2 5` | `new-rivers/exp2.txt` | 1,293 s |
| Table 6 (Experiment 3) | `python -B exp3.py new-rivers/new_hourly.npz new-rivers/exp3 6` | `new-rivers/exp3.txt` | 4,165 s |
| Table 7 (Experiment 4) | `python -B exp4_final.py fresh-rivers/features.npz fresh-rivers/exp4 9 1500` | `fresh-rivers/exp4.txt` | 2,241 s for the last 285 of 480 parts |
| Table 8, Fig. 4 (Experiment 5), step 1 | `python -B exp5_fit.py new-rivers/new_hourly.npz new-rivers/exp2 cost/fit 8` | `cost-fit.txt` | not recorded |
| Table 8, Fig. 4 (Experiment 5), step 2 | `python -B exp5.py cost/fit cost/out 8` | `cost.txt` | 79 s |
| Two-qubit gates (Sect. 5.4) | `python -B exp5_circuits.py cost/fit 8` | `cost-circuits.txt` | 16 s |
| Time per step (Sect. 5.4) | `python -B exp5_time.py forecast cost/fit` | `cost-time.txt` | not recorded |
| Table 5, Fig. 3, set B (Experiment 6), step 1 | `python -B exp6_fit.py fresh-rivers/fresh_hourly.npz repeat/original 8 original`, then the same with `wide` and `narrow` in both places | `repeat-*.txt` | 1,618, 826 and 836 s |
| Table 5, Fig. 3, set B (Experiment 6), step 2 | `python -B exp6.py fresh-rivers/fresh_hourly.npz repeat/original repeat/wide repeat/narrow cost/fit` | `repeat.txt` | not recorded |
| Free parameters (Sect. 4.4) | `python -B count_parameters.py` | `count_parameters.txt` | not recorded |

Table 1 rests on the cited papers. The numbers taken from them, with page and exact words, are in `paper/published.json`. Table 3 rests on `RULES-5.md` and the two sources named there. Table 9 sums up the results.

## Starting from the raw data

The river levels come from CAMELSH, version 6, file `Hourly2.zip` (4,176,462,827 bytes, md5 `8bab1c99329db3fa6b1b6cb464a2a573`), https://doi.org/10.5281/zenodo.16729675, license CC BY 4.0. The archive is not copied here. The levels of the 80 test rivers used in the paper are included in feet, converted from the archive's meters. With the archive in place:

```
python -I -B choose.py Hourly2.zip OUT 8 water_level 3.280839895
python -I -B choose_final.py Hourly2.zip OUT2
python -I -B exp6_data.py Hourly2.zip OUT3.npz
```

The first command selects river set A, the second selects river set B and builds its inputs, and the third reads the levels of set B. Compare the results with `new-rivers` and `fresh-rivers`.

## Not included

- The CAMELSH archive (see above).
- The texts of the cited papers, which are under copyright. `facts.py` therefore reads the published values from `published.json` and says so. With the texts in `paper/sources`, it would also look for the exact words on the stated page.
- The levels of the eight development rivers, which belong to earlier unpublished work of the author. The scripts that read them (`rivers.py`, `dev_series.py`, `exp1.py`, `exp1_wide.py`, `exp4.py`, `check_exp3.py`, `verify_units_time.py` and `pilot/*.py`) are here to be read; their saved results are included.
- The text of the paper. On GitHub it is in the folder `manuscript`; the Zenodo copy does not hold it.

The dates of the files and the log show the order of events. They were not lodged with a public registry.
