# Reproduce the two-gage river-stage hindcast

This bundle is self-contained for computational reproduction from the included USGS snapshots. The manifests in the data folders record station identifiers, annual URLs, and archive checksums. The snapshots contain public USGS records and provider metadata. The three protocol files distinguish the primary comparisons and the exploratory checks.

## Environment

The analysis ran on CPU with Python 3.13.18, NumPy 2.1.3, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, and PyTorch 2.14.0+cpu. The scripts also use requests, matplotlib, joblib, and threadpoolctl. For an exact numerical replay, match the reported versions and consult the fit_selection.json file. Device or library changes may produce small floating-point differences.

## Run from the extracted folder

The snapshot files are included. Preserve the supplied files to reproduce the same approved archive vintage. To retrieve the records again, run download_usgs.py for Cedar Rapids and pass --site iowa-city for Iowa City. A new download may include provider revisions.

Create the work, results, and manuscript folders if they do not exist. Run these commands in order.

    python hindcast_data.py
    python run_hindcast.py
    python replicate_iowa_city.py
    python diagnostics.py --site cedar-rapids
    python diagnostics.py --site iowa-city
    python native_cadence_sensitivity.py
    python make_figures.py

The fitting script writes model selections and weights before test scoring. The exploratory diagnostics reuse caches built locally by the preceding fitting scripts. The bundle contains the fitted feature-map weights in NumPy format.

In each results folder, overall_metrics.csv contains headline scores and primary_contrast.json records paired effects, seed estimates, and block intervals. The compressed held-out predictions provide targets, coverage counts, and each matched seed prediction on common hourly issues. Data audits, sensitivity results, and measurement-shot comparisons accompany them.

The manuscript source ZIP contains the main TeX, generated table inputs, and vector figures. Compile manuscript.tex from its own directory. The PDF draft was compiled locally with Tectonic.

## Proposal pilot

After reproducing the primary feature-map hindcast, run these commands.

    python proposal_pilot.py
    python proposal_a_diagnostic.py
    python proposal_shot.py
    python summarize_proposal.py

The third command scores simulated shots in the gated main run if its gate passes. For the archived run the gate stopped Candidate A, and the preceding diagnostic command independently fits and scores it, including simulated shots. The proposal_pilot_protocol.md documents the gate and separately identifies the ungated run. All pilot inputs are from the bundled Cedar Rapids snapshots. Results and development choices are under results/proposal_pilot. Its ungated_a folder contains the separate circuit diagnostic.
