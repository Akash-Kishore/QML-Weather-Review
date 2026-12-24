# Which license covers what

These licenses cover this folder only.

| Material | License |
| --- | --- |
| Code (`*.py`, `*.sh`) | MIT License, see `LICENSE` |
| Rules, logs, checksums and result files | Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ |
| Levels of the 80 test rivers (`new-rivers/new_hourly.npz`, `fresh-rivers/fresh_hourly.npz`) and the inputs built from them (`fresh-rivers/features.npz`) | CC BY 4.0, from CAMELSH (see below) |
| Text and figures of the paper (folder `manuscript` on GitHub; not in the Zenodo copy) | All rights reserved until the author signs a publishing agreement |
| Short quotations in `paper/published.json` | They belong to the cited papers |

## Source of the river levels

Tran, Vinh Ngoc: CAMELSH: A Large-Sample Hourly Hydrometeorological Dataset and Attributes at Watershed-Scale for Contiguous United States. Zenodo, https://doi.org/10.5281/zenodo.16729675, released under CC BY 4.0.

Changes made here: 80 gauges were selected, the water level was kept, and the values were converted from meters to feet.
