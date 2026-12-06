# Offline flood event library

The evidence supports further investment in **classical analyst retrieval and better event coverage**. At three cases per review, normalized hydrograph matching retrieved a shared verified forecast-error signature in 19 of 30 De Witt review slots. A random selection from the same earlier archive would average 10.2 of 30. The fixed HQCNN showed no gain over raw matching. Forecast transfer remains gated on independent flood counts.

## Verified archive and event evidence

The dataset contains **120 episode records** across four local forecast points, each linked to a mainstem upstream gage. It includes 28 observed flood episodes, 3 verified false river-guidance signals and 89 quiet controls. Records retain coverage failures and ambiguous cases. Twenty Cedar Rapids episodes qualified as the frozen analogue library. Fort Dodge reproduced its archived **17.12 ft** June 2024 crest and stayed outside development and held-out scoring. The earlier Fort Dodge weighting pilot favored the CNOT-free arm on observed Brier loss. HQCNN's harder-positive ranking had better average precision than matched Fourier but fell below prevalence, and its paired forecast Brier contrast against Fourier spanned zero. [Event data](data/library/events.json) · [Prior pilot results](../Offline%20Flood%20Learning/research-note.md)

IEM's processed archive preserved NOAA/NWS river-guidance issue and valid times. The audit found 10,434 guidance points at 18–30 h across the downloaded seasons, with 1,736 verified point pairs inside the event review windows. Correctionville returned empty guidance responses for the 2021, 2022, 2023 and 2025 acquisition seasons. Wapsipinicon at De Witt was added before scoring because all five proposed test seasons returned archived guidance and Anamosa supplied upstream stage. Cedar River 2021–2025 provides a same-basin chronological check. Storm proxies link active windows within seven days across basins. The count is a conservative estimate based on timing and connected reaches. [Coverage by site and year](data/library/archive_coverage.csv) · [Frozen splits and exclusions](data/library/split_record.json) · [IEM archive](https://mesonet.agron.iastate.edu/request/hml.php)

The archive can verify a dated river-guidance error. A false guidance case requires at least one matched above-threshold forecast, a below-threshold peak in the approved local record, and sufficient observation coverage. Gauge collection and archive modification timestamps do not establish first availability. HML issue timestamps identify the product version used in the diagnosis. Downstream receipt, internal model build, and official warning issuance and delivery remain unverified. An archive gap requires separate telemetry evidence before assigning an outage. An upstream rise preceding a local rise establishes a measured sequence, with the underlying mechanism unresolved. [Source manifests](data/raw/provenance.json) · [Observed guidance pairs](data/library/guidance_pairs.csv.gz) · [NOAA NWPS archive limits](https://water.noaa.gov/about/api)

The precipitation audit verifies five dated HRRR accumulation fields, the decoded initialization and valid times, and coverage of the named gages inside the forecast grid. It also checks the matching-date 24-hour Stage IV CONUS files, whose bounds are 12 UTC to 12 UTC. For the De Witt episode beginning June 29, 2024, the July 2 regional storm report lists **1.25 inches at De Witt** as retrospective context. These probes do not provide enough matched basin rainfall to label a quantitative rainfall mismatch or assign it as a cause. Later stage, Stage IV, reports, and weather fields with unverified receipt never entered a simulated forecast. [Precipitation audit](data/precipitation_audit.json) · [NWS July 2 report](https://www.weather.gov/dvn/summary_07022024) · [NOAA HRRR archive](https://registry.opendata.aws/noaa-hrrr-pds/) · [USGS June 2024 investigation](https://pubs.usgs.gov/publication/ofr20261066/full)

## Retrieval results

Of 28 eligible De Witt queries, 10 had a verified tag represented in the earlier Cedar library. Tags can coexist and are assigned by paired evidence on distinct issues. Three De Witt queries could test `underforecast`, eight could test `overforecast`, and zero could test `false_guidance_signal` specifically. The two false guidance cases contributed to the any-signature metric through shared overforecast tags. Later Cedar and Little Sioux each had one answerable query, limiting the evidence for basin-to-basin stability.

| De Witt arm | Precision at 3 | Recall at 3 | Offline time (s) |
|---|---:|---:|---:|
| Random selection, expected | 0.340 | 0.150 | — |
| Stage extrapolation residual rule | 0.600 | 0.264 | 0.063 |
| Normalized raw matching | 0.633 | 0.279 | 0.015 |
| Dynamic time warping | 0.633 | 0.279 | 0.476 |
| Tuned classical similarity | 0.633 | 0.279 | 0.101 |
| Matched Fourier, three-seed mean | 0.667 | 0.294 | 0.024–0.026 |
| CNOT-free, three-seed mean | 0.489 | 0.217 | 0.100–0.109 |
| HQCNN simulator, three-seed mean | 0.556 | 0.244 | 0.108–0.142 |
| Exact classical HQCNN, three-seed mean | 0.556 | 0.244 | 0.632–0.694 |

Development tuning used six answerable leave-forward queries. Raw matching tied DTW and their blend, and the frozen tie rule chose raw. Matched Fourier produced the highest individual score at seed 11. Its paired precision gain over raw was +0.167 with a storm-group bootstrap interval of [0.000, 0.333]. Across seeds Fourier precision ranged from 0.533 to 0.800. Raw precision was 0.667 for `overforecast` and 0.444 for `underforecast`. This is evidence that hydrograph similarity can help find recurring guidance errors in this archive. Stronger representations did not meet the predeclared promotion rule. End-to-end local offline processing took 35.8 s including 31.4 s for building the library, with timings for the complete cohort and two CPU threads. The smaller arm timings include scaling, each method's input processing and retrieval, with setup included in preprocessing. [Full metrics by method, basin, tag and seed](results/retrieval_metrics.csv) · [Paired intervals](results/retrieval_summary.json) · [Timing table](results/offline_timing.csv)

The exact classical expansion reproduced HQCNN readouts within **2.34 × 10⁻¹⁵** and returned all **138** identical three-case review lists across seeds. Independent verification recomputed 384 metric values from saved rankings, checked every scoreable review list and recomputed the forecast-error tag conditions from the saved pairs. The repeat matched eight data and result artifacts. CPU simulator timings do not establish hardware speed. [Verification](results/verification.json)

## Dated cases for analyst review

| Query | What happened at three reviews |
|---|---|
| De Witt, 10 March 2021 | Raw matching found three earlier Cedar overforecasts, starting with 25 May 2019. All three also contained underforecast errors in other issue cycles. |
| De Witt, 29 June 2024 | Raw matching recovered just one earlier shared overforecast signature. A similar local stage trajectory can still have different forecast errors. |
| De Witt, 23 April 2022 | Archived guidance crossed 11 ft, with an approved observed maximum of 9.48 ft in the verification window. The archive offered one broad overforecast match in the first three, and zero prior verified false-guidance matches in the entire library. |
| De Witt, 3 April 2024 | Distinct forecast issues support both a material underforecast and a material overforecast. The combined tag is a reason to inspect the archived issuance sequence before attributing a cause. |

[Review figure](results/retrieval_cases.png) · [Dated candidate lists and supporting evidence](results/retrieval_examples.json)

## Forecast transfer and investment decision

Cedar 2019–2020 supplied **3** eligible independent positive calibration groups against the frozen minimum of **8**. De Witt 2021–2025 supplied **12** against **15**, and Little Sioux supplied one. The gate was evaluated before retrieval scoring. There are no candidate forecast scores, changed weights, live latency measurements or inferred warning actions from this study. The classical incumbent is the reference. The next eligible transfer test changes episode weights only and uses the same classical input, model, calibration procedure and workload budget for the frozen incumbent, recalibration, ordinary refit, classical error weighting and representation weighting. [Forecast eligibility](results/forecast_eligibility.json) · [Transfer and release protocol](protocol.md)

Invest first in more dated false guidance cases, full as-issued forecast and receipt archives, and a timed analyst review of the raw matching shortlist. Archive each issue and input vintage, review material events after labels mature, check receipt coverage monthly and assess calibration and drift each season. Promote a classical candidate only after a shadow test at matched workload and held-out gains without loss of detection, actionable lead or availability. Preserve the incumbent for rollback. Pursue a further quantum experiment only after a wider frozen study shows a reproducible review or forecast advantage over tuned classical comparisons, including the exact circuit equivalent, at measured comparable cost. Relational distillation additionally needs a teacher with a demonstrated information or skill advantage.
