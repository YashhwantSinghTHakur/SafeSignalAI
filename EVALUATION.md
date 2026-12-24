# SafeSignal AI · Real incident evaluation

The saved model version is `traffic-impact-v5-dd82c62730`. Both classifiers use report text alone. The severity output estimates the impact of a crash on traffic. It has no validation for personal injury, response priority or non-crash incidents.

## Held-out results

| Task | Training | Validation | Validation accuracy | Test | Test accuracy | Majority accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Category | 37,627 | 8,093 | 99.98% | 8,108 | 99.96% | 81.50% | 0.992 |
| Traffic impact, base training count | 30,504 | 6,559 | 82.73% | 6,619 | 82.23% | 81.63% | 0.610 |

Counts are unique normalized description and label pairs. The two new binary classifiers each train on 39,639 pairs, including 11,535 supplemental pairs. The original severity and category tasks share crash reports.

### Severity comparison

| Sample | Reports | Medium labeled High | High recall | Critical recall | False Critical | Accuracy | Always Medium |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original v4 | 6,619 | 517 | 44.83% | 89.84% | 120 | 82.16% | 81.63% |
| Original v5 | 6,619 | 514 | 45.10% | 89.84% | 120 | 82.23% | 81.63% |
| Reserved v4 | 31,639 | 3,808 | 37.54% | 98.40% | 281 | 77.71% | 63.47% |
| Reserved v5 | 31,639 | 3,739 | 38.34% | 98.40% | 281 | 78.04% | 63.47% |
| New v4 | 3,077 | 262 | 43.63% | 95.44% | 56 | 78.88% | 68.90% |
| New v5 | 3,077 | 258 | 46.46% | 95.44% | 56 | 79.33% | 68.90% |

The original and reserved results informed threshold adjustments during development. Treat these as regression benchmarks. On the original test, 37 Medium reports moved out of High and 34 moved in. High detections rose by two overall, with 11 gained and nine lost. The model still misses more than half of High events. Critical and Low predictions cannot change under the new rule.

The new test used unseen description groups after the decision settings were fixed. Medium errors fell by four out of 2,120 Medium reports, and 164 of 353 High reports were identified, up from 154. These are modest differences and do not establish generalization across regions or reporting systems. The same 2,473 Medium and High cases considered alone scored 78.45% versus 77.88% for v4 and 85.73% for always selecting Medium. That diagnostic excludes all Low and Critical reports and overlaps the new test.

### Decision rule and data split

Version 5 preserves the v4 four-class logistic model and its closure-sensitive Critical thresholds. Only Medium and High calls are reconsidered. Two logistic classifiers with C = 0.5 learn from binary word unigrams and bigrams. One includes closure and report boundary markers. The other includes route abbreviations, exit number lengths and token counts. For each classifier we add 1 and half the log of the base model’s weighted High-to-Medium score ratio to its decision function. Both adjusted margins must exceed 0.25 to promote a case or fall below −0.30 to downgrade it. Otherwise v4 stands. The app shows the uncalibrated base score for the chosen label.

We tried single classifiers, character features and weighting by report frequency. A first candidate lost 11 High detections on the original test. The final two-model rule reduced Medium errors from 488 to 483 on the original validation sample and from 247 to 237 on supplemental validation. High detections rose from 275 to 278 and from 150 to 152 respectively. Training aborts if these error and recall comparisons regress or original validation accuracy falls to the majority baseline.

Ten extra 2 MB windows from the same US-Accidents file supplied the supplemental data. [Source offsets](sources.py) and [group exclusions](boundary.py) are reproducible. New rows sharing a number-normalized description with either existing crash sample were excluded. The same deterministic partition function assigns remaining groups. Only Medium and High labels were used for supplemental training and validation. The new test includes all four labels. The reserved comparison sample contains no Low events. See [current results](evaluation.json), [additional checks](impact_check.json), [prior test](evaluation_v4.json) and [prior reserved check](impact_check_v4.json).

### Original test errors

Rows show recorded impact and columns show predicted impact.

| Recorded | Low | Medium | High | Critical | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low | 29 | 66 | 11 | 1 | 27.1% |
| Medium | 32 | 4,742 | 514 | 115 | 87.8% |
| High | 11 | 383 | 327 | 4 | 45.1% |
| Critical | 1 | 21 | 17 | 345 | 89.8% |

The model underestimated 465 cases and overestimated 711, including 33 underestimates and 127 overestimates of at least two levels. Mean absolute error was 0.202 levels.

### Category limitations

The model correctly classified 6,607/6,608 collisions, 51/51 stalled vehicles, 43/45 hazards and 1,404/1,404 congestion reports. The sources use distinctive templates, two classes come exclusively from Calgary, and weak labels are often evident in the wording. This measures agreement with the dataset construction process. It cannot establish performance on independently labeled operator reports. For example, the fitted model classified the short phrase "Heavy congestion" as Collision.

A diagnostic masking the Calgary rule keywords across the test set reduced macro F1 to 0.946 and stalled vehicle recall to 40/51. This diagnostic still retains source and template cues. Before any operational use, collect independent operator labels across all categories and test on new regions and later dates.

## Sources and selection

* [US-Accidents by Moosavi et al.](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents), [December 2021 mirror](https://huggingface.co/datasets/nateraw/us-accidents). Used 64,566 complete CSV records from 11 fixed byte windows totaling 25 MB. Each crash contributes Collision and its original severity from 1 through 4 mapped in ascending order to Low, Medium, High and Critical. Records include templated, sometimes vague traffic notices.
* [US Traffic Congestions by Sobhan Moosavi](https://www.kaggle.com/datasets/sobhanmoosavi/us-traffic-congestions-2016-2022). Used 10,562 records from the first 4 MB of the decompressed CSV as Congestion. Its severity scale was excluded.
* [City of Calgary Traffic Incidents](https://data.calgary.ca/Transportation-Transit/Traffic-Incidents/35ra-9556), [open data terms](https://data.calgary.ca/d/Open-Data-Terms/u45n-7awa). Of 58,840 rows before 2026, 26,356 matched exactly one wording rule. Two-, three- and multi-vehicle incidents are proxies for collisions, stalled reports for stalled vehicles, and traffic signal or hazard descriptions for road hazards. See `calgary_label` in train.py. No severity labels were inferred.

Credit to Moosavi et al., [A Countrywide Traffic Accident Dataset](https://arxiv.org/abs/1906.05409) and [Accident Risk Prediction Based on Heterogeneous Sparse Data](https://arxiv.org/abs/1909.09638). Keep use to noncommercial research and check the linked source terms before redistribution. The extracts are convenience samples. Their class frequencies do not represent population rates.

## Reproduction

Run `python sources.py` only to download or refresh extracts, then `python train.py` to refit and regenerate [evaluation.json](evaluation.json) and traffic.joblib. Run `python check_impact.py` to regenerate impact_check.json. The local cached extracts are sufficient for offline retraining. Source refreshes can change historical records. Load only locally trained joblib files. Restart the API after retraining.

Category classification uses normalized English word unigrams and bigrams, TF-IDF and logistic regression. Only the training partition fits the vocabulary and weights. Descriptions are lowercased, punctuation removed and selected synonyms standardized. A deterministic hash assigns approximately 70/15/15 percent to train, validation and test. Identical descriptions and variants differing only in numbers stay together across tasks. Conflicting labels stay in the same partition. Different wording can still refer to the same event. This is neither a temporal nor a geographic holdout. No scores from the former synthetic benchmark are comparable.
