# Human Activity Recognition — Model Optimization Report
**EE P 596 | Final experiment handoff | November 2026**

## 1. Objective and protocol
The objective was to improve the original CNN and LSTM while testing whether a parameter-matched dilated CNN can achieve comparable or better classification and lower per-window inference latency. UCI HAR contains 10,299 labeled 128-step windows (50 Hz, nine channels), six activities and 30 participants. The original 17/4/9 subject-disjoint train/validation/test split and training-only normalization were retained. The final test contains 2,947 windows from nine subjects. Model selection used validation results; V6 additionally used three-fold grouped CV within the training subjects. The three locked models each have three seeds (0–2).

## 2. Optimization history
| Stage | Intervention | CNN validation Macro-F1 | LSTM validation Macro-F1 |
|---|---|---:|---:|
| V1 | Original selected configuration (handoff reference) | 93.00% | 91.58% |
| V2 | Frozen encoder, targeted classifier correction | 93.11% | 92.56% |
| V3 | End-to-end fine-tuning with/without augmentation; retained initial checkpoints | 93.11% | 92.56% |
| V4 | Pooling and raw statistics experiments; retained best LSTM | 93.34% | 92.56% |
| V5 | Automated architecture/training search; retained best LSTM | 93.55% | 92.56% |
| V6 | Multi-scale/posture architecture and grouped CV (new candidates) | 93.82% | 90.53% |

V1 validation values are the three-seed handoff targets, not the five-seed historical final-summary values. V2–V5 entries are retained best scores. V6 entries are the new candidates; the V2 LSTM remained the selected recurrent comparator. V6 combined-weighted CNN achieved 94.71% mean grouped-CV Macro-F1 versus 93.64% for the CNN control. The screening and CV are development evidence, not independent final tests.

## 3. Locked test results
| Model | Accuracy | Macro-F1 (mean ± seed SD) | Parameters | CPU median (ms) | T4 median (ms) |
|---|---:|---:|---:|---:|---:|---:|
| V5 CNN | 92.90% | 92.92 ± 0.71% | 100,740 | 1.734 | 0.781 |
| V6 CNN | 93.52% | 93.61 ± 1.48% | 100,614 | 2.351 | 1.342 |
| V2 LSTM | 92.22% | 92.20 ± 1.08% | 100,364 | 2.612 | 1.001 |

All three exceed the proposal target of 92% mean Macro-F1. Historical V1 test Macro-F1 was 92.01% for CNN and 90.01% for LSTM (five seeds); SVM was 94.37% using 561 engineered features. These historical models were not rebenchmarked. V6 CNN improves on V1 CNN by 1.60 percentage points; V2 LSTM improves on V1 LSTM by 2.20 points (descriptive, not paired). Ensemble F1 is separate from the mean single-model result.

## 4. Accuracy–latency trade-off
V5 is the recommended low-latency CNN: its mean F1 exceeds V2 LSTM by 0.72 points, while CPU and T4 median latency are 33.6% and 21.9% lower. V6 is the accuracy-oriented alternative: it gains 0.68 points over V5 but incurs higher GPU latency than both alternatives. All three have approximately 100K trainable parameters and 12.57–12.58M approximate linear/convolution/recurrent MACs. Timing uses FP32, batch one, 500 forward calls, one CPU thread, Intel Xeon and Tesla T4 in one session. It excludes feature preprocessing, data collection and ensembles; collecting a 128-step window takes 2.56 s.

## 5. Error analysis and uncertainty
Sitting and standing remain difficult. V6 improvements are primarily in walking and stairs rather than static posture. See per_class_f1.csv and confusion matrices for the full breakdown.

| Paired comparison | Difference (percentage points) | 95% subject-bootstrap CI |
|---|---:|---:|
| V5 CNN − V2 LSTM | +0.72 | −1.76 to +3.72 |
| V6 CNN − V2 LSTM | +1.40 | −0.31 to +3.92 |
| V6 CNN − V5 CNN | +0.68 | −0.73 to +2.81 |

The 2,000 bootstrap resamples cluster windows and seeds by subject (nine subjects). All intervals include zero; superiority is not statistically established. These are descriptive intervals, not a prespecified non-inferiority test.

## 6. Limitations and next steps
The official test was accessed during V1, so this is a locked optimized-model evaluation, not a pristine holdout. Repeated use of four validation subjects and differing search/training recipes may favor some candidates; parameter matching is not a guarantee of identical compute or search effort. SVM uses engineered features, and its historical timing excludes feature extraction. The dataset represents controlled activities with waist-mounted phones. Real self-collected recordings and app compatibility have not been established by this handoff. No further tuning against the test scores is recommended.

## 7. Handoff and evidence
The original notebook and historical outputs are preserved. Section 16 of the handoff notebook displays the saved final results without rerunning training or the test. The standalone final evaluator and nine checkpoints are under HAR_final_bundle; all V2–V6 experiment scripts and artifacts are under optimization; final CSVs and figures are under outputs/final_results. The original Section 12.4 deployment export remains V1; optimized checkpoints are not a drop-in replacement for the phone app. The project owner should update and test the app builder/manifest before deployment. Do not run all original cells solely to display the final results.

Primary evidence: outputs/final_results/{test_summary,latency_summary,paired_subject_bootstrap,per_class_f1}.csv, environment.json, README.txt; optimization/V6/outputs_v6/cv_summary.csv; baseline_v1/results/final_summary.csv; TEAM_HANDOFF.md. Dataset DOI: 10.24432/C54S4K.
