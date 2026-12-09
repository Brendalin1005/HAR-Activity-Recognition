# V14 bounded UCI + phone mixed-domain adaptation

Data source: original UCI HAR train archive. Load only train files and split 17 training subjects (5,952 windows) and four validation subjects (3,16,22,23; 1,400 windows) matching existing project. Training-only mean/std verified against app manifest. The official 9-subject 2,947-window test was never opened. Phone training: 145053, 153410, 154138 (320 windows, four classes). Exclude 133224 and all other phone data from training. 145558 is confirmed Dongxu, 116 windows; previously inspected stress session, not blind confirmation.

V13 source replay: class-balanced source and phone cross-entropy, source weight 1-alpha and phone weight alpha, 40 full-batch Adam steps (lr .001), anchor penalty .1 on summed squared deviations from pretrained V9 head. Freeze CNN and BN; same 100,614 parameters. Tested alpha 0,.1,.25,.5,.75 over five matched seeds. None met retention criteria.
V14: same optimization, interpolate fitted head with source head by beta .1,.25,.5,.75,1. Test four nonzero alpha values times five beta values (20 configurations × 5 seeds), plus three LOSO folds on old phone data. Choose maximum alpha*beta among candidates with UCI validation F1 drop <=1 percentage point and both stair recall drops <=5 pp versus V9-A (tie smaller alpha). Select alpha=.75, beta=.25, then evaluate 145558 without training or tuning on that recording. Eight settings eligible. 75% refers to relative loss weighting, not proportion of observations.
 
| Domain / metric (%) | V9-A | V10 | V12 | V14 |
|---|---:|---:|---:|---:|
| UCI validation accuracy | 93.69 | 80.56 | 92.44 | 92.90 |
| UCI validation Macro F1 | 94.30 | 78.46 | 93.01 | 93.49 |
| UCI upstairs recall | 98.92 | 63.25 | 92.22 | 94.48 |
| UCI downstairs recall | 100 | 42.69 | 99.68 | 100 |
| Old clean phone LOSO accuracy | 92.38 | 97.88 | 96.94 | 96.25 |
| Old clean phone LOSO Macro F1 | 94.91 | 97.95 | 97.71 | 97.17 |
| Old clean phone LOSO walk recall | 78.46 | 98.90 | 92.75 | 91.43 |
| Dongxu accuracy | 28.10 | 40.52 | 40.17 | 35.52 |
| Dongxu Macro F1 | 25.30 | 23.48 | 33.69 | 30.83 |
| Dongxu walking recall | 14.38 | 100 | 64.38 | 47.50 |
| Dongxu upstairs recall | 43.48 | 0 | 38.26 | 38.26 |
| Dongxu downstairs recall | 6.96 | 0 | 2.61 | 3.48 |

Five-seed averages. V14 meets the original source retention guard (Macro F1 -0.81pp, upstairs -4.43pp, downstairs unchanged), improves old clean same-person LOSO vs V9, but does not beat V12 on Dongxu stress session; no final model selection from stress. UCI validation used to select V14; not final held-out test. Phone LOSO uses overlapping windows within session; only session-level splits and same person, not population generalization. Need new clean stair recordings and subject IDs for independent assessment.

Reproduce:
python train_mixed_bounded.py --uci <original UCI zip> --app <HAR_real_data_v2/code> --data <HAR_real_data_v2/data> --v10 <HAR_V10_pilot/candidate_models> --v12 <HAR_V12_bounded/candidate_models> --out results
