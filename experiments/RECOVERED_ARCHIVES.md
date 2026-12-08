# Additional historical archive recovery

These files were provided after the initial repository snapshot. The source and numeric outputs are unchanged; this is a recovery commit, not a historical training commit. No experiments were rerun. Original archive-relative directories are retained. Historical training checkpoints for V7–V9 are included. Raw phone data and per-window real-phone prediction sequences are not included. UCI validation predictions are retained.

| Source archive | Destination under experiments/ | New files | Identical existing files | Omitted phone-window prediction files |
|---|---|---:|---:|---:|
| `HAR_V7_Training(2).zip` | `v7/` | 4 | 0 | 0 |
| `HAR_V7_results(2).zip` | `v7/` | 96 | 0 | 0 |
| `HAR_V8_Training(1).zip` | `v8/` | 5 | 0 | 0 |
| `HAR_V8_results(1).zip` | `v8/` | 17 | 0 | 0 |
| `HAR_V9_Training(1).zip` | `v9/` | 6 | 0 | 0 |
| `HAR_V9_results(1).zip` | `v9/` | 101 | 0 | 0 |
| `HAR_V9_CNN_Phone_Test(1).zip` | `v9_phone_test/` | 27 | 0 | 0 |
| `HAR_V13_V14_UCI_mixed_results(1).zip` | `v13-v14_mixed/` | 32 | 0 | 4 |
| `HAR_V17_results(1).zip` | `v17/` | 0 | 10 | 1 |

V10 and V12 appear in the recovered previous-UCI comparison within V13; their standalone training code is not supplied. V11, V15 and V16 are not independently reconstructed by these archives. The already-recovered V17 files match the supplied archive byte-for-byte, excluding the withheld prediction sequence.
