# data/

Placeholder for datasets. Nothing in this folder is committed except this file.

**UCI HAR** (public): *Human Activity Recognition Using Smartphones*, 30 volunteers, waist-worn phone, 50 Hz.
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

`python src/main.py train` downloads and extracts it here automatically (about 60 MB, needs network access).
To use a manual download instead, put the zip in this folder, or extract it so that
`data/<any path>/train/Inertial Signals/` exists, or set `HAR_DATA_DIR`.

The demo does **not** need this folder: it uses `demo/sample_recording/`.
