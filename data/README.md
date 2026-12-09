# data/

Placeholder for datasets. Only this file is committed.

The data is UCI HAR, "Human Activity Recognition Using Smartphones": 30 volunteers, phone worn at the waist, 50 Hz.
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

`python src/main.py train` downloads and extracts it here on the first run (about 60 MB, needs network access).
To use a manual download, put the zip in this folder, or extract it so that `data/<any path>/train/Inertial Signals/`
exists, or set `HAR_DATA_DIR`.

The demo does not need this folder. It uses `demo/sample_recording/`.
