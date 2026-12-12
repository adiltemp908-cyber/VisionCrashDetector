# VisionCrashDetector

Upload a road-facing video, play it back, and see whether the model detected a crash. A collision or rollover counts as a crash. A driver swerving and avoiding contact counts as a near miss.

The regional model caught **334 of 365 crashes** and flagged **43 of 400 crash-free clips** in the publisher test set. You can try the same model on a short video with a CPU or an NVIDIA GPU.

[Run a prediction](#3-run-a-prediction) · [See the video player](#4-open-the-video-player) · [Compare models](#5-compare-the-models) · [Training and datasets](docs/training.md)

## 1. Download the project

The commands below use Windows PowerShell and Python 3.13.

```powershell
git clone https://github.com/adiltemp908-cyber/VisionCrashDetector.git
cd VisionCrashDetector
.\run.ps1 setup
```

The setup script creates `.venv` and installs PyTorch and the video decoder. For a CPU-only installation, create the environment with `python -m venv .venv` and run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

## 2. Download the trained model

Run this command from the project folder. It downloads the 371 MB checkpoint in 12 parts, checks its SHA-256 checksum, and saves it as `models/release-7500-regional.pt`. [Model release](https://github.com/adiltemp908-cyber/VisionCrashDetector/releases/tag/v1.0.0)

```powershell
.\run.ps1 fetch model
```

The checkpoint includes the VideoMAE encoder, crash classifiers and decision threshold. Once the packages and model are installed, prediction runs offline.

## 3. Run a prediction

### Highway driving

This example uses a daytime highway recording from [Udacity's lane-line project](https://github.com/udacity/CarND-LaneLines-P1/blob/ce5681be7ef8140560c0e464ef2da611e40b4fc9/test_videos/solidWhiteRight.mp4). Download the clip from the original repository and run the regional model.

```powershell
New-Item -ItemType Directory -Force data/incoming | Out-Null
curl.exe -fL https://raw.githubusercontent.com/udacity/CarND-LaneLines-P1/ce5681be7ef8140560c0e464ef2da611e40b4fc9/test_videos/solidWhiteRight.mp4 -o data/incoming/solidWhiteRight.mp4
.\run.ps1 predict data/incoming/solidWhiteRight.mp4 --model models/release-7500-regional.pt
```

Output from the example run, rounded to four decimal places:

```json
{
  "crash_detected": false,
  "crash_score": 0.0617,
  "involvement": null
}
```

The model flags a clip when its score reaches **0.418795**. Here the score falls below that threshold. The score ranks clips by crash evidence. Reading it as the probability of a crash would require separate calibration.

### Road collision

Two vehicles collide ahead of the dashcam about three seconds into this 7.4-second recording. Download the same clip and run the same checkpoint. [Source video](https://github.com/quirkyabhi/accident-detection/blob/8893ee3f8959cff3cbd4c603248857d500a001dc/12.mp4)

```powershell
New-Item -ItemType Directory -Force data/incoming | Out-Null
curl.exe -fL https://raw.githubusercontent.com/quirkyabhi/accident-detection/8893ee3f8959cff3cbd4c603248857d500a001dc/12.mp4 -o data/incoming/road-collision.mp4
.\run.ps1 predict data/incoming/road-collision.mp4 --model models/release-7500-regional.pt
```

```json
{
  "crash_detected": true,
  "crash_score": 0.9951098561286926,
  "involvement": "own"
}
```

The player rounds the score to **0.9951**, above the **0.418795** threshold. The model also predicted camera-vehicle involvement (`own`).

## 4. Open the video player

```powershell
.\run.ps1 ui
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). Select **Upload clip**, choose either example from step 3 or your own road footage, then click **Run prediction**. You can also drag a file onto the player. Uploads stay on your computer. The player accepts clips up to 60 seconds and 100 MB. Press **Ctrl+C** in the terminal to stop the server.

**Highway driving · No crash detected · 0.0617**

![The video player showing the Udacity highway clip and a No crash detected result with a score of 0.0617](docs/images/road-clip-prediction.png)

**Road collision · Crash detected · 0.9951**

![Dashcam paused at 0:03 as two vehicles collide. The prediction panel shows Crash detected, a score of 0.9951 and a threshold of 0.418795.](docs/images/crash-clip-prediction.png)

The verdict covers the whole clip. Scrubbing lets you inspect the footage while the prediction stays on screen. For a positive decision, the involvement field can identify the camera vehicle, another road user, or report that the model could not tell. For a negative decision the field is empty in JSON (`null`).

## 5. Compare the models

All six models below saw the same 765 publisher clips. Each row uses that model's standard threshold. **Precision** is the share of flagged clips that contained a crash. **Recall** is the share of crash clips the model caught.

| Model | Precision | Recall | Missed crashes / 365 | False alarms / 400 | Near misses flagged / 63 |
|---|---:|---:|---:|---:|---:|
| CCD detector | 71.1% | 91.8% | 30 | 136 | 52 |
| Expanded detector | 71.8% | 93.7% | 23 | 134 | 62 |
| Temporal | 84.6% | 89.0% | 40 | 59 | 29 |
| Contact and motion | 83.8% | 90.4% | 35 | 64 | 34 |
| Encounter with CCD specialist | 85.1% | 92.6% | 27 | 59 | 26 |
| **Regional (released)** | **88.6%** | **91.5%** | **31** | **43** | **21** |

The regional model compares features from a 3 × 3 grid across two halves of each video window. Against the temporal model, it caught nine more crashes in total and flagged eight fewer near misses. Its optional `--high-recall` setting caught 352 crashes and raised 90 false alarms. [Measured results](results/publisher.json) · [Paired comparison](results/regional-vs-temporal.json)

The full dataset contains 7,500 clips, including 3,079 crashes. The publisher test set spans 36 recording groups, and one group accounts for 301 of its 365 crashes. These measurements cover completed clips. Time from impact to detection and false alarms per hour of continuous driving remain unmeasured. [Dataset counts](results/dataset-inventory.json)

## 6. Train and test

The [training guide](docs/training.md) covers source footage, recording splits, model training, calibration and evaluation. The trained model in step 2 is enough to run predictions on your own videos.

To run the software tests with a small test encoder:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

## Project layout

| Path | Contents |
|---|---|
| [crashdetector/](crashdetector/) | Video decoding, model training, inference and evaluation |
| [crashdetector/web/](crashdetector/web/) | Local video player and prediction panel |
| [data/](data/) | Review decisions and annotation templates |
| [results/](results/) | Dataset counts and measured model comparisons |
| [docs/](docs/) | Training notes and the player screenshot |
| [tests/](tests/) | Decoder, split, threshold and model round-trip tests |

The released detector uses MCG-NJU's VideoMAE backbone. Its weights carry the backbone's noncommercial terms. Source footage is available from the individual dataset publishers. [Model and data credits](NOTICE.md)
