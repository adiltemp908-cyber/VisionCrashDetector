# Model and data credits

## Regional checkpoint

`release-7500-regional.pt` uses the VideoMAE base model from the Multimedia Computing Group at Nanjing University. The starting weights were fine-tuned on Kinetics-400. VisionCrashDetector adds temporal and regional classifiers trained on labeled road footage, plus a threshold selected on separate calibration recordings. The model card lists CC BY-NC 4.0. Retain the attribution and noncommercial terms when sharing the weights. [Original checkpoint, revision 488eb9a](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/tree/488eb9a) · [VideoMAE paper](https://arxiv.org/abs/2203.12602) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

| Assembled checkpoint | Size in bytes | SHA-256 |
|---|---:|---|
| `release-7500-regional.pt` | 371247529 | `cdf456b07e128e22eb8302a7ffb586600113556770c7665a36f18a39432eb05f` |

## README examples

The player screenshot shows a frame from Udacity's `solidWhiteRight.mp4`. The README downloads the original file from commit `ce5681be7ef8140560c0e464ef2da611e40b4fc9`. The displayed score comes from running this repository's regional checkpoint on that file. [Original video and project](https://github.com/udacity/CarND-LaneLines-P1/blob/ce5681be7ef8140560c0e464ef2da611e40b4fc9/test_videos/solidWhiteRight.mp4)

The crash screenshot shows `12.mp4` from `quirkyabhi/accident-detection`, paused at three seconds. The README saves the same bytes as `road-collision.mp4`. SHA-256: `77732477f724c7ac4320dffcb3a44c91d25cb31ae71b633ee89611a3fa3dde3b`. [Source video at the tested revision](https://github.com/quirkyabhi/accident-detection/blob/8893ee3f8959cff3cbd4c603248857d500a001dc/12.mp4)

## Training and evaluation footage

The project draws on CCD, VRU-Accident, CycleCrash, JAAD, CROWD Crash, Argoverse 2 and MM-AU. Footage remains with the original publishers. The training notes identify the sources, the excerpts used and how labels were assigned. [Data sources and evaluation](docs/training.md#data-and-independent-evaluation)
