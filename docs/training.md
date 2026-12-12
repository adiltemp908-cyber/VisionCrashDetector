# Training, data and evaluation

Run these commands from the repository root. Paths under `models/`, `data/` and `reports/` refer to files in the training workspace. The public release contains the regional inference bundle.

## Reproduce training

### Regional crash and near-miss detector

The regional model preserves spatial information in a 3×3 grid across two halves of each video window. Its classifiers learn separate outputs for crashes, non-contact conflicts and ordinary driving. Training pairs crashes with near misses from the same CROWD collection. It used all 456 tagged training near misses and 55 additional publisher impact timestamps that matched the training excerpt bounds. The input at prediction time is the video alone. Recording-disjoint selection compared candidate scores, then the separate calibration split fixed the operating threshold. The selection objective rewards improved crash precision, recall and near-miss specificity together.

```powershell
.\run.ps1 train-near-miss
.\run.ps1 evaluate --manifest data/release-7500/combined-manifest.json --model models/release-7500-regional.pt --split publisher --output reports/release-7500-regional-publisher.json
.\.venv\Scripts\python.exe -B -m crashdetector.compare_locked reports/release-7500-temporal-publisher.json reports/release-7500-regional-publisher.json reports/release-7500-regional-comparison.json
```

The alternate encounter model is reproduced with `.\run.ps1 train-encounter` followed by `.\run.ps1 fit-encounter-expert`. The four-second verification and additional CCD-expert experiments on the regional model both selected zero extra weight. Regional training (`models/release-7500-regional.training.json`) · Four-second comparison (`models/release-7500-long-context.training.json`) · Regional CCD-specialist comparison (`models/release-7500-regional-expert.training.json`)

### Contact and motion model

The contact classifier compares adjacent two-second VideoMAE windows and tracks local image motion relative to estimated camera motion at eight samples per second. Training uses contact annotations to compare windows around an event with windows ending at least half a second before it. Unannotated clips contribute clip-level labels. Three independently initialized window classifiers and a kernel classifier using event appearance and tracked motion contribute to the selected score.

The standard and balanced modes use this score, with calibration recall targets of 95% and 97.5%. High-recall mode blends in a second encoder trained on CCD and calibrates the resulting score at a 99% recall target. Its scores use a different scale. Model selection and calibration inherit the existing development recording partitions, including the reviewed crash-free excerpts. The training command checks historical recording groups and hashes for overlap before using the CCD specialist.

```powershell
.\run.ps1 train-contact
.\run.ps1 fit-sensitive
.\run.ps1 evaluate --split publisher --manifest data/release-7500/combined-manifest.json --model models/release-7500-contact-fusion.pt --output reports/release-7500-contact-publisher.json
.\run.ps1 evaluate --split internal --manifest data/release-7500/combined-manifest.json --model models/release-7500-contact-fusion.pt --output reports/release-7500-contact-internal.json
```

Training starts from the release-7500 temporal model and the timing-refined CCD model described below. The final bundle includes all inference weights.

### Release-7500 temporal model

To reproduce the release-7500 temporal model and both held-out evaluations, run these commands against the local release and backbone.

```powershell
.\run.ps1 train-temporal
.\run.ps1 evaluate --manifest data/release-7500/combined-manifest.json --model models/release-7500-temporal.pt --split publisher --output reports/release-7500-temporal-publisher.json
.\run.ps1 evaluate --manifest data/release-7500/combined-manifest.json --model models/release-7500-temporal.pt --split internal --output reports/release-7500-temporal-internal.json
```

Training used 4,583 release clips plus 48 reviewed crash-free lead-ups. Selection used 943 clips plus 28 reviewed lead-ups. Calibration used 761 clips plus 32 reviewed lead-ups. Each excerpt stayed with its parent recording. Training reweighted source and class combinations and used timing annotations to rank windows containing impact above earlier windows. The selected classifier equally blends a neural window classifier and a kernel classifier using the mean, variation and directional change of frozen VideoMAE embeddings across the clip. Selection compared five configurations. Calibration maximized precision subject to recall targets of 95% and 99%. The resulting thresholds were 0.534693 and 0.200815. Training and calibration results (`models/release-7500-temporal.training.json`)

### Reproduce the historical CCD model

The workspace holds its environment, temporary files, downloads, caches, raw clips, manifests, trained bundles, and reports. The Windows launcher uses the project directory as its working directory. The software was developed with Python 3.13. A CUDA build uses the local GPU when available. A CPU build can run the same commands.

```powershell
.\run.ps1 setup
.\run.ps1 fetch checkpoint
.\run.ps1 fetch ccd
.\run.ps1 prepare
.\run.ps1 train --output models/baseline.pt
.\run.ps1 refine
.\run.ps1 evaluate --split internal
```

The CCD fetch reads the two publisher archives by byte range, verifies individual clips against their ZIP CRC, and reuses completed clips. For a smaller reproducible run, use `fetch pilot --per-class 64`, followed by `prepare --per-class 64 --output data/pilot-manifest.json`. Supply that manifest to train and evaluate with `--manifest data/pilot-manifest.json`. Use `--output` on train and `--model` on prediction/evaluation to keep separate bundles. The `--frozen-only` training option compares the two window durations and both heads using a frozen encoder.

The full search compares 2- and 4-second windows, binary-only and joint supervision, and a frozen encoder versus updating its last two blocks. Each window contains 16 RGB frames. Windows advance by one second. The last window includes the end of the clip. Short clips repeat the boundary frame. The highest window score determines the clip score. Annotated positives train on windows covering the first annotated impact. For positives with only clip labels, the highest-scoring window supplies the training loss. Only positively labeled clips with known involvement supervise the subtype head.

Model selection and threshold selection use separate sets of recordings. At each candidate operating point, the objective is the best precision reaching at least 95% validation recall, with recall breaking a precision tie. A joint candidate must match or improve both metrics of the best binary candidate. A joint head reports a subtype when its conditional score for that subtype reaches 0.70. The bundle includes the chosen weights, preprocessing configuration, source checkpoint fingerprint, manifest provenance, and final crash threshold. The training report sits beside the bundle.

If a binary candidate wins, training also tries a separate involvement classifier on its frozen features. It keeps that classifier when it exceeds 50% balanced accuracy on the model-selection set. This leaves the selected crash scores intact. The training report identifies the subtype method and the threshold-set clips that the binary detector misclassified.

Fine-tuning caches immutable encoder activations under `.cache/features`. The cache preserves the original numeric precision and stops adding activations when free space drops below 25 GiB. Completed candidate weights are reusable under `.cache/trials`. The published model bundle is self-contained for offline inference.

The timing refinement compares the baseline with an additional candidate on the same development recordings. It trains the candidate to score impact footage above an earlier excerpt from the same recording. Each paired excerpt ends 0.8 seconds before the first annotated crash frame. Additional no-crash examples come from a visual review of five sampled frames per excerpt alongside the publisher's frame labels. The decisions and time bounds are recorded in `data/ccd-timing-reviews.csv`. Ambiguous reviews are excluded. Each reviewed excerpt inherits its parent partition. Selection and threshold calibration both include reviewed no-crash excerpts. The comparison and final threshold are saved alongside the release bundle.

## Data and independent evaluation

- **CCD** provides the initial crash labels, camera involvement, and impact frames. Its crash footage is from YouTube and its ordinary-driving clips come from BDD100K. The manifest uses original recording IDs when published. For the numbered BDD100K excerpts the importer uses clip IDs plus visual duplicate detection. Keep the original publishers' usage terms with any additional footage. [CCD annotations and distribution](https://github.com/Cogito2012/CarCrashDataset)
- **Source-matched negatives** in `data/ccd-reviewed.csv` are short, visually reviewed excerpts preceding selected CCD incidents. They reference start and stop times in the original video. Each excerpt shares its parent's recording group. The review file identifies its reviewer. These examples include headlights, a passing car, and active wipers.
- **DAD** is reserved for independent evaluation. The publisher requires a signed agreement and an academic email to obtain footage. Place authorized videos under `data/dad`. [DAD access and dataset description](https://aliensunmin.github.io/project/dashcam/)
- **Nexar** combines near-collisions and collisions in its published positive class. Add individually reviewed clips using the review CSV. Record confirmed near misses as `no_crash` with the `near_miss` tag. [Nexar dataset paper](https://openaccess.thecvf.com/content/CVPR2025W/WAD/papers/Moura_Nexar_Dashcam_Collision_Prediction_Dataset_and_Challenge_CVPRW_2025_paper.pdf)
- **Backbone** uses the research checkpoint `MCG-NJU/videomae-base-finetuned-kinetics` at revision `488eb9a`. Its model card lists CC BY-NC 4.0. [VideoMAE model card](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics)

Copy `data/review-template.csv` to `data/reviewed.csv` for additional clips. Use a stable, globally unique original recording/incident ID for `group`, keep source and terms references, and fill `label` with `crash`, `no_crash`, or `ambiguous`. Use `own`, `third_party`, or `unknown` for crash involvement. Record impact times in seconds relative to the excerpt and separate tags with spaces. For an excerpt, `start` and `stop` are seconds in the original file. Mark independent evaluation rows with `external=1`. Each needs two distinct reviewers and their independent votes, such as `crash/third_party` or `no_crash`. Record the reason for the final adjudication when they disagree. Mark inconclusive footage, including a clip ending before a possible impact, as ambiguous.

```powershell
.\run.ps1 prepare --reviewed data/reviewed.csv
.\run.ps1 evaluate --split external
```

Preparation merges common source recordings, identical files, and candidate visual duplicates before assigning groups. It removes development footage overlapping the external set. Approximate development proportions are 60% training, 15% model selection, 15% threshold selection, and 10% internal testing. The percentages vary with recording sizes. External clips can be added after training when the development partitions stay identical. If an external overlap changes the development data, retrain on the audited split before evaluation.

When the full CCD corpus follows the pilot, preparation reserves fresh internal test recordings by excluding every recording group represented in the pilot manifest from that test.

Evaluation reports the confusion counts, false alarms per 1,000 negatives, precision, recall, 95% recording-bootstrap intervals, precision–recall curve points, and projections at 1%, 5%, and 20% prevalence. It reports binary recall and end-to-end subtype results for each involvement type, subtype abstention, night and impact-position slices, and separate ambiguous-clip results. Empty slices retain a count of zero and undefined metrics are null. Use a fresh independent test set after tuning based on external errors.

The report includes a precision–recall plot and a paired timing check for crashes with an annotated onset. For each eligible crash clip, the detector also sees an excerpt ending half a second before the annotated onset. The report counts how often that excerpt already triggers a crash decision. These excerpts can contain approach cues and are scored separately from confirmed negatives.

A second timing check starts an excerpt 0.1 seconds before the annotated onset and keeps the remaining impact and aftermath. It reports recall when a submitted clip starts almost at the crash. Both timing checks reuse held-out recordings and keep their counts separate from the main benchmark.

The internal report also counts false alarms on visually reviewed, crash-free excerpts from held-out crash recordings. These reviews use five sampled frames and CCD's frame labels. They are stored separately in `data/ccd-timing-test.csv` and are read only during internal evaluation. The report gives the number of ambiguous excerpts excluded.

## Additional pedestrian and cyclist footage

The expansion uses downloadable VRU-Accident clips, publicly playable front-facing CycleCrash excerpts at the authors' timestamps, and screened pedestrian-interaction excerpts from JAAD. The project stores footage, hashes, review decisions, and reports locally. The publisher links identify the original datasets and their usage terms. [VRU-Accident](https://huggingface.co/datasets/VRUAccidentAnonymous/VRU-Accident) · [CycleCrash](https://github.com/DeSinister/CycleCrash) · [JAAD](https://github.com/ykotseruba/JAAD)

`data/expanded-manifest.json` is the training entry point. It retains the historical partitions and adds training, selection, threshold and held-out examples. Each example records its path, file hash, source, label, and any excerpt boundaries. The `publisher` split is reserved for evaluation. `data/locked-benchmark-manifest.json` pairs that split with the original model's development signature so the existing detector can be measured at its saved threshold.

```powershell
.\run.ps1 evaluate --manifest data/locked-benchmark-manifest.json --split publisher --model models/detector.pt --output reports/expanded-benchmark.json
.\run.ps1 train --manifest data/expanded-manifest.json --output models/expanded-detector.pt --frozen-only --epochs 3
.\run.ps1 evaluate --manifest data/expanded-manifest.json --split publisher --model models/expanded-detector.pt --output reports/expanded-candidate-benchmark.json
```

To rebuild from the public releases, run `.\run.ps1 fetch expansion` followed by `.\run.ps1 prepare-expanded` after preparing CCD. CycleCrash availability depends on the original uploads. Preparation decodes the videos and checks SHA-256, sampled perceptual hashes, matching captions, and geometric agreement between landmarks across crops. The inventory records excluded full files and the reason. Source assignments are frozen by YouTube upload for CycleCrash and by collection for VRU-Accident and JAAD. Upload IDs are unavailable for the VRU releases, so bootstrap intervals conservatively treat each release family as one group.

VRU positives use explicit impact descriptions. Generic vehicle references receive unknown involvement. CycleCrash positives require a motor-vehicle participant, nonzero severity, and an annotated event inside the clip. JAAD describes pedestrian behaviour. Its negative labels cover only the screened excerpts. Model-based visual screening used sampled frames and is recorded in the manifests. The additions concentrate on pedestrians and cyclists.

The verified release contains 2,360 downloaded video files. After overlap and label checks, 1,154 distinct files contribute 1,198 labeled examples, including excerpts. The additions comprise 562 training examples (278 crashes and 284 negatives), 124 for model selection, 37 negatives for threshold calibration, and 475 held-out examples (304 crashes and 171 negatives). The combined calibration set includes 231 historical crashes. The held-out set includes 301 crashes from the VRU-Accident manual collection and only two crashes explicitly labeled third-party.

| Model at its locked threshold | Precision on new benchmark | Recall on new benchmark | Missed crashes | False alarms |
|---|---:|---:|---:|---:|
| Existing detector | 83.4% | 90.8% | 28 | 55 |
| Expanded training, frozen VideoMAE encoder | 87.5% | 92.4% | 23 | 40 |

The expanded model flagged all 13 screened near misses and 18 of 29 crash-free lead-ups on the new benchmark. On the original 448-example internal test, its recall was 94.7% and precision was 89.9%. The existing detector had 100% recall and 92.6% precision on that test. The default prediction command uses the existing detector. Use `--model models/expanded-detector.pt` to select the expanded model.

## Additional vehicle crashes and near misses

The first CROWD Crash batch adds 464 clips from 66 uploads and 51 channels. The media are in `data/crowd/clips`. Its manifest, `data/crowd/combined-manifest.json`, contains the 5,705 previous examples and the additions below. The full download contains 1,937 MP4s. Only manifest entries passed the inclusion checks. [CROWD Crash dataset and annotation method](https://github.com/crowd-dataset/car-crash-yt)

| New partition | Crash | No crash | Total |
|---|---:|---:|---:|
| Training | 109 | 214 | 323 |
| Model selection | 14 | 35 | 49 |
| Threshold calibration | 11 | 13 | 24 |
| Held-out benchmark | 30 | 38 | 68 |

Each channel contributes to one partition. Preparation checks files against the prior corpus using SHA-256, temporal perceptual hashes, and geometric image matches. It excludes uploads containing a detected historical or cross-partition overlap. `data/crowd/added-clips.json` contains the source URL, excerpt times, file hash, publisher label, final label, and label basis for each added clip. Of the 464 additions, 137 received a sampled-frame visual screen by a single model, including the entire new calibration and benchmark sets. The other 327 carry automatic publisher labels filtered using the event description. Ambiguous screened examples were excluded. These labels have no independent human verification.

The new benchmark covers eight channels, including compilations from Australia and Asia. It contains 23 own-vehicle crashes, four third-party crashes, and three crashes with uncertain involvement. At its saved threshold, `models/expanded-detector.pt` detected all 30 crashes and raised 37 false alarms among 38 negatives, including all 22 near misses. Precision was 44.8% and recall was 100% on this incident-focused sample. The separate evaluation manifest pairs these 68 examples with the model's original development partitions.

```powershell
.\run.ps1 evaluate --manifest data/crowd/benchmark-manifest.json --split publisher --model models/expanded-detector.pt --output reports/crowd-benchmark.json
```

To rebuild after preparing the previous expansion, run the four stages below in order. The plan verifies the pinned index checksum. The fetch stage resumes missing excerpts from available public uploads. The prepare stage uses the saved review decisions matched to file hashes.

```powershell
.\.venv\Scripts\python.exe -B -m crashdetector.crowd plan
.\.venv\Scripts\python.exe -B -m crashdetector.crowd fetch
.\.venv\Scripts\python.exe -B -m crashdetector.crowd audit
.\.venv\Scripts\python.exe -B -m crashdetector.crowd prepare
```

## 1,000-clip extension

Use `data/extension-1000/combined-manifest.json` for the 7,169-example corpus. The 1,000 new MP4 files are listed in `data/extension-1000/added-clips.json` with their paths, labels, source groups, label methods, and SHA-256 hashes. Open `data/extension-1000/added-clips.m3u8` in a video player to browse the batch. The media occupy 640 MiB. See `reports/extension-1000-inventory.json` for the source and review counts.

| New partition | Crash | No crash | Total |
|---|---:|---:|---:|
| Training | 445 | 239 | 684 |
| Model selection | 23 | 59 | 82 |
| Threshold calibration | 9 | 19 | 28 |
| Held-out benchmark | 29 | 177 | 206 |
| Total | 506 | 494 | 1,000 |

The additions include 34 camera-vehicle crashes and 39 third-party crashes. The remaining 433 crashes have unknown involvement and support binary supervision. Of the 1,000 labels, 284 received a sampled-frame visual screen, 270 use the MM-AU publisher's accident annotations, and 446 use filtered automatic CROWD descriptions.

The CROWD excerpts include confirmed contact, near misses, and other traffic conflicts. Training and model selection include filtered publisher-generated labels. Each new calibration and benchmark clip received a sampled-frame screen by a single model. The Argoverse benchmark excerpts use 4.8 seconds from separate validation logs recorded by the forward-facing monochrome stereo camera. Their crash-free labels apply only to the screened intervals. All Argoverse clips share one evaluation group. [CROWD Crash](https://github.com/crowd-dataset/car-crash-yt) and [Argoverse 2 Sensor Dataset](https://www.argoverse.org/av2.html)

The MM-AU training clips use complete CAP frame sequences matched to the publisher's accident flag and contact frame. They share the historical CAP training group. The manifest preserves the one-based source contact frame and its timestamp in the encoded clip. The MP4s use a nominal 25 fps because source timing was unavailable. Frame-level impact timing has no independent verification, so these clips use clip-level supervision. Most CAP involvement labels are unknown. The authors distribute MM-AU under CC BY-NC 4.0 and Argoverse under CC BY-NC-SA 4.0. [MM-AU](https://huggingface.co/datasets/JeffreyChou/MM-AU) and [Argoverse terms](https://www.argoverse.org/av2.html)

The release checks file hashes, sampled perceptual hashes and visual landmark matches against historical footage and other candidates. Reposted footage can escape these checks. The separate benchmark manifest pairs the new held-out clips with the original development partitions used by the saved model.

At its saved threshold, `models/expanded-detector.pt` detected all 29 held-out crashes and raised 47 false alarms among 177 negatives. Precision was 38.2% and recall was 100% on this benchmark. The detector flagged all 23 screened near misses and 5 of 133 routine Argoverse excerpts. The other 19 false alarms came from the 21 remaining CROWD negatives. The benchmark mixes incident compilations with ordinary driving, so its precision depends on that mixture.

```powershell
.\run.ps1 evaluate --manifest data/extension-1000/benchmark-manifest.json --split publisher --model models/expanded-detector.pt --output reports/extension-1000-benchmark.json
```

## 7,500-clip dataset

The previous release contained 7,169 labeled examples from 7,118 distinct files. For 51 crash recordings, it also included a shorter crash-free window before impact. Those windows remain available in the previous manifest. The current release counts each of those recordings once and adds 382 distinct files. Use the combined manifest to read historical clips with their original start and stop boundaries.

The additions include 246 crash clips and 136 crash-free clips. Of the crashes, 18 involve the camera vehicle, 31 involve third parties, and 197 have unknown involvement. The 382 additions comprise 305 training clips, 19 for model selection, 18 for threshold calibration, and 40 for the held-out benchmark. The full corpus contains 3,079 crash clips and 4,421 crash-free clips.

The new clip list (`data/release-7500/added-clips.json`) records each source and the basis for its label. The 196 MM-AU CAP crash sequences use the publisher's accident flag and contact-frame annotation. The additions also include 150 CROWD Crash clips, 24 CycleCrash clips, and 12 JAAD pedestrian-interaction clips. All new calibration and benchmark clips received a 12-frame visual screen by one model. Of the new training and model-selection clips, 54 rely on filtered, automatically generated CROWD descriptions. The playlist (`data/release-7500/added-clips.m3u8`) opens the additions in a video player.

On the 40 new held-out clips, the existing expanded detector caught both crashes and raised 26 false alarms on 38 crash-free clips. Precision was 7.1%. Only two crashes contributed to the 100% recall figure. Frozen-model benchmark (`reports/release-7500-benchmark.json`)

The release-7500 temporal detector also caught both crashes on those 40 clips. Its standard threshold reduced false alarms from 26 to 14 (12.5% precision). Its high-recall threshold produced 24 false alarms (7.7% precision). These clips are included in the 765-clip publisher evaluation above.

To check the files, run `.\.venv\Scripts\python.exe -B -m crashdetector.release7500 verify`. This reads all 7,500 files, checks SHA-256 hashes, and decodes every frame of the 382 additions. The verification report (`reports/release-7500-verification.json`) records the checked manifest hash.

## Verify the software

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The tests exercise video timestamps, boundary frames, corrupt input, duplicate groups, reviewer disagreement, threshold selection, and the complete encode/train/save/load/predict/evaluate path with a small test encoder.

## Measured performance

The regional model (`models/release-7500-regional.pt`) at its **standard threshold of 0.418795** caught more crashes and reduced near-miss false alarms compared with both previous standard models on the same publisher clips. The threshold was fixed on development recordings before publisher scoring.

| Standard setting, same 765 publisher clips | Precision | Recall | Crashes caught / 365 | False alarms / 400 | Near misses flagged / 63 |
|---|---:|---:|---:|---:|---:|
| Previous temporal | 84.6% | 89.0% | 325 | 59 | 29 |
| Previous contact and motion | 83.8% | 90.4% | 330 | 64 | 34 |
| Regional | **88.6%** | 91.5% | 334 | **43** | **21** |
| Encounter classifier with CCD specialist | 85.1% | **92.6%** | **338** | 59 | 26 |

```powershell
.\run.ps1 predict data/incoming/clip.mp4 --model models/release-7500-regional.pt
```

Relative to the temporal model, the regional model recovered 19 previously missed crashes and introduced 10 new misses. It removed 10 previous near-miss alerts and introduced two new ones. The 36-group bootstrap interval for the precision change was +0.9 to +13.4 percentage points. For recall, it was −7.7 to +4.0 points. These are repeat evaluations on the existing publisher benchmark. Its largest recording group contains 301 crashes. On the separate internal CCD test, the regional model caught 73 of 75 crashes with four false alarms. Paired publisher comparison (`reports/release-7500-regional-comparison.json`) · Publisher report (`reports/release-7500-regional-publisher.json`) · CCD report (`reports/release-7500-regional-internal.json`)

Use `models/release-7500-encounter-expert.pt` in the same command for the alternative in the table. Its paired results are available in the encounter-model comparison (`reports/release-7500-encounter-expert-comparison.json`). The regional model's optional `--high-recall` setting reached 79.6% precision and 96.4% recall, versus 76.0% and 97.8% for the previous temporal high-recall setting.

### Previous contact and motion model

The contact and motion detector (`models/release-7500-contact-fusion.pt`) has three calibrated operating points. On the 765 publisher clips, its standard score improved average precision from 93.64% to 94.35% over the previous temporal detector. At the locked standard thresholds it caught five additional crashes and raised five additional false alarms. At the locked high-recall settings it missed two additional crashes and avoided three false alarms.

| Contact and motion setting | Publisher precision | Publisher recall | Publisher missed / false alarms | CCD precision | CCD recall |
|---|---:|---:|---:|---:|---:|
| Standard | 83.8% | 90.4% | 35 / 64 | 92.3% | 96.0% |
| Balanced | 81.1% | 93.2% | 25 / 79 | 92.4% | 97.3% |
| High recall | 76.3% | 97.3% | 10 / 110 | 92.4% | 97.3% |

```powershell
.\run.ps1 predict data/incoming/clip.mp4 --model models/release-7500-contact-fusion.pt --balanced
```

Omit `--balanced` for standard mode, or use `--high-recall` for the two-encoder score. On the internal CCD test, high-recall false alarms fell from 23 to six and missed crashes rose from zero to two relative to the previous temporal high-recall setting. On the 63 publisher near misses, the contact model flagged 34 at standard, 39 at balanced and 50 at high recall. The standard model also flagged 33 of 41 reviewed CCD lead-ups. These comparisons reuse the earlier held-out recordings. Publisher report (`reports/release-7500-contact-publisher.json`) · Internal CCD report (`reports/release-7500-contact-internal.json`) · Matched comparison (`reports/release-7500-contact-comparison.json`)

### Previous temporal model

The release-7500 temporal model (`models/release-7500-temporal.pt`) uses the current training split. Its high-recall setting caught **357 of 365 crashes** and raised **113 false alarms among 400 negatives** on the combined publisher holdout. The existing default caught 335 crashes and raised 136 false alarms on those same files. Both operating thresholds for the temporal model were locked using a separate calibration split.

| Model and operating point | Publisher precision | Publisher recall | CCD internal precision | CCD internal recall |
|---|---:|---:|---:|---:|
| Existing default | 71.1% | 91.8% | 92.6% | 100% |
| Previous expanded model | 71.8% | 93.7% | 89.9% | 94.7% |
| Release-7500 temporal, standard | 84.6% | 89.0% | 95.9% | 93.3% |
| Release-7500 temporal, high recall | 76.0% | 97.8% | 76.5% | 100% |

Use the high-recall setting to reproduce the publisher result above.

```powershell
.\run.ps1 predict data/incoming/clip.mp4 --model models/release-7500-temporal.pt --high-recall
```

Omit `--high-recall` to use the standard threshold. It cut publisher false alarms to 59 and missed 40 crashes. On the 63 tagged near misses, the standard setting flagged 29, high recall flagged 48, and the existing default flagged 52. On CCD, high recall caught all 75 crashes but flagged 23 ordinary clips, compared with six for the existing default. The default prediction command continues to select the timing-refined CCD model. The publisher holdout spans 36 recording groups, and 301 of its 365 crashes come from one VRU collection. Publisher evaluation (`reports/release-7500-temporal-publisher.json`) · CCD evaluation (`reports/release-7500-temporal-internal.json`) · Default-model comparison (`reports/release-7500-detector-reference.json`) · Expanded-model comparison (`reports/release-7500-expanded-detector-reference.json`)

### Historical CCD model

The released timing-refined model caught all 75 crashes in the 448-clip internal CCD test. Six of 373 ordinary no-crash clips triggered false alarms, giving 92.6% precision and 100% recall at the locked threshold of 0.513608. It correctly identified camera-vehicle involvement for 36 of 41 own crashes and correctly attributed 25 of 34 third-party crashes.

**Confirming that impact has already happened remains unreliable.** On 41 visually reviewed crash-free excerpts from the same held-out incident recordings, 34 triggered false alarms (82.9%). Across all 75 crash recordings, 71 still triggered when the clip ended half a second before the first annotated crash frame. The held-out crashes represent six recording groups. Independent evaluation on DAD or representative submitted clips remains pending. Detailed results (`reports/internal.json`) · Precision–recall plot (`reports/internal.pr.png`)
