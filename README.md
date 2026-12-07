# Structural Object Recognition

Code, ontology, trained models and data for the paper "Structural Object Recognition Using Ontological Knowledge over Frozen Open-Vocabulary Detectors".

A frozen OWLv2 detector finds parts and wholes from text prompts. One OWL ontology states the part types, the prompt words and the layout intervals. Three modules use it at inference time: re-scoring of part detections, grouping of parts by object instance, and composition of a whole from its parts with the class name withheld.

## Install

Python 3.11 or later.

```
pip install -e .
```

The dependencies are pinned in `pyproject.toml`. Everything runs on a CPU.

## Data

```
python -m src fetch
```

The command downloads the ontology of the semantic-PASCAL-Part dataset at a pinned commit and `data.zip` (150 MB) from the release, and checks the SHA-256 of both. `--archive` takes a local copy of `data.zip` in place of the download.

The archive extracts into `data/` (182 MB) and holds no images.

| Folder | Content |
|---|---|
| `data/detections` | Detections of OWLv2, Grounding DINO and YOLO-World on images of semantic-PASCAL-Part, stored with the annotated boxes, and CLIP embeddings of the detected crops |
| `data/scores` | Scores of the re-scorer runs behind the paper. For the five runs behind the mean gain and its p values, only the AP of each run is kept |

## Reproduce the numbers

```
python -m src results
```

The command recomputes the numbers of Section 6 and prints them by section. It takes about 4 minutes on a CPU. `--section 6.2` runs one section, and the names are `6.1`, `Table 2`, `6.2`, `Table 1` and `6.3`. `--jitter` adds the row of Section 6.3 that moves every interval bound at random, which takes about 3 minutes more.

An excerpt of the output:

```
6.1 Re-scoring
  test images                                  877
  images per class                             221 210 140 77 60 27 12 130
  AP at 0.30, raw detector                     0.629
  AP at 0.30, re-scorer                        0.682
  ...
```

## Run on your own image

```
python -m src demo photo.jpg dog
```

The classes are aeroplane, bicycle, car, cat, cow, dog, horse and sheep. Composition covers the five animal classes only. The command runs OWLv2, CLIP and the three modules. It prints the eight best parts by the new score, the detected wholes they join and the composed wholes, and writes `photo_sor.png` with one panel per module. `--out` sets another file name. The command needs the dataset ontology that `python -m src fetch` puts in place. The first run downloads the checkpoints `google/owlv2-base-patch16-ensemble` and `openai/clip-vit-base-patch32` from HuggingFace. After that a run takes about 12 seconds on a CPU.

## What is where

| What | Where |
|---|---|
| Commands | `src/__main__.py` runs `src/commands/` |
| Re-scoring (Section 4.1) | `src/method/rescoring.py` |
| Grouping (Section 4.2) | `src/method/grouping.py` |
| Composition (Section 4.3, Algorithm 1) | `src/method/composition.py` |
| Ontology O | `src/method/structural-objects.owl`, read by `src/method/ontology.py` |
| Query prompts | `build_part_prompts` in `src/detection/pipeline.py` joins the species word and each part word of the ontology. Composition uses the generic word of the ontology and `PARTS` in `src/method/composition.py` |
| Features of the re-scorer | `GEOMETRIC_FEATURES`, `_compute_features` and `_build_node_features` in `src/method/rescoring.py` |
| Features of grouping | `compute_pair_features` and `LEARNED_RULES` in `src/method/grouping.py` |
| Constants of Algorithm 1 | `CompositionConstants` in `src/method/composition.py` |
| Detector and CLIP | `src/detection/detectors.py`, `src/detection/embeddings.py` |
| Experiments of Section 6 | `src/experiments/`, metrics and statistics in `src/evaluation/` |
| Image identifiers | `image_ids.json` |
| Lines that `python -m src results` prints | `results_labels.json` |

`image_ids.json` lists the image names of the dataset without extension. Its keys are the task, the split (`test` or `trainval`) and the class. The tasks are `rescoring` (images with one instance), `grouping` (images with several instances) and `composition` (the five animal classes).

A line of `results_labels.json` has a label, the path of its value in the computed records and the name of a print format in `src/commands/results.py`. The values are computed on every run.

## Trained modules

The training code is not part of this repository. The settings below are those of the runs behind `models/`.

| | Re-scorer | Grouping |
|---|---|---|
| Model | Message-passing network: input batch normalisation, layers of 128 and 64 units with a context term, one output unit, ReLU, dropout 0.1 | Logistic regression on standardised features |
| Input | 542 values per detection: CLIP embedding (512), 11 geometric features, 19 part words one-hot | 26 values per part and candidate whole in the full mode, fewer in the other three modes |
| Label | Detection matches an annotated part of its prompt at IoU 0.30 | Candidate whole matches the whole of the part's owner at IoU 0.50 |
| Training data | 1222 trainval images of the eight classes, 215 more for validation (15 percent, at least 20) | 988 trainval images with several instances, each matched part whose owner's whole is a candidate, paired with every candidate whole |
| Loss | Binary cross-entropy, positive weight set to negatives over positives | Log-likelihood with L2 penalty 1.0, none on the bias |
| Optimiser | Adam, learning rate 1e-3, weight decay 1e-4, one full-batch step per epoch | Newton steps from zero weights, at most 30, stop when the largest step is below 1e-7 |
| Length | 150 epochs at most, validation AP at IoU 0.30 every third epoch, best state kept, stop after 25 validations without gain | Deterministic |
| Seed | 42 | None |

A candidate whole of a part is a detected whole that covers at least 30 percent of the part box.

`models/rescorer.pt` is a separate training run with seed 42, and `python -m src demo` uses it. The re-scoring numbers of the paper are recomputed from the files of the paper's own runs in `data/scores`.

`models/grouping.json` holds the fitted logistic models, one per feature mode for each of five groups: OWLv2, OWLv2 under the ontology without its interval axioms, Grounding DINO with one caption, Grounding DINO per prompt and YOLO-World.

## Licence

The code is released under the MIT licence, see `LICENSE`.
