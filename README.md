# Labels influenced by the old model: code and results

This folder repeats the results of the paper **The Old Model Grades Its Successor: How AI-Influenced Labels Block Good Updates of Medical Image Classifiers** (manuscript in preparation).

A hospital compares a new AI model with the one in use. If the people who write the labels saw the answer of the old model, they repeat some of its mistakes, and the comparison favours the old model. The paper gives the size of this bias, shows it in public data from radiologists, and tests ways to remove it with real networks and simulated readers.

## Repeat the results

Python 3.11 or newer. No GPU is needed.

```
pip install -r requirements.txt
python run_all.py
```

This downloads two public data sets (45 MB), repeats every analysis, and ends by comparing the results with the numbers in the paper and with the original run. The simulation is the longest step; it uses half of the processor cores. Set `--workers` in `simulate_readers.py` to change that. If the download from the Open Science Framework is slow, get `data_public.txt.gz` from https://osf.io/z7apq/ in a browser and save it as `data/collab_cxr.txt.gz`.

## Files

| File | Purpose | Paper |
|---|---|---|
| `anchored_labels.py` | The bias formula, the simulated readers, the approval tests, the sample size | Sections 3, 5, 6 |
| `check_theory.py` | Numerical check of the theory | Section 3 |
| `analyse_radiologists.py` | Radiologists with and without an AI | Section 4 |
| `train_networks.py` | Training of the 240 networks (GPU) | Section 5 |
| `simulate_readers.py` | Eight ways to obtain labels, 562 updates, seven kinds of reader | Section 5 |
| `analyse_experiment.py` | Approval rates, hypotheses H1 to H4, analyses without weak networks | Section 5 |
| `sample_size.py` | Images and blind readings needed | Section 6 |
| `make_figures.py` | The two figures | Sections 4, 5 |
| `check_paper.py` | Compares the results with the paper | all |
| `data/bank.npz` | Answers and confidence of the 240 networks on the test images, with the true classes | Section 5 |
| `kaggle_run/` | The original notebook with its output, and its result file | Section 5 |
| `results/` | All tables and figures, as made by `run_all.py` | all |

## Use it on your own models

You need the answers of both models on the same images, the recorded labels, and blind labels for the images on which the models disagree. All are arrays of class numbers.

```python
import numpy as np
from anchored_labels import images_needed, sign_test

print(images_needed(gain=0.02, churn=0.10))      # how many images are needed, before looking at any result

flips = old != new                               # read these images again without showing any model output
labels = np.where(flips, blind_labels, recorded_labels)
print("approve the new model:", sign_test(old, new, labels))
```

This code is for research. It is not a medical device and has not been validated for clinical decisions. The test looks only at accuracy, so the images that the new model gets wrong and the old one got right must still be inspected.

## What to know before reusing the results

- The readers in Section 5 are simulated. Only Section 4 uses real readers, and there the "new model" is a panel of radiologists.
- H1 to H4 and their limits were written down before the experiment was run, but were not registered publicly. The radiologist analysis and the analyses without weak networks were not planned in advance.
- Training again gives slightly different networks. The versions of the training libraries on Kaggle were not recorded. The statistics start from the saved answers in `data/bank.npz` and give the same result on every run.
- The original run ordered images with equal confidence in a way that depends on the processor. The code here uses a fixed order. This changes only the two settings in which `r` follows the confidence of the old model, by at most 2 of 100 repeats for a single update; `check_paper.py` checks this limit.
- `formula_correction` is included because the paper tests it. It is unsafe when readers make ordinary mistakes; do not use it for decisions.

## Data and licences

The code is under the MIT licence (see `LICENSE`). The data keep their own licences:

- **Collab-CXR**, https://osf.io/z7apq/, CC BY 4.0. Downloaded, not included.
- **HAIID**, https://github.com/kailas-v/human-ai-interactions, MIT. Downloaded, not included.
- **MedMNIST v2**, https://medmnist.com/. `data/bank.npz` contains the class labels of 4,500 images per data set and seed, but no images. BloodMNIST, PathMNIST and OrganCMNIST are CC BY 4.0. DermaMNIST is CC BY-NC 4.0, so the skin part of `data/bank.npz` may not be used commercially.

Please cite the original data papers as well as ours.
