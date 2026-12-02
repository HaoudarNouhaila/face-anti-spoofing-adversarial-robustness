# Face Anti-Spoofing with Swin Transformer and Adversarial Training

## Project Overview

Face recognition systems are exposed to presentation attacks, in which an attacker shows a printed photograph, a screen replay or another artefact of a legitimate user to the camera. Face anti-spoofing (FAS), also called face presentation attack detection, is the binary decision that precedes recognition: is the captured face bona fide (real) or a spoof? Because FAS is a security component, its accuracy on ordinary images is not sufficient; it must also remain reliable when the input is manipulated. Deep classifiers are known to be sensitive to adversarial examples, small input perturbations computed to change the prediction, which makes adversarial robustness a direct concern for biometric security.

This project investigates both dimensions on the LCC-FASD dataset:

1. **Classification performance through transfer learning.** An ImageNet-pretrained Swin Transformer (Swin-B) is adapted to FAS with five fine-tuning strategies, from training only the classification head to full fine-tuning.
2. **Adversarial robustness.** The selected model is evaluated under white-box FGSM and PGD attacks, then retrained with PGD-based adversarial training, and both models are compared on clean and perturbed images.

The complete pipeline is contained in a single Kaggle notebook. All results reported here come from its recorded outputs; no experiment was re-run for this repository. The work was carried out as a group academic project.

## Research Objectives

- Quantify how much of a pretrained Swin-B backbone must be fine-tuned to detect presentation attacks on LCC-FASD.
- Characterise the dataset (class balance, image geometry, low-level image statistics) and derive preprocessing and augmentation choices from it.
- Measure the vulnerability of the fine-tuned model to white-box FGSM and PGD perturbations.
- Assess whether PGD-based adversarial training improves robustness, and at what cost on clean images.

## Dataset

The **Large Crowdcollected Face Anti-Spoofing Dataset (LCC-FASD)** was introduced by Timoshenko et al. (CSIT 2019, [doi:10.1109/CSITechnol.2019.8895208](https://doi.org/10.1109/CSITechnol.2019.8895208)). According to its authors, the spoof images were produced from high-quality recordings of the genuine faces, and the data were collected through crowdsourcing platforms. The experiments use the copy of the dataset published on Kaggle ([faber24/lcc-fasd](https://www.kaggle.com/datasets/faber24/lcc-fasd)). The dataset is not redistributed in this repository.

The three official splits are used as provided: `training` for optimisation, `development` for validation, and `evaluation` as the held-out test set.

| Split | Role | Real (bona fide) | Spoof | Total | Spoof : real |
|---|---|---:|---:|---:|---:|
| Training | optimisation | 1,223 | 7,076 | 8,299 | 5.79 : 1 |
| Development | validation | 405 | 2,543 | 2,948 | 6.28 : 1 |
| Evaluation | test | 314 | 7,266 | 7,580 | 23.14 : 1 |
| **Total** | | **1,942** | **16,885** | **18,827** | **8.69 : 1** |

![LCC-FASD class distribution by split](figures/class_distribution.png)

The dataset is strongly imbalanced: spoof images represent 89.7% of all images and 95.9% of the evaluation split, so a classifier that always predicts "spoof" would reach 95.9% test accuracy. Metrics that remain informative under this imbalance (class-wise error rates, ROC-AUC) are therefore reported alongside accuracy.

**Exploratory analysis.** The notebook examines image geometry, image quality and colour statistics:

- In a random sample of 600 images, every image has a width-to-height ratio of 1.00, with side lengths from 106 to 1,733 pixels (mean 497 pixels). Resizing to 224 x 224 therefore introduces no geometric distortion.
- On a class-balanced sample of 250 real and 250 spoof images, spoof images are on average brighter and more contrasted, while real images have a higher Laplacian variance (a sharpness measure):

| Statistic (balanced sample, n = 500) | Real | Spoof |
|---|---:|---:|
| Mean grey level (brightness) | 111.05 | 120.80 |
| Grey-level standard deviation (contrast) | 56.02 | 63.39 |
| Variance of the Laplacian (sharpness) | 65.34 | 50.26 |

- Pearson correlations between nine low-level statistics and the label (real = 0, spoof = 1) are all weak, the largest being 0.315 for the mean of the blue channel, followed by contrast (0.258) and brightness (0.180). No single low-level statistic separates the classes, which motivates a learned representation.

## Experimental Methodology

The experimental pipeline consists of the following steps, all implemented in [`notebooks/face_anti_spoofing.ipynb`](notebooks/face_anti_spoofing.ipynb):

1. **Data loading.** Images of the three official splits are indexed with their class label (`real` = 0, `spoof` = 1).
2. **Exploratory data analysis.** Class distribution, image dimensions, quality statistics, RGB histograms and feature-label correlations.
3. **Preprocessing.** Resizing to 224 x 224 and normalisation with ImageNet statistics (mean [0.485, 0.456, 0.406], standard deviation [0.229, 0.224, 0.225]) for all splits.
4. **Data augmentation (training split only).** Random horizontal flip (p = 0.5), random rotation (+/-15 degrees) and moderate colour jitter (brightness 0.2, contrast 0.2, saturation 0.1, hue 0.05). Blur and grayscale augmentations were excluded because sharpness and colour statistics differ between the classes.
5. **Class-imbalance handling.** A `WeightedRandomSampler` and class weights in the cross-entropy loss (real 3.3929, spoof 0.5864), both computed from the training split.
6. **Transfer learning.** Five strategies that differ only in which parts of the pretrained Swin-B are updated.
7. **Model training.** Identical optimisation settings for all strategies.
8. **Model evaluation.** Accuracy, precision, F1-score and ROC-AUC on the evaluation split; confusion matrix, ROC curve and classification report for the selected model.
9. **Adversarial robustness evaluation.** White-box FGSM and PGD attacks on the full evaluation split.
10. **Adversarial training.** PGD-based adversarial training initialised from the selected fine-tuned model.
11. **Final comparison.** Baseline and robust models evaluated under clean, FGSM and PGD conditions.

**Training configuration.**

| Setting | Value |
|---|---|
| Input resolution | 224 x 224, ImageNet normalisation |
| Batch size | 32 (260 training, 93 validation and 237 test batches) |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4, trainable parameters only |
| Learning-rate schedule | cosine annealing over the full run |
| Epochs | 10 per strategy |
| Loss | cross-entropy with class weights (real 3.3929, spoof 0.5864) |
| Sampling | `WeightedRandomSampler` with replacement, 8,299 draws per epoch |
| Seed | 42 (Python, NumPy, PyTorch; deterministic cuDNN) |
| Hardware | Kaggle notebook, NVIDIA Tesla T4 GPU |

**Checkpoint used for evaluation.** The training loop is designed to keep the weights with the highest validation F1-score, but it stores them with a shallow `state_dict().copy()`. The stored tensors share memory with the live parameters, so the weights evaluated on the test split and saved to disk are those of the **final epoch** of each run. All reported evaluation-split results therefore correspond to final-epoch weights. The code is kept unchanged so that it matches the recorded outputs; the notebook documents this behaviour where it occurs.

**Metric conventions.** Predictions use the argmax of the two logits (equivalently, a 0.5 threshold on the softmax probability of the spoof class). Precision and F1-score are computed with the spoof class as the positive class (`pos_label=1`), and ROC-AUC uses the predicted probability of the spoof class.

## Model Architecture

The backbone is `swin_base_patch4_window7_224` from the `timm` library, loaded with its default ImageNet-pretrained weights.

- **Patch embedding.** The 224 x 224 image is split into 4 x 4 patches and linearly embedded, giving a 56 x 56 grid of 128-dimensional tokens.
- **Window-based self-attention.** Instead of attending over all tokens, each Swin block computes multi-head self-attention inside non-overlapping 7 x 7 windows. The cost of attention therefore grows linearly with the number of tokens rather than quadratically. A learned relative position bias is added to the attention scores.
- **Shifted windows.** Consecutive blocks alternate between a regular window partition and a partition shifted by half a window. Tokens at the border of a window in one block share a window with their neighbours in the next, so information propagates across windows without global attention.
- **Hierarchical stages.** Four stages with depths (2, 2, 18, 2) and (4, 8, 16, 32) attention heads. Patch-merging layers between stages halve the spatial resolution and double the channel dimension, producing token grids of 56 x 56, 28 x 28, 14 x 14 and 7 x 7 with 128, 256, 512 and 1,024 channels.
- **Classification head.** After a final layer normalisation and global average pooling, the 1,000-class ImageNet head is replaced by a linear layer mapping the 1,024-dimensional feature vector to two logits (real, spoof). The adapted model has **86,745,274 parameters**, of which 2,050 belong to the new head.

## Transfer Learning Strategies

Every strategy starts from the same pretrained weights. All parameters are first frozen, the classification head is always trained, and whole stages are then unfrozen according to the strategy. Stage *k* corresponds to `model.layers[k-1]` in `timm`; each of stages 2-4 includes the patch-merging layer that opens it. The patch embedding and the final layer normalisation are trained only in `finetune_all`.

| Strategy | Trained components | Frozen components | Trainable parameters |
|---|---|---|---:|
| `freeze_all` | classification head | entire backbone | 2,050 (0.0%) |
| `finetune_1` | stage 4 + head | patch embedding, stages 1-3, final norm | 27,306,562 (31.5%) |
| `finetune_2` | stages 3-4 + head | patch embedding, stages 1-2, final norm | 84,624,482 (97.6%) |
| `finetune_3` | stages 2-4 + head | patch embedding, stage 1, final norm | 86,338,802 (99.5%) |
| `finetune_all` | all parameters | none | 86,745,274 (100.0%) |

Stage 3 contains 18 of the 24 transformer blocks, so unfreezing it moves the number of trainable parameters from 31.5% to 97.6% of the model.

## Adversarial Robustness Evaluation

The robustness evaluation measures how the selected model behaves when an attacker can perturb the input image. It follows a **white-box** threat model: each attack is computed with full access to the model being evaluated, its weights and its preprocessing. Both attacks are untargeted, maximise the cross-entropy of the true label and are bounded in L-infinity norm.

- **FGSM** (Fast Gradient Sign Method): one step of size epsilon in the direction of the sign of the input gradient.
- **PGD** (Projected Gradient Descent): a uniform random start in [-epsilon, epsilon], followed by iterative signed-gradient steps of size alpha, each projected back onto the epsilon-ball around the clean image.

| Attack | epsilon | Step size alpha | Steps | Random start |
|---|---:|---:|---:|---|
| FGSM | 0.01 | - | 1 | no |
| PGD | 0.01 | 0.0025 | 10 | yes |

Perturbations are applied to ImageNet-normalised tensors. An epsilon of 0.01 in this space corresponds to about 0.0023 in [0, 1] pixel intensity, roughly 0.58/255, which is below one 8-bit quantisation step. Perturbed inputs are clipped to [-2.118, 2.640], the global range of the normalised values over the three channels. Both models are evaluated on the full evaluation split (7,580 images) under each condition.

On clean images the model only has to separate genuine faces from presentation attacks. Under attack, every image is moved towards the decision boundary along the direction that increases the loss most, so the evaluation measures how much margin the learned decision function keeps around natural images.

## Adversarial Training

PGD-based adversarial training, derived from the min-max formulation of Madry et al. and combined with clean examples in every batch, is applied to the selected `finetune_2` model:

- **Initialisation:** the fine-tuned `finetune_2` weights, with the same trainable components (stages 3-4 and head).
- **Batch composition:** in every mini-batch, the first half of the images is replaced by PGD adversarial examples generated against the current model (epsilon = 0.01, alpha = 0.0025, 7 steps, random start); the second half stays clean. A single class-weighted cross-entropy loss is computed on the concatenated batch. Adversarial examples are generated with the model in training mode.
- **Optimisation:** 6 epochs, AdamW (learning rate 5e-5, weight decay 1e-4), cosine annealing.
- **Validation:** clean development split; the final epoch is also the epoch with the highest validation F1-score (clean validation accuracy 96.71%, F1-score 98.10%).

Adversarial training increases robustness to the perturbations seen during training. It does not provide a guarantee against all possible attacks, in particular stronger, adaptive or physical attacks that were not evaluated here.

![Learning curves of standard fine-tuning and PGD adversarial training](figures/learning_curves.png)

## Experimental Results

**Recorded and derived values.** Tables marked *recorded* reproduce values printed by the notebook. Tables marked *derived* report error counts that the notebook does not print directly: they are the unique integer confusion matrices consistent with the recorded accuracy, precision and F1-score and with the class supports of the evaluation split (314 real, 7,266 spoof). For `finetune_2` on clean images, the derived counts are identical to the confusion matrix recorded in the notebook. Derived values are stored in the CSV columns prefixed with `derived_`. Percentages are rounded to two decimals and ROC-AUC to four decimals.

### Comparison of transfer-learning strategies (recorded)

Evaluation split, final-epoch weights. Validation F1-scores are given for the best epoch and for the final epoch.

| Strategy | Trainable parameters | Val F1 (best epoch) | Val F1 (final epoch) | Test accuracy | Test precision | Test F1-score | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `freeze_all` | 2,050 | 64.51% | 64.51% | 65.24% | 99.74% | 77.90% | 0.9424 |
| `finetune_1` | 27,306,562 | 99.57% | 99.43% | 97.94% | 99.42% | 98.92% | 0.9848 |
| `finetune_2` | 84,624,482 | 99.45% | 99.19% | **98.39%** | 99.60% | **99.16%** | 0.9880 |
| `finetune_3` | 86,338,802 | 98.97% | 98.79% | 97.70% | 99.62% | 98.79% | **0.9915** |
| `finetune_all` | 86,745,274 | 99.35% | 99.23% | 98.21% | 99.56% | 99.06% | 0.9892 |

![Comparison of the transfer-learning strategies](figures/fine_tuning_comparison.png)

**Class-wise errors on the evaluation split (derived).**

| Strategy | Real images classified as spoof | Spoof images classified as real |
|---|---:|---:|
| `freeze_all` | 12 / 314 (3.82%) | 2,623 / 7,266 (36.10%) |
| `finetune_1` | 42 / 314 (13.38%) | 114 / 7,266 (1.57%) |
| `finetune_2` | 29 / 314 (9.24%) | 93 / 7,266 (1.28%) |
| `finetune_3` | 27 / 314 (8.60%) | 147 / 7,266 (2.02%) |
| `finetune_all` | 32 / 314 (10.19%) | 104 / 7,266 (1.43%) |

The first column is the bona fide rejection rate and the second the attack acceptance rate, which correspond to BPCER and to APCER aggregated over attack types in ISO/IEC 30107-3 terminology.

### Selected model: `finetune_2` (recorded)

`finetune_2` obtained the highest evaluation-split accuracy and F1-score and was used for the robustness experiments.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Real (bona fide) | 0.75 | 0.91 | 0.82 | 314 |
| Spoof | 1.00 | 0.99 | 0.99 | 7,266 |
| Macro average | 0.87 | 0.95 | 0.91 | 7,580 |
| Weighted average | 0.99 | 0.98 | 0.98 | 7,580 |

Accuracy 0.98 (98.39%), ROC-AUC 0.9880. Confusion matrix (spoof = positive class): TN = 285, FP = 29, FN = 93, TP = 7,173.

| Confusion matrix | ROC curve |
|---|---|
| ![Confusion matrix of finetune_2](figures/confusion_matrix.png) | ![ROC curve of finetune_2](figures/roc_curve.png) |

The ROC panel is extracted from the figure recorded in the notebook, because the predicted probabilities are not stored.

### Robustness before and after adversarial training (recorded)

Evaluation split (7,580 images), epsilon = 0.01 in normalised input space.

| Condition | Model | Accuracy | Precision | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Clean | Baseline (`finetune_2`) | 98.39% | 99.60% | 99.16% | 0.9880 |
| Clean | PGD adversarial training | 98.26% | 99.09% | 99.09% | 0.9850 |
| FGSM | Baseline (`finetune_2`) | 43.11% | 95.31% | 59.03% | 0.4629 |
| FGSM | PGD adversarial training | 86.53% | 99.26% | 92.50% | 0.9364 |
| PGD-10 | Baseline (`finetune_2`) | 1.33% | 24.34% | 2.63% | 0.0000 |
| PGD-10 | PGD adversarial training | 59.14% | 97.75% | 73.37% | 0.6732 |

Change brought by adversarial training (computed from the full-precision values in the CSV file):

| Condition | Accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|
| Clean | -0.13 pp | -0.07 pp | -0.0030 |
| FGSM | +43.42 pp | +33.46 pp | +0.4735 |
| PGD-10 | +57.81 pp | +70.74 pp | +0.6732 |

![Adversarial robustness before and after PGD adversarial training](figures/adversarial_robustness_comparison.png)

**Class-wise errors under attack (derived).**

| Condition | Model | Real images classified as spoof | Spoof images classified as real |
|---|---|---:|---:|
| Clean | Baseline | 29 / 314 (9.24%) | 93 / 7,266 (1.28%) |
| Clean | PGD adversarial training | 66 / 314 (21.02%) | 66 / 7,266 (0.91%) |
| FGSM | Baseline | 153 / 314 (48.73%) | 4,159 / 7,266 (57.24%) |
| FGSM | PGD adversarial training | 47 / 314 (14.97%) | 974 / 7,266 (13.40%) |
| PGD-10 | Baseline | 314 / 314 (100.00%) | 7,165 / 7,266 (98.61%) |
| PGD-10 | PGD adversarial training | 98 / 314 (31.21%) | 2,999 / 7,266 (41.27%) |

## Discussion

**Transfer-learning strategies.** Training only the classification head is not sufficient: with a frozen backbone, the linear head reaches 65.24% test accuracy and classifies 36.10% of spoof images as real (derived). Unfreezing at least the last stage raises test accuracy above 97.7% and ROC-AUC above 0.98, which shows that the deepest ImageNet features need to be adapted to the presentation-attack cues of LCC-FASD. The four strategies that fine-tune part or all of the backbone are close to one another (97.70-98.39% accuracy, 98.79-99.16% F1-score, 0.9848-0.9915 ROC-AUC). `finetune_2` has the highest accuracy and F1-score, `finetune_3` the highest ROC-AUC, and `finetune_1` the highest validation F1-score. The 0.69-point accuracy gap between the best and worst fine-tuned configurations corresponds to about 52 test images and comes from single runs, so these results do not establish a strict ranking among them. Because stage 3 holds most of the parameters, `finetune_2` is close to full fine-tuning in size, whereas `finetune_1` reaches comparable performance while training 31.5% of the parameters. The validation curve of `finetune_all` drops to 60.39% F1-score at epoch 2 before recovering, an instability not observed when the early stages are frozen.

**Selected model on clean images.** For `finetune_2`, errors are concentrated on the minority class: 9.24% of real faces are rejected, while 1.28% of spoof images are accepted as real. The precision of 0.75 for the real class means that a quarter of the images predicted as real are spoofs, which is a direct consequence of the 23 : 1 imbalance of the evaluation split.

**Vulnerability of the baseline.** Perturbations of about 0.58/255 per pixel are enough to disrupt the fine-tuned model. FGSM reduces accuracy from 98.39% to 43.11% and ROC-AUC to 0.4629, close to chance-level ranking. PGD-10 reduces accuracy to 1.33% and ROC-AUC to 0.0000: the attack inverts almost every decision, rejecting all 314 real faces and accepting 98.61% of the spoof images as real (derived). High clean accuracy therefore provides no indication of robustness, and an attacker able to perturb the input could make presentation attacks pass the FAS stage.

**Effect of adversarial training.** PGD adversarial training raises accuracy under FGSM from 43.11% to 86.53% and under PGD-10 from 1.33% to 59.14%, with ROC-AUC under PGD-10 rising from 0.0000 to 0.6732. Robustness to the single-step FGSM attack is higher than to the iterative PGD attack used during training, consistent with PGD being the stronger attack. The improvement remains partial: under PGD-10, 41.27% of spoof images are still classified as real (derived).

**Clean performance versus robustness.** On clean images, accuracy decreases only from 98.39% to 98.26% and F1-score from 99.16% to 99.09%. The derived class-wise errors show a less favourable trade-off for genuine users: the robust model rejects 21.02% of real faces instead of 9.24%, while the proportion of accepted spoofs decreases from 1.28% to 0.91%. Because real images represent only 4.1% of the evaluation split, accuracy and spoof-class F1-score hide this shift. Adversarial training thus moves the operating point towards rejecting more inputs, which improves security against attacks at the expense of usability for bona fide users.

## Limitations

- **Single run and small minority class.** Each configuration was trained once with one seed, without confidence intervals. With 314 real images in the evaluation split, one additional error changes the real-class recall by 0.32 points, so small differences between configurations are not conclusive.
- **Model selection on the evaluation split.** `finetune_2` was retained on the basis of evaluation-split results, whereas validation F1-score favoured `finetune_1`. The evaluation split was therefore also used for model selection, and the reported test performance of the selected model may be slightly optimistic.
- **Checkpoint selection.** The evaluated weights are those of the final epoch rather than the best validation epoch (see Training configuration). The comparison between strategies is consistent, since all of them are evaluated after 10 epochs.
- **Metrics under class imbalance.** Accuracy, precision and F1-score computed with spoof as the positive class are dominated by the majority class. Class-wise error rates were not logged by the notebook and are derived here from the recorded metrics.
- **Double imbalance correction.** The weighted sampler already balances classes within mini-batches, and the class-weighted loss further up-weights real images. This combination biases decisions towards the real class, which is consistent with the behaviour of `freeze_all`.
- **Scope of the robustness evaluation.** A single perturbation budget (epsilon = 0.01 in normalised space, about 0.58/255) was evaluated, with the same attack family and budget as used during adversarial training, clipping to a global rather than per-channel range, and no adaptive attack, perturbation-budget sweep or physical-world attack. The robustness figures apply to this setting only.
- **Intra-dataset evaluation.** All results are obtained on LCC-FASD splits; generalisation to other datasets, capture devices or attack types was not assessed.
- **Software versions.** Library versions and the exact `timm` pretrained tag were not recorded in the notebook, which may lead to small numerical differences when the experiments are reproduced.

## Repository Structure

```
face-anti-spoofing-adversarial-robustness/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── face_anti_spoofing.ipynb          # complete pipeline with recorded outputs
├── results/
│   ├── fine_tuning_results.csv           # five strategies: recorded metrics and derived error counts
│   ├── adversarial_robustness_results.csv # baseline and robust models under clean, FGSM and PGD
│   └── training_history.csv              # per-epoch training and validation metrics of all runs
└── figures/
    ├── class_distribution.png
    ├── learning_curves.png
    ├── fine_tuning_comparison.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── adversarial_robustness_comparison.png
```

In the CSV files, metrics are stored as fractions in [0, 1] with the precision printed by the notebook. Values printed as percentages with two decimals are converted without rounding (for example, 98.39% is stored as 0.9839). Columns prefixed with `derived_` contain the derived error counts and rates described in Experimental Results. The figures were generated from these CSV files, except the ROC panel, which is extracted from the notebook output.

## Installation

```bash
git clone https://github.com/HaoudarNouhaila/face-anti-spoofing-adversarial-robustness.git
cd face-anti-spoofing-adversarial-robustness
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter
```

For GPU execution, install the PyTorch build that matches the local CUDA version, following the instructions on [pytorch.org](https://pytorch.org/get-started/locally/), before installing the other requirements. The original Kaggle environment used Python 3.12; package versions were not pinned because they were not recorded during the experiments.

## Reproducibility

The results presented in this repository come from the original experiments executed on Kaggle on 5 April 2026. The repository was not re-executed: the notebook, CSV files and figures report or are generated from the recorded outputs of that run.

**On Kaggle.**

1. Create a notebook from `notebooks/face_anti_spoofing.ipynb`.
2. Add the dataset [faber24/lcc-fasd](https://www.kaggle.com/datasets/faber24/lcc-fasd) as input. The second code cell searches `/kaggle/input` for the folder that contains `LCC_FASD_training`, `LCC_FASD_development` and `LCC_FASD_evaluation`, and sets `DATASET_PATH` automatically.
3. Enable a GPU accelerator (the original run used an NVIDIA Tesla T4) and internet access, which `timm` needs to download the pretrained Swin-B weights.
4. Run all cells.

**In another environment.** Place the dataset so that the three split folders, each containing `real/` and `spoof/` subfolders, are located in one directory, then set `BASE` in the second code cell (or `DATASET_PATH` directly) to that location. A CUDA GPU is required in practice.

**Compute and storage.** On a Tesla T4, the five fine-tuning runs took about 3.6 hours, adversarial training about 2.1 hours (about 21 minutes per epoch), and the final clean, FGSM and PGD evaluation of both models about 1.7 hours. The notebook writes one checkpoint per run to the working directory (about 350 MB each); checkpoints are not included in this repository.

**Determinism.** Seeds are fixed and cuDNN is set to deterministic mode, but data loading with several workers, GPU kernels and library versions can still produce small run-to-run differences.

## Technologies

- **Language and environment:** Python 3.12, Jupyter notebook on Kaggle, NVIDIA Tesla T4 GPU
- **Deep learning:** PyTorch, torchvision (datasets, transforms, data loading), timm (pretrained Swin Transformer)
- **Adversarial attacks and training:** FGSM, PGD and PGD-based adversarial training implemented directly in PyTorch
- **Evaluation:** scikit-learn (accuracy, precision, F1-score, ROC-AUC, confusion matrix, classification report)
- **Data analysis and visualisation:** NumPy, pandas, Matplotlib, seaborn, OpenCV, Pillow

## References

- D. Timoshenko, K. Simonchik, V. Shutov, P. Zhelezneva, V. Grishkin. *Large Crowdcollected Facial Anti-Spoofing Dataset.* Computer Science and Information Technologies (CSIT), 2019. [doi:10.1109/CSITechnol.2019.8895208](https://doi.org/10.1109/CSITechnol.2019.8895208)
- Z. Liu et al. *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.* ICCV, 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
- I. J. Goodfellow, J. Shlens, C. Szegedy. *Explaining and Harnessing Adversarial Examples.* ICLR, 2015. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
- A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR, 2018. [arXiv:1706.06083](https://arxiv.org/abs/1706.06083)
- R. Wightman. *PyTorch Image Models (timm).* [github.com/huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models)

## License and Data Use

No open-source license is attached to this repository; all rights are reserved by the project authors. The LCC-FASD dataset and the pretrained Swin Transformer weights are provided by their respective owners under their own terms and are not redistributed here.
