# Border AI

**Primary triage of bacterial pneumonia on chest X-rays with edge artificial intelligence for rural primary care facilities**

Master's thesis in Systems and Computer Engineering · Universidad Nacional Mayor de San Marcos, Graduate Unit of the Faculty of Systems and Computer Engineering
**Author:** Johann Gerardo Miranda Cárdenas · **Advisor:** Dr. Luis Antonio Bravo Roldán · Lima, 2026

> **Project status:** work in progress up to Chapter III (Methodology). There are no experimental results yet; performance values will be reported once the design below is executed. A Spanish version is available in [README.es.md](README.es.md).

---

## 1. The problem

Bacterial pneumonia needs antibiotics right away, but rural primary care facilities in Peru face three gaps at once:

1. **No radiologist is available** when the X-ray is taken, so the reading arrives late.
2. **The laboratory processes samples with no clinical priority.**
3. **Connectivity is limited**, and information security policies prevent the use of cloud-based AI.

The result is a slow chain (X-ray, wait for a reading, unprioritized lab work) that delays treatment of bacterial cases.

The literature makes the picture harder. Telling bacterial from viral pneumonia with neural networks is the difficult task: when data leakage is controlled or lab-confirmed labels are used, AUC drops to **0.76–0.92**, far below the 97–100 % reported by studies that do not split by patient. In addition, almost no study measures latency, energy, or temperature on low-cost hardware, or integrates the model into a real clinical workflow.

## 2. The proposal

**Border AI** is a triage system that runs on an edge device next to the X-ray station, **with no cloud connection**. It estimates the probability of bacterial or viral pneumonia so the laboratory analyzes suspected cases first, while the physician confirms or corrects the result.

![Border AI pipeline: from the image to data governance](figuras/fig_pipeline.png)
*Figure 1. The five pipeline stages, from data to governance of the validated repository (diagram in Spanish, from the thesis).*

## 3. Objectives and hypotheses

**General objective:** develop Border AI to prioritize timely laboratory analysis of suspected bacterial pneumonia cases at rural X-ray stations.

| Specific objective | Type | Evaluated with |
|---|---|---|
| **SO1** Design the pipeline architecture | Proposition P1 | Expert review |
| **SO2** Curate a dataset with confirmed diagnosis | Proposition P2 | Specialist consensus |
| **SO3** Compare 5 models by bacterial sensitivity | **Hypothesis H1** | Friedman and Cochran's Q |
| **SO4** Evaluate every configuration (architecture × preprocessing × device) | Criterion SC1 | Exhaustive benchmarking |
| **SO5** Relate sensitivity to hardware resources | **Hypothesis H2** | Spearman correlation |
| **SO6** Select the optimal (S1) and robust (S2) configurations | Criterion SC2 | Pareto + TOPSIS/AHP, Kendall's W > 0.95 |
| **SO7** Validate S1 and S2 against the specialist | **Hypothesis H3** | Cohen's kappa |

All tests use α = 0.05.

![Conceptual model of the research](figuras/fig_modelo_conceptual.png)
*Figure 2. Conceptual model: inputs, the Border AI artifact, and the dependent variables that test H1, H2, and H3 (diagram in Spanish, from the thesis).*

## 4. Data

The study uses the public dataset by **Kermany et al. (2018)**, distributed on Kaggle as *Chest X-Ray Images (Pneumonia)* (CC BY 4.0 license). It contains anteroposterior chest X-rays of children aged 1 to 5 from the Guangzhou Women and Children's Medical Center, with the diagnosis assigned by two expert physicians and a third one reviewing the evaluation set.

The etiological class is not in the folder name but in the file name (`person[id]_bacteria_[n].jpeg`, `person[id]_virus_[n].jpeg`), which yields the three classes and the patient identifier.

![Dataset samples by class](figuras/fig_muestras_dataset.png)
*Figure 3. Four X-rays per class. Bacterial cases tend to show a dense, localized opacity; viral cases a faint, diffuse haze in both lungs.*

![Class distribution and original split](figuras/fig_distribucion_clases.png)
*Figure 4. (a) The bacterial class is almost half of the dataset. (b) The original Kaggle split has only 16 validation images, none of them viral, and does not guarantee patient-level separation; that is why the data is re-split.*

| Class | Images | Share |
|---|---:|---:|
| Normal | 1,583 | 27.0 % |
| Bacterial pneumonia | 2,780 | 47.5 % |
| Viral pneumonia | 1,493 | 25.5 % |
| **Total** | **5,856** | 100 % |

Image sizes vary widely (from about 400 to more than 2,500 pixels wide), so every image is brought to a common 224 × 224 input.

![Original resolutions](figuras/fig_resoluciones.png)
*Figure 5. Width and height of a random sample of 150 images, compared with the model input size.*

**Stated limitation:** the dataset is pediatric, single-center, and has no case-by-case microbiological confirmation. This external-validity limitation is addressed in SO7 with institutional X-rays.

## 5. Method

**Quantitative approach** under **Design Science Research (DSRM)** with FEDS evaluation, with data work organized in the six phases of **CRISP-DM**. Applied, technological research; the design is a **repeated-measures computational experiment** (paired), extended to a **full factorial** design for SO4.

### 5.1 Compared models

| Code | Model | Principle | Parameters | Output |
|---|---|---|---:|---|
| M1 | VGG-16 | Stacked 3 × 3 convolutions | ≈ 138 M | 3 classes |
| M2 | ResNet-50 (baseline) | Residual blocks | ≈ 25.6 M | 3 classes |
| M3 | EfficientNet-B0 | Compound scaling, separable convolutions | ≈ 5.3 M | 3 classes |
| M4 | Hybrid CNN-ViT (R50 + ViT-B/16) | Local features + global self-attention | ≈ 98 M | 3 classes |
| M5 | One-class convolutional autoencoder (AE-NB) | High reconstruction error = "non-bacterial" | TBD | 2 classes |

The models were chosen for their presence in prior work, the diversity of their inductive bias, their range of complexity (from ~5 to ~138 M parameters, useful for H2), and the availability of open pretrained weights. Since M5 is binary, all five are compared on the **triage decision** (bacterial vs. non-bacterial).

### 5.2 Experimental procedure

1. **Quality control.** A script inventories every file (class, patient, readability, hash-based duplicates, dimensions).
2. **Patient-level split.** 80 % development and 20 % held-out test, stratified by class. Within development, 5-fold group cross-validation repeated twice, giving **N = 10 blocks**; 15 % of each training fold is kept for calibration.
3. **Base preprocessing** (same for all models): grayscale, [0, 1] range, 224 × 224, and ImageNet normalization. Moderate augmentation (±10° rotation, ±10 % scale, brightness, and contrast), **no horizontal flips** because they alter anatomy. CLAHE, noise filtering, and lung segmentation are the factor of the SO4 factorial design.
4. **Training.** M1–M4 start from ImageNet weights, with Adam (lr = 1 × 10⁻⁴), batch size 32, up to 50 epochs with early stopping (patience 7), and class-weighted cross-entropy. M5 is trained from scratch on bacterial X-rays only.
5. **Calibration and threshold.** Temperature scaling, and the threshold that maximizes specificity subject to **sensitivity ≥ 0.90**. The threshold is fixed before looking at the test set and is never readjusted.
6. **Evaluation and explainability.** Metrics over the 10 blocks and on the held-out test set; Grad-CAM maps (M1–M4) and reconstruction-error maps (M5) for specialist review.

![Preprocessing example](figuras/fig_preprocesamiento.png)
*Figure 6. Illustrative example of the preprocessing techniques on a bacterial X-ray from the dataset.*

### 5.3 Primary metric: bacterial sensitivity

In triage, errors do not cost the same. A **false positive** only moves a sample forward in the lab queue; a **false negative** leaves a bacterial patient without the antibiotic they need. That is why the primary metric is sensitivity for the bacterial class, with a minimum of **S ≥ 0.90**. The **bacterial F1** and the **confusion matrix** act as controls, because a model that labels everything as bacterial would have sensitivity 1 but would flood the lab. Specificity, PPV, and ROC-AUC are also reported, with 95 % Wilson intervals.

### 5.4 Hypothesis testing

| Hypothesis | Data | Test | Post hoc / effect size |
|---|---|---|---|
| H1 per fold | S and F1 of 5 models over 10 blocks | Friedman (χ², 4 df) | Nemenyi (CD diagram), Wilcoxon-Holm vs. M2; Kendall's W |
| H1 per image | 0/1 detection of each bacterial case in the held-out test | Cochran's Q | McNemar with Holm correction |
| H2 | Sensitivity vs. latency, energy, and temperature per configuration | Spearman | ρ with 95 % CI |
| H3 | S1/S2 diagnosis vs. the specialist | Cohen's kappa | Landis and Koch scale |
| SC2 | Rankings from the multi-criteria protocol | Kendall's W | Success if W > 0.95 |

### 5.5 Hardware, selection, and clinical validation

Each configuration is exported to a portable format and run on the edge device to measure **latency** (median and p95), **power and energy per inference**, and **peak temperature** (SO4). H2 is tested on that matrix (SO5). Configurations with S < 0.90 are then discarded, the Pareto front is computed, and it is ranked with **TOPSIS** using **AHP** weights from specialists: **S1** is the non-dominated configuration with the highest sensitivity and **S2** the one with the highest closeness coefficient (SO6). Finally, S1 and S2 are compared with the specialist on institutional X-rays (SO7).

## 6. Tools

Python · PyTorch · timm · scikit-learn · SciPy · statsmodels · scikit-posthocs · OpenCV · ONNX (FP16/INT8 quantization at the edge).

## 7. Ethics and reporting

The experimental phase uses public, anonymized data. The clinical validation (SO7) will be submitted to a registered research ethics committee, following the rules of Peru's Ministry of Health; images are pseudonymized on the device and never leave the intranet. The report will follow **STARD-AI**, **TRIPOD+AI**, and **CLAIM**, and the code, patient-level splits, and configurations are version-controlled so the experiment can be reproduced.

## 8. To do

- [ ] Define the edge device(s) for the factorial design.
- [ ] Confirm final counts and the number of patients per class with the quality-control script.
- [ ] Set the architecture and parameter count of the AE-NB (M5).
- [ ] Run the experiments and complete Results, Discussion, and Conclusions.

## Dataset reference

Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.e9. Data: Mooney, P. (2018). *Chest X-Ray Images (Pneumonia)*, Kaggle. CC BY 4.0 license.
