# AURELIS

Experimental AI-based chest X-ray classification research prototype.

## Current serving model

- Architecture: ResNet-18 using transfer learning.
- Live inference runtime: ONNX Runtime CPU execution.
- Model artifact: AURELIS Hugging Face model repository.
- Dataset reference: Chest X-Ray Images (Pneumonia), Kermany et al. (2018), Mendeley Data V2, DOI: 10.17632/rscbjbr9sj.2.
- Independent benchmark values currently recorded in final_metrics.json: accuracy 83.01%, pneumonia precision 79.22%, pneumonia recall 98.72%, pneumonia F1 87.90%, specificity 56.84% (624 test images). These are previously recorded research benchmark values, not clinical validation.

## Live application

https://aurelis-pfr1.onrender.com

## Implemented research features

### 1. Batch inference

Supports multiple JPG/JPEG/PNG uploads and ZIP archives containing those image types. Each image receives an independent result row; unreadable files and inference failures are isolated. Results export as UTF-8 CSV. ZIP entries are read in memory and never extracted to the server filesystem. Limits include 100 batch entries, 12 MiB per image, 80 MiB uncompressed per archive, 100 MiB combined upload/expanded data, and 25 million pixels per image.

### 2. Occlusion sensitivity explanations

Computes class-score changes after replacing sliding image patches with the image-channel mean. Produces a signed sensitivity heatmap and overlay. This visualizes model sensitivity, not lesion localization or clinical evidence.

### 3. Calibration and threshold analysis

Accepts a labelled prediction CSV with a binary label column (0/NORMAL or 1/PNEUMONIA) and a probability_pneumonia column containing the model's P(PNEUMONIA) score from 0 to 1. Reports Brier score, equal-width expected calibration error (ECE), reliability-bin observations, confusion counts and derived metrics at the selected threshold, plus a 0.00–1.00 threshold sweep with CSV export. It rejects missing, malformed, non-finite, or out-of-range data rather than silently dropping rows. Metrics are calculated only from supplied labelled observations.

### 4. Automated research report generator

Generates PDF, CSV, and JSON packages from the existing independent benchmark artifact, latest in-memory batch inference, calibration analysis, or occlusion explanation. Reports include source, UTC generation time, experiment type, real summary/metric values, and research-only limitations. Batch reports contain processing counts and predictions only; they do not claim accuracy without ground-truth labels. Uploaded images and original image filenames are not embedded in batch reports.

### 5. Reproducible PyTorch training and ONNX export pipeline

The training scripts use a consistent repository-root import layout and are separated from the lightweight Render serving dependencies. They provide deterministic seed setup, stratified train/validation splitting, a held-out test directory that has been previously inspected (not an untouched confirmatory holdout), ResNet-18 training with AdamW, validation-loss checkpoint selection, optimizer-state checkpointing and resumable runs, versioned run folders, SHA-256 checkpoint checksums, independent test evaluation, dynamic-batch ONNX export, ONNX graph validation, CPU Runtime verification and PyTorch-versus-ONNX logit parity checks for batch sizes 1 and 3.

An optional preparation script downloads the public Hugging Face mirror pinned to a specific dataset revision. The mirror reports 5,856 images: 5,216 train, 16 validation and 624 test rows, under CC-BY-4.0. The 16-image upstream validation split is retained separately; the trainer creates its own stratified validation subset from the training split and does not use test images during optimization.

### 6. AURELIS Foundation Model Lab (SimCLR)

The Foundation Model Lab adds self-supervised contrastive pretraining for a ResNet-18 image encoder. It creates two independently augmented views per training image and optimizes the symmetric NT-Xent objective without using class labels during representation learning. The augmentation pipeline intentionally avoids horizontal flipping to preserve radiographic laterality. The pretraining loader reads only the pinned dataset's training directory; validation and test directories are not exposed to the contrastive objective.

The resulting checkpoint stores the encoder and projection-head weights, training configuration, per-epoch contrastive loss, a content-based SHA-256 fingerprint of the pretraining image corpus, and a checkpoint checksum. A frozen-encoder linear probe is fitted only on the internal training split and reported separately on validation and test splits. The encoder can initialize the existing supervised classifier with `--foundation-checkpoint`; the downstream classifier is selected using the internal validation split and evaluated separately.

#### First completed end-to-end run (unweighted research benchmark)

The first full CPU run used 5,216 training images for five SimCLR epochs. NT-Xent loss decreased from 1.28255 to 0.47340. The frozen-encoder linear probe achieved 80.13% accuracy, 74.19% balanced accuracy, 76.71% pneumonia precision, 97.95% pneumonia recall, and 0.9336 ROC-AUC on the 624-image test split.

The initial 10-epoch supervised fine-tuning run achieved 74.68% test accuracy, 66.32% balanced accuracy, 71.25% pneumonia precision, 99.74% pneumonia recall, 83.12% pneumonia F1, and 0.9432 ROC-AUC. Normal-class recall was 33.33%, so this checkpoint was not approved to replace the existing serving model. The large validation-to-test gap was retained as a research finding.

#### Second end-to-end run (inverse-frequency class-weighted objective)

A second supervised fine-tuning run used inverse-frequency class weights calculated exclusively from the 4,433-image internal training subset (NORMAL 1.9443; PNEUMONIA 0.6731). The best checkpoint was selected at epoch 7 by internal validation loss. On the same 624-image test split, the run recorded:

- Accuracy: 83.65%
- Balanced accuracy: 78.38%
- Pneumonia precision: 79.51%
- Pneumonia recall: 99.49%
- Pneumonia F1: 88.38%
- Specificity / NORMAL recall: 57.26%
- ROC-AUC: 0.9570
- Confusion counts: TN 134, FP 100, FN 2, TP 388

This is a substantial improvement over the first fine-tuning run on the reported metrics, including an increase in NORMAL recall from 33.33% to 57.26%. However, specificity remains limited and 100 NORMAL images were classified as PNEUMONIA. The class-weighted checkpoint is therefore **not approved to replace the existing serving model**.

**Important evaluation limitation:** the second experiment was motivated by findings from the first experiment on this same test split. Although the test directory was not used for gradient updates or epoch selection, the split had already been inspected and influenced the decision to introduce class weighting. Consequently, the second run's figures are exploratory, not a fresh unbiased final estimate. A new external dataset or a genuinely untouched holdout is required for confirmatory model comparison.

The frozen-encoder linear probe's test metrics were 80.13% accuracy, 74.19% balanced accuracy, 76.71% pneumonia precision, 97.95% pneumonia recall and 0.9336 ROC-AUC. Its internal validation accuracy was 96.55%, illustrating a material validation-to-test generalization gap.

The second run exported a dynamic-batch ONNX model. ONNX graph validation and PyTorch/ONNX logit parity passed for batch sizes 1 and 3, with maximum absolute errors of 8.34e-7 and 1.91e-6 respectively (tolerance 1e-4). The final GitHub Actions artifact ZIP was independently downloaded and its SHA-256 digest verified as `eb7aba50f7d0063833c9a4aaa6264c473086de5753bcbebeea14630e1877ca06`. The artifact contains the SimCLR checkpoint, fine-tuned checkpoint, ONNX model, metadata, training history, linear-probe metrics and test-evaluation JSON.

The latest automated verification workflow passed **121 tests with 9 non-blocking warnings**, and all checked CLI entry points completed their help/argument validation. Coverage includes SimCLR, MAE-style and DINO-inspired pretraining, frozen linear/k-NN probes, training-only embedding diagnostics, ViT fine-tuning, exact training-data fingerprints, class-balanced training metadata, strict package validators, and ONNX parity. The SimCLR, MAE and DINO full reproducibility runs are validated separately; a green unit-test workflow alone does not mean those experiment packages have passed their end-to-end validation. These research results do not constitute clinical validation, external-site generalization, or deployment approval.

Run self-supervised pretraining:

    python foundation_model.py --data-dir data/chest_xray --output-dir models/foundation --epochs 5 --batch-size 32 --temperature 0.2 --seed 42

Fine-tune a supervised classifier from the foundation encoder:

    python train.py --data-dir data/chest_xray --epochs 10 --batch-size 32 --seed 42 --run-id aurelis-simclr-finetune --no-pretrained --foundation-checkpoint models/foundation/aurelis_resnet18_simclr.pt

The automated `AURELIS foundation pretraining and evaluation` workflow performs dataset preparation, self-supervised pretraining, supervised fine-tuning, test evaluation, ONNX export/parity checks, and artifact packaging. The foundation checkpoint is a research representation, not a validated medical model. The public serving model is not automatically replaced.

### Additional Vision Transformer foundation methods

The Foundation Model Lab also includes two configurable ViT research tracks:

- **MAE-style masked autoencoding:** randomly masks image patches, encodes visible patches, and learns to reconstruct the masked patch content. The encoder is saved separately for downstream transfer.
- **DINO-inspired self-distillation:** trains a student ViT against an exponential-moving-average teacher, with cross-view consistency and a moving output centre. This is an educational DINO-inspired implementation, not a claim of exact DINOv2 reproduction.

Both pretraining loaders read only `data/chest_xray/train` and discard class labels during self-supervised learning. The frozen encoder can be evaluated using both a logistic-regression linear probe and a distance-weighted k-nearest-neighbour (k-NN) probe. The probe report also includes training-only embedding spectrum and geometry diagnostics (effective rank, feature dispersion, within-class radius, and between-class centroid separation), with explicit provenance and no claim of external-domain or clinical validity. The downstream ViT training script fine-tunes the encoder and classifier using the internal supervised training subset, calculates inverse-frequency class weights from that subset only, selects the checkpoint using internal validation loss, and evaluates the test split after selection.

A package validator checks the foundation checkpoint hash and dataset fingerprint, training-only probe metadata, fine-tuning provenance, ONNX SHA-256, and batch-1/batch-3 runtime parity before an experiment artifact is published. A complete, reproducible MAE or DINO pipeline is available through the GitHub Actions workflow `.github/workflows/foundation-vit-variants.yml`. It performs dataset preparation, self-supervised pretraining, linear and k-NN evaluation, supervised ViT fine-tuning, ONNX export, dynamic-batch ONNX Runtime checks, and artifact packaging. A full dataset experiment is started by committing `training/vit-foundation-trigger.json` with `method` set to `mae` or `dino`; each run is identified by its commit and produces a downloadable artifact. The workflow runs on CPU and may take substantial time.

Frozen-encoder reports from multiple methods can be compared with `compare_foundation_reports.py`; it requires matching seed, class order, and split sizes, and ranks methods using validation balanced accuracy only. Public test metrics are excluded from model selection. Example: `python compare_foundation_reports.py outputs/mae_probe.json outputs/dino_probe.json --output outputs/foundation-comparison.json`. The live Streamlit interface provides an **offline ViT ONNX research inference** panel: upload an image, a fine-tuned ONNX file, and its matching metadata JSON; it verifies the ONNX SHA-256, export provenance and recorded parity before running CPU inference. A separate in-app **Foundation Representation Comparison** panel accepts two or more linear-probe JSON reports and ranks them using validation balanced accuracy only. Neither panel requires adding PyTorch to the public Render inference service. A saved fine-tuned ViT checkpoint can also be used for **offline research inference** with `predict_vit.py`. The script checks the checkpoint SHA-256 against its training metadata before reporting class probabilities and a clear research-only warning. Example: `python predict_vit.py path/to/image.png --checkpoint models/runs/mae-vit-dev/checkpoints/best_model.pt`. The ViT checkpoints remain research artifacts. They do not replace the published ResNet-18 serving model. Only a separate, genuinely untouched external evaluation and appropriate review could justify changing the serving model. No experiment in this repository is clinical validation.

Run a small development experiment:

    python foundation_variants.py --method mae --data-dir data/chest_xray --output-dir models/foundation --epochs 1 --batch-size 8 --max-samples 256
    python linear_probe.py --foundation-checkpoint models/foundation/aurelis_vit_mae.pt --data-dir data/chest_xray --output outputs/mae_probe.json
    python train_vit.py --foundation-checkpoint models/foundation/aurelis_vit_mae.pt --data-dir data/chest_xray --output-dir models --epochs 2 --batch-size 8 --run-id mae-vit-dev
    python export_onnx_vit.py --checkpoint models/runs/mae-vit-dev/checkpoints/best_model.pt --output outputs/mae-vit-dev.onnx

## Training setup

The live Render app uses requirements.txt only. Training and ONNX export dependencies are isolated in requirements-training.txt so PyTorch does not inflate or destabilize the public serving deployment.

Install the training toolchain:

    pip install -r requirements-training.txt

Prepare the public dataset mirror (about 1.23 GB before image-folder materialization):

    python prepare_dataset.py --output data/chest_xray

Alternatively, provide an existing ImageFolder layout with data/chest_xray/train/{NORMAL,PNEUMONIA} and data/chest_xray/test/{NORMAL,PNEUMONIA}.

Run a new reproducible training experiment:

    python train.py --data-dir data/chest_xray --epochs 10 --batch-size 32 --seed 42 --run-id resnet18-seed42

Resume from a saved checkpoint into a new run:

    python train.py --data-dir data/chest_xray --epochs 5 --resume-from models/runs/resnet18-seed42/checkpoints/best_model.pt --run-id resnet18-seed42-resume

Evaluate the selected checkpoint on the test split:

    python evaluate.py --checkpoint models/runs/resnet18-seed42/checkpoints/best_model.pt --data-dir data/chest_xray

Export and verify a dynamic-batch ONNX model:

    python export_onnx.py --checkpoint models/runs/resnet18-seed42/checkpoints/best_model.pt --output models/aurelis_resnet18.onnx

Run tests:

    pip install -r requirements-training.txt
    pytest -q

Dataset source and attribution: https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia and https://data.mendeley.com/datasets/rscbjbr9sj/2. The dataset contains retrospective pediatric chest radiographs; respect the dataset license and provenance. Dataset images and model artifacts are excluded from Git by .gitignore.

The ONNX export command produces a local artifact and an integrity/parity metadata file. It does not automatically replace the live Hugging Face serving model. A newly trained model must pass documented evaluation/parity checks and independent external validation before the serving application is switched to it. The currently deployed ONNX model remains the existing published model until that gate is satisfied.

## Dependencies

- requirements.txt: lightweight Render inference application.
- requirements-dev.txt: tests and evaluation metrics.
- requirements-training.txt: PyTorch, Torchvision, dataset download, ONNX export, and runtime parity tools.

## Recognition

The project was shortlisted for the Veritas AI International High School Hackathon 2026 and received a Distinction Award certificate and scholarship.

## Research and safety notice

AURELIS is an experimental educational/research prototype. It is not clinically validated and must not be used for diagnosis, treatment, triage, or other medical decisions. Model outputs, occlusion maps, and research reports are not medical advice. Do not upload identifiable patient information to the public research demo.
