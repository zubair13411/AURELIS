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

The training scripts use a consistent repository-root import layout and are separated from the lightweight Render serving dependencies. They provide deterministic seed setup, stratified train/validation splitting, an untouched test directory, ResNet-18 training with AdamW, validation-loss checkpoint selection, optimizer-state checkpointing and resumable runs, versioned run folders, SHA-256 checkpoint checksums, independent test evaluation, dynamic-batch ONNX export, ONNX graph validation, CPU Runtime verification and PyTorch-versus-ONNX logit parity checks for batch sizes 1 and 3.

An optional preparation script downloads the public Hugging Face mirror pinned to a specific dataset revision. The mirror reports 5,856 images: 5,216 train, 16 validation and 624 test rows, under CC-BY-4.0. The 16-image upstream validation split is retained separately; the trainer creates its own stratified validation subset from the training split and does not use test images during optimization.

### 6. AURELIS Foundation Model Lab (SimCLR)

The Foundation Model Lab adds self-supervised contrastive pretraining for a ResNet-18 image encoder. It creates two independently augmented views per training image and optimizes the symmetric NT-Xent objective without using class labels during representation learning. The augmentation pipeline intentionally avoids horizontal flipping to preserve radiographic laterality. The pretraining loader reads only the pinned dataset's training directory; validation and test directories are not exposed to the contrastive objective.

The resulting checkpoint stores the encoder and projection-head weights, training configuration, per-epoch contrastive loss, a content-based SHA-256 fingerprint of the pretraining image corpus, and a checkpoint checksum. A frozen-encoder linear probe is fitted only on the internal training split and reported separately on validation and untouched test splits. The encoder can initialize the existing supervised classifier with `--foundation-checkpoint`; the downstream classifier is then selected using the existing internal validation split and evaluated separately on the untouched test split.

#### First completed end-to-end run (research benchmark)

The first full CPU run used 5,216 training images for five SimCLR epochs. NT-Xent loss decreased from 1.28255 to 0.47340. The frozen-encoder linear probe achieved 80.13% accuracy, 74.19% balanced accuracy, 76.71% pneumonia precision, 97.95% pneumonia recall, and 0.9334 ROC-AUC on the 624-image untouched test split.

The 10-epoch supervised fine-tuning run initialized from that foundation encoder achieved 74.68% test accuracy, 66.32% balanced accuracy, 71.25% pneumonia precision, 99.74% pneumonia recall, 83.12% pneumonia F1, and 0.9432 ROC-AUC. Its normal-class recall was only 33.33%, so this fine-tuned checkpoint is **not approved to replace the existing serving model**. The validation accuracy was higher than the independent test accuracy; that generalization gap is explicitly retained as a research finding, not hidden or treated as clinical performance.

ONNX graph validation passed. PyTorch/ONNX logit parity passed for batch sizes 1 and 3, with maximum absolute errors of 1.43e-6 and 2.86e-6 respectively (tolerance 1e-4). The full pipeline package is retained as a GitHub Actions artifact. These results demonstrate a reproducible research pipeline, not clinical validation or deployment readiness.

Run self-supervised pretraining:

    python foundation_model.py --data-dir data/chest_xray --output-dir models/foundation --epochs 5 --batch-size 32 --temperature 0.2 --seed 42

Fine-tune a supervised classifier from the foundation encoder:

    python train.py --data-dir data/chest_xray --epochs 10 --batch-size 32 --seed 42 --run-id aurelis-simclr-finetune --no-pretrained --foundation-checkpoint models/foundation/aurelis_resnet18_simclr.pt

The automated `AURELIS foundation pretraining and evaluation` workflow performs dataset preparation, self-supervised pretraining, supervised fine-tuning, untouched-test evaluation, ONNX export/parity checks, and artifact packaging. The foundation checkpoint is a research representation, not a validated medical model. The public serving model is not automatically replaced.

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

Evaluate the selected checkpoint on the untouched test split:

    python evaluate.py --checkpoint models/runs/resnet18-seed42/checkpoints/best_model.pt --data-dir data/chest_xray

Export and verify a dynamic-batch ONNX model:

    python export_onnx.py --checkpoint models/runs/resnet18-seed42/checkpoints/best_model.pt --output models/aurelis_resnet18.onnx

Run tests:

    pip install -r requirements-training.txt
    pytest -q

Dataset source and attribution: https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia and https://data.mendeley.com/datasets/rscbjbr9sj/2. The dataset contains retrospective pediatric chest radiographs; respect the dataset license and provenance. Dataset images and model artifacts are excluded from Git by .gitignore.

The ONNX export command produces a local artifact and an integrity/parity metadata file. It does not automatically replace the live Hugging Face serving model. A newly trained model must pass the documented evaluation/parity checks and be published as a distinct model revision before the serving application is switched to it. The currently deployed ONNX model remains the existing published model until that gate is satisfied.

## Dependencies

- requirements.txt: lightweight Render inference application.
- requirements-dev.txt: tests and evaluation metrics.
- requirements-training.txt: PyTorch, Torchvision, dataset download, ONNX export, and runtime parity tools.

## Recognition

The project was shortlisted for the Veritas AI International High School Hackathon 2026 and received a Distinction Award certificate and scholarship.

## Research and safety notice

AURELIS is an experimental educational/research prototype. It is not clinically validated and must not be used for diagnosis, treatment, triage, or other medical decisions. Model outputs, occlusion maps, and research reports are not medical advice. Do not upload identifiable patient information to the public research demo.
