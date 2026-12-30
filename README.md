# AURELIS

Experimental AI-based chest X-ray classification research prototype.

## Current research model

- Architecture: ResNet-18 using transfer learning.
- Dataset reference: Kaggle paultimothymooney/chest-xray-pneumonia.
- Independent test-set results currently documented in final_metrics.json: accuracy 83.01%, pneumonia precision 79.22%, pneumonia recall 98.72%, pneumonia F1 87.90%, specificity 56.84%.
- These are research benchmark results, not evidence of clinical validity.

## Live application

https://aurelis-pfr1.onrender.com

## Implemented research features

### Batch inference

Supports multiple JPG/JPEG/PNG uploads and ZIP archives containing those image types. Each image receives an independent result row; an unreadable file or inference failure is recorded without stopping the remaining items. Results export as UTF-8 CSV. ZIP entries are read in memory and are never extracted to the server filesystem. Limits include 100 batch entries, 12 MiB per image, 80 MiB uncompressed per archive, 100 MiB combined upload/expanded data, and 25 million pixels per image.

### Occlusion sensitivity explanations

Computes class-score changes after replacing sliding image patches with the image-channel mean. Produces a signed sensitivity heatmap and overlay. Positive regions indicate that hiding the patch reduced the selected class score; negative regions indicate the reverse. This is a model-sensitivity visualization, not a localization, diagnosis, or clinical finding.

### Calibration and threshold analysis

Accepts a labelled prediction CSV with a binary label column (0/NORMAL or 1/PNEUMONIA) and a probability_pneumonia column containing the model's P(PNEUMONIA) score from 0 to 1. The app reports Brier score, equal-width expected calibration error (ECE), reliability-bin observations, confusion counts and derived metrics at the selected threshold, plus a 0.00–1.00 threshold sweep with CSV export. It rejects missing, malformed, non-finite, or out-of-range data instead of silently dropping rows. All metrics are based only on the supplied labelled observations.

### Automated research report generator

Generates PDF, CSV, and JSON report packages from the existing independent benchmark artifact, the latest in-memory batch inference, calibration analysis, or occlusion explanation. Reports include the data source, UTC generation time, experiment type, real summary/metric values, and research-only limitations. Batch reports contain processing counts and predictions only; they do not claim accuracy without ground-truth labels. Uploaded images and original image filenames are not embedded in batch reports.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Run tests

    pip install -r requirements-dev.txt
    pytest -q

## Recognition

The project was shortlisted for the Veritas AI International High School Hackathon 2026 and received a Distinction Award certificate and scholarship.

## Research and safety notice

AURELIS is an experimental educational/research prototype. It is not clinically validated and must not be used for diagnosis, treatment, triage, or other medical decisions. Model outputs are not medical advice. Do not upload identifiable patient information to this public research demo.
