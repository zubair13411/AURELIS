# AURELIS

Experimental AI-based chest X-ray classification research prototype.

## Current research model

- Architecture: ResNet-18 using transfer learning.
- Dataset reference: Kaggle paultimothymooney/chest-xray-pneumonia.
- Independent test-set results currently documented in final_metrics.json:
  - Accuracy: 83.01%
  - Pneumonia precision: 79.22%
  - Pneumonia recall: 98.72%
  - Pneumonia F1: 87.90%
  - Specificity: 56.84%
- These are research benchmark results, not evidence of clinical validity.

## Live application

https://aurelis-pfr1.onrender.com

## Batch inference

The Streamlit application supports multiple JPG/JPEG/PNG uploads and ZIP archives containing those image types. Each image receives an independent result row; an unreadable file or an inference failure is recorded without stopping the remaining items. Results can be exported as UTF-8 CSV.

Safety and resource limits:

- At most 100 uploaded files and 100 expanded image/archive entries per batch.
- At most 12 MiB per image, 12 MiB per ZIP member, 80 MiB uncompressed per archive, and 100 MiB combined upload/expanded data.
- At most 25 million pixels per image and a minimum size of 32 × 32 pixels.
- ZIP entries are read in memory and are never extracted to the server filesystem.
- Unsupported, corrupt, oversized, and invalid images are reported as errors instead of being sent to the model.
- CSV values are escaped against spreadsheet formula injection.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Run tests

    pip install pytest
    pytest -q

## Recognition

The project was shortlisted for the Veritas AI International High School Hackathon 2026 and received a Distinction Award certificate and scholarship.

## Research and safety notice

AURELIS is an experimental educational/research prototype. It is not clinically validated and must not be used for diagnosis, treatment, triage, or other medical decisions. Model outputs are not medical advice. Uploaded images are processed in memory by the batch feature; do not upload identifiable patient information to this public research demo.
