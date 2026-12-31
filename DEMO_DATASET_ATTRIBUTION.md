# AURELIS public demo dataset attribution

The Demo uses real public chest X-ray images from the **Chest X-Ray Images (Pneumonia)**
dataset through the `hf-vision/chest-xray-pneumonia` Hugging Face mirror.

- Original citation: Kermany, D., Zhang, K., & Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*. Mendeley Data, V2. https://doi.org/10.17632/rscbjbr9sj.2
- Public mirror: https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia
- License: CC BY 4.0 (as stated on the public dataset card).
- Featured examples: three selected images from the source's 16-image validation split.
- Calibration and report walkthrough: all 16 validation images, using predictions computed by the deployed AURELIS ResNet-18 ONNX model.
- Research-only: the dataset subset is small and the model is not clinically validated.

The images are fetched from the public Hugging Face Dataset Viewer at runtime. If that service is
unavailable, the Demo displays an availability error instead of fabricated images or predictions.
