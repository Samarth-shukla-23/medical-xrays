# medical-xrays
An AI-powered medical imaging project focused on developing a deep learning model for lung disease classification using chest X-ray images. Built as a learning and research project to explore image preprocessing, CNN architectures, model training, evaluation, and deployment.
# 🫁 LUNG-AI: Pneumonia Detection from Chest X-rays

A ResNet18 transfer-learning model that classifies a chest X-ray as **NORMAL** or **PNEUMONIA**, deployed as a Streamlit app.

**[Try the live demo](https://lung-xray-ai.streamlit.app/)**

> ⚠️ **Educational project only. Not for medical diagnosis or treatment.**

## Results

Evaluated on the dataset's 624-image test folder at a 0.5 threshold:

| Metric | Score |
|---|---|
| Accuracy | 86.5% |
| Sensitivity (pneumonia recall) | 100% (390/390) |
| Specificity (normal recall) | 64.1% (150/234) |
| Pneumonia precision | 82.3% |
| Pneumonia F1 | 0.903 |

| | Predicted Normal | Predicted Pneumonia |
|---|---|---|
| **Actual Normal** | 150 | 84 |
| **Actual Pneumonia** | 0 | 390 |

The model caught every pneumonia case in this test set, but **wrongly flagged 36% of normal X-rays**. Perfect sensitivity on one small test set does not mean it will never miss a case.

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), pediatric chest X-rays (Kermany et al.). The data is not included in this repository.

| Split | Normal | Pneumonia | Total |
|---|---|---|---|
| Train | 1151 | 3343 | 4494 |
| Validation | 190 | 532 | 722 |
| Test | 234 | 390 | 624 |

The original validation folder has only 16 images, so a new validation set was split from the training folder with `StratifiedGroupKFold`. Images are grouped by patient ID (parsed from filenames), so no training patient appears in validation.

## Method

- **Model:** ImageNet-pretrained ResNet18 with a 2-class output layer
- **Preprocessing:** resize to 224×224, grayscale repeated to 3 channels, ImageNet normalization
- **Augmentation:** small rotations, shifts and scaling; brightness and contrast jitter
- **Training:** AdamW (lr 1e-4), class-weighted cross-entropy, batch size 32, up to 15 epochs with early stopping on validation loss
- **Interpretability:** Grad-CAM heatmaps to inspect which regions influence predictions (in the notebook)

## Run locally

```bash
git clone https://github.com/Samarth-shukla-23/medical-xrays.git
cd medical-xrays
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
├── app.py                 # Streamlit app
├── model/resnet18_aug.pt  # Trained weights
├── Notebook/              # Data exploration, training, evaluation
└── requirements.txt
```

## Limitations

- Trained on children's X-rays from a single source; it may not work on adults or other hospitals.
- Low specificity means many false alarms.
- The displayed score is uncalibrated and is not a probability of disease.
- Any image is forced into one of two classes, even if it is not a chest X-ray.

## Future work

- Tune the decision threshold on validation data
- Calibrate the scores
- Test on an external dataset
- Reject non-X-ray uploads
