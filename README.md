# Face Mask Detection with Live Alert System
## Elevate Labs Internship Project — AI/ML Domain

---

## 📁 Project Structure

```
face_mask_detection/
│
├── dataset_prep/
│   └── prepare_data.py        # Step 1: Load & preprocess dataset
│
├── model/                     # Auto-created after training
│   ├── mask_detector.keras    # Saved trained model
│   └── training_history.png   # Accuracy/loss/confusion matrix plots
│
├── templates/
│   └── index.html             # Flask web UI
│
├── screenshots/               # Auto-created; stores webcam screenshots
│
├── data/                      # YOU create this (see Step 1 below)
│   ├── with_mask/
│   └── without_mask/
│
├── train_model.py             # Step 2: Train CNN model
├── detect_realtime.py         # Step 3: Live webcam detection
├── app.py                     # Step 4 (optional): Flask web app
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the Dataset
- Go to: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset
- Download and extract
- Place images inside the `data/` folder:
  ```
  data/with_mask/     -> ~3725 images
  data/without_mask/  -> ~3828 images
  ```

### 3. Preprocess Data
```bash
python dataset_prep/prepare_data.py
```
This creates `processed_data.pkl`.

### 4. Train the CNN Model
```bash
python train_model.py
```
- Takes ~10–20 minutes on CPU (faster with GPU)
- Expected accuracy: **~97–99%**
- Saves model to `model/mask_detector.keras`
- Saves training plots to `model/training_history.png`

### 5. Run Live Detection
```bash
python detect_realtime.py
```
- Opens webcam window
- Detects faces using Haar Cascades
- Predicts mask/no-mask using trained CNN
- **Beeps** when someone is detected without a mask
- Press **Q** to quit, **S** to take a screenshot

### 6. (Optional) Run Flask Web App
```bash
python app.py
```
Then open: http://localhost:5000
- Upload any image
- View annotated result with per-face predictions

---

## 🧠 Model Architecture

```
Input (100×100×3)
  → Conv2D(32) + BatchNorm + Conv2D(32) + MaxPool + Dropout(0.25)
  → Conv2D(64) + BatchNorm + Conv2D(64) + MaxPool + Dropout(0.25)
  → Conv2D(128) + BatchNorm + MaxPool + Dropout(0.25)
  → Flatten → Dense(256) + BatchNorm + Dropout(0.5)
  → Dense(2, softmax)   [with_mask | without_mask]
```

- Optimizer: Adam (lr=1e-4)
- Loss: Categorical Cross-Entropy
- EarlyStopping + ModelCheckpoint callbacks

---

## 📊 Expected Results

| Metric    | Value       |
|-----------|-------------|
| Accuracy  | ~97–99%     |
| Precision | ~0.97–0.99  |
| Recall    | ~0.97–0.99  |
| F1-Score  | ~0.97–0.99  |

---

## 🛠 Tools & Technologies

| Tool           | Purpose                        |
|----------------|-------------------------------|
| Python 3.9+    | Core language                  |
| TensorFlow/Keras | CNN model training            |
| OpenCV         | Video stream + face detection  |
| Haar Cascades  | Face localization              |
| Flask          | Web app backend                |
| NumPy/Pandas   | Data processing                |
| Matplotlib     | Training visualization         |
| Seaborn        | Confusion matrix plot          |
| Scikit-learn   | Evaluation metrics             |

---

## 🎯 Key Concepts to Know for Interview

1. **CNN** — Convolutional Neural Networks extract spatial features from images
2. **Haar Cascades** — Classical CV technique for fast face detection
3. **BatchNormalization** — Stabilizes training, reduces internal covariate shift
4. **Dropout** — Regularization to prevent overfitting
5. **Transfer Learning** — (Improvement idea) use MobileNetV2 as base model
6. **Precision vs Recall** — Important in safety-critical systems like mask detection

---

## 🔧 Possible Improvements (mention in interview)

- Use **MobileNetV2** (transfer learning) for better accuracy with less data
- Add **email/SMS alert** using smtplib or Twilio API
- Deploy on **Raspberry Pi** with camera module for real-world use
- Improve face detector with **DNN-based** (more accurate than Haar)
- Add **multi-class** detection: correct mask, incorrect mask, no mask
"# elevatelabs-face-mask-detection" 
