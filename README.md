# thesis_LSTM_MODEL_FOR_GAIT_EVENT_DETECTION
# LSTM–CRF Gait Event Detection Using Foot-Instep IMU (Gyroscope Only)

This repository implements a **single-sensor gait event detection pipeline** using only the **foot-instep gyroscope**.  
The system combines:

- A sliding-window **LSTM classifier**
- A CRF-like **Viterbi decoder** for sequential smoothing
- Probability smoothing (EMA)
- Dwell-time filtering
- Mode filtering
- Event timestamp alignment + latency analysis

It is optimized for **real-time wearable systems** (e.g., XoSoft exosuit) operating at **60 Hz**.

---

## ✨ Features

- Minimalistic **1-signal input** (Gyr-X)
- Clean end-to-end pipeline (preprocessing → LSTM → Viterbi → post-processing)
- Robust event detection:
  - Heel-Off (HO)
  - Toe-Off (TO)
  - Mid-Swing (MSW)
  - Heel-Strike (HS)
- Full latency evaluation tools
- High-quality visualization:
  - Latency histograms
  - Boxplots
  - Gyroscope sequence overlay with true vs predicted events
- Fully compatible with **Google Colab**, PyTorch, and CSV datasets

- 
---

## 🔧 Pipeline Overview

### **1. Preprocessing**
- Loads `Gyr_X` from CSV
- Cleans NaNs / infs
- Standardizes signal with `StandardScaler`
- Creates sliding windows (`W=25`, stride=1)
- Window label = nearest event within tolerance τ

### **2. LSTM Classifier**
A clean supervised model:

- 3-layer LSTM  
- 80 hidden units  
- Dropout 0.4  
- Outputs logits for 6 classes (BG, FF, HO, TO, MSW, HS)

### **3. CRF-like Viterbi Decoding**
- Transition matrix enforcing biomechanical order
- Removes illegal transitions and micro-blips
- Produces a smooth, physically realistic event sequence

### **4. Post-Processing Filters**
- **EMA smoothing**
- **Dwell-time enforcement**
- **Mode filtering**
- Optional **BG threshold suppression**

### **5. Event Timestamp Extraction**
- Window-end alignment
- Optional bias correction (e.g., −85 ms)

### **6. Latency Evaluation**
- Greedy matching between true/pred indices
- Per-event latency stats:
  - Mean
  - Median
  - Std
- Histograms + boxplots

---

## 📊 Visualization Tools

The `plotting.py` module provides:

- `plot_latency_histograms()`
- `plot_sequence_overlay()`
- `_predict_on_file()`
- `_greedy_match()`
- Event grouping + stats utilities

All plug-and-play with your trained model.

---

## ▶️ How to Run

### **Train the model**
```python
model, history = train_model(...)
metrics = evaluate(model, X_te, y_te, CLASSES)
print(metrics["report"])
## Run latency & overlay plots
gx_raw, gx_std, ev_idx, ev_cls, preds_idx, logits_seq = _predict_on_file(...)
events_true, events_pred = _events_true_pred_dicts_for_HS_HO_TO(...)
plot_latency_histograms(events_true, events_pred)
plot_sequence_overlay(gx_std, events_true, events_pred)


---

## 📁 Repository Structure


