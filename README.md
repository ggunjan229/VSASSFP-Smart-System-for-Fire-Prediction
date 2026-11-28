# 🌿 Vegetation and Spatial Analysis-based Smart System for Fire Prediction (VSASSFP)

## 📌 Overview
VSASSFP is a vegetation and spatial analysis-based smart platform integrating multi-source satellite remote sensing, classical machine learning classifiers, 2D U-Net deep learning spatial segmentation, and Cellular Automata (CA) fire propagation simulation for the Seshachalam Biosphere Reserve in the Tirupati region.

### Multi-Source Satellite Wildfire Susceptibility, U-Net Deep Spatial Segmentation & Cellular Automata Spread Simulation

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-PyTorch%20%7C%20U--Net-red)
![Remote Sensing](https://img.shields.io/badge/Data-Google%20Earth%20Engine-green)
![Simulation](https://img.shields.io/badge/Engine-Cellular%20Automata-orange)
![Deployment](https://img.shields.io/badge/App-Streamlit-ff4b4b)

---

## Project Structure

```text
app.py                     Streamlit interactive dashboard
main.py                    Master execution pipeline
src/
  ├── preprocess.py        GEE data loading & feature normalization
  ├── train_ml.py          Tabular classifier training & evaluation
  ├── train_unet.py        2D U-Net deep learning spatial segmentation
  └── ca_simulation.py     Cellular Automata directional fire spread engine
outputs/
  ├── models/              Saved joblib models, scaler, and PyTorch weights (.pth)
  └── plots/               Confusion matrices, ROC curves, feature importance & rasters
data/                      Real Tirupati GEE dataset CSV
requirements.txt           Pinned Python dependencies
```
## 🖥️ Platform Modules & Visual Previews

1. **Forest Fire Prediction:** Interactive risk inference across geographic coordinates and environmental inputs.
2. **Dataset & Satellite Sources:** Multi-source geospatial pipeline extracted via **Google Earth Engine** (vegetation indices, topography, land surface temperature, meteorological layers).
3. **U-Net Deep Segmentation:** Encoder-decoder convolutional architecture predicting pixel-level spatial burn/risk masks on geospatial patches.
4. **CA Spread Simulation:** Dynamic **Cellular Automata** propagation engine simulating step-by-step fire spread across terrain grids.
5. **Model Performance:** Comparative benchmarking across classical ML and Deep Learning architectures (Accuracy, Precision, Recall, F1-Score, ROC-AUC).
6. **Feature Insights:** Environmental driver analysis and feature importance diagnostics.

### 🎯 Interactive Forest Fire Prediction
![Interactive Forest Fire Prediction](assets/fire_prediction_ui.png)

### 🧠 U-Net Deep Spatial Segmentation (128 × 128 × 8 Channels)
![U-Net Deep Spatial Segmentation](assets/unet_segmentation.png)

### 🔥 Cellular Automata (CA) Dynamic Fire Spread Simulation
![Cellular Automata Spread Simulation](assets/ca_spread_simulation.png)
---

## 📊 Model Benchmarking & Performance

| Model Architecture | Paradigm | Accuracy | F1-Score | Role in System |
| :--- | :--- | :---: | :---: | :--- |
| **Random Forest** | Bagging Ensemble | **97.2%** | **0.94** | Top tabular susceptibility classifier |
| **XGBoost** | Gradient Boosting | **96.5%** | **0.93** | High-speed tabular risk scoring |
| **Decision Tree** | Classical ML | **95.8%** | **0.92** | Interpretable rule-based benchmark |
| **U-Net (Spatial Patch CNN)** | Deep Learning | **93.11%** | **0.90** | Pixel-level spatial burn/risk segmentation |
| **Logistic Regression** | Linear Baseline | **91.7%** | **0.89** | Linear baseline benchmark |

---

## 🛠️ Tech Stack
- **Deep Learning & Computer Vision:** PyTorch, U-Net Spatial Segmentation
- **Machine Learning:** XGBoost, Random Forest, Decision Tree, Logistic Regression, Scikit-Learn
- **Geospatial & Simulation:** Google Earth Engine (GEE), Cellular Automata (CA), NumPy, Pandas
- **Application & Visualization:** Streamlit, Matplotlib, Seaborn, Plotly

---
