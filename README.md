# SERS-XGBoost
This study presents a high-precision lithological identification framework combining SERS and AI. AgNPs amplify weak Raman signals. XGBoost achieved 99.38% accuracy with low latency for in-situ use. SHAP confirmed it relies on true physical features, not noise.

A Highly Efficient and Interpretable Framework for High-Precision Lithological Identification Integrating SERS and XGBoost

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

Introduction
This study presents a high-precision lithological identification framework combining Surface-Enhanced Raman Scattering (SERS) and Artificial Intelligence (AI). Silver nanoparticles (AgNPs) are synthesized as active substrates to amplify weak Raman signals of rocks and suppress fluorescence backgrounds. Among six evaluated AI models, the XGBoost model achieved the best performance, reaching 99.38% accuracy with exceptionally low latency and memory consumption, making it ideal for in-situ engineering deployment. Furthermore, SHAP analysis was utilized to open the "black box," confirming that the model extracts true physical features (e.g., trace mineral signals and lattice vibrations) rather than spectral noise.

Repository Structure
The repository is organized according to the experimental and analytical workflow:

Dataset: Contains data availability note.
Models: Includes model architectures and training protocols for CNN, LSTM, MLP, RF, SVM, and XGBoost.
Pictures: Contains Python scripts for generating result visualizations (Confusion Matrix, ROC curves, Radar charts, etc.).
SHAP: Contains scripts for SHapley Additive exPlanations analysis and feature importance plotting.

Data Availability (Important)
Due to GitHub's file size limitations, the full dataset is hosted on **Baidu Netdisk**.

Download Link: [https://pan.baidu.com/s/1I2x3ZH4ck_8NrVeUV1YhFg?pwd=qi5j](https://pan.baidu.com/s/1I2x3ZH4ck_8NrVeUV1YhFg?pwd=qi5j)
**Extraction Code**: `qi5j`

**Note:** Please download the dataset and extract the contents into the `Dataset/` folder before running the scripts.

## ⚙️ Environment Setup
To ensure reproducibility, please install the following dependencies in your Python environment:

```bash
git clone [https://github.com/ksanpeng13-stack/SERS-XGBoost.git](https://github.com/ksanpeng13-stack/SERS-XGBoost.git)
cd SERS-XGBoost
pip install xgboost torch scikit-learn shap pandas matplotlib numpy
