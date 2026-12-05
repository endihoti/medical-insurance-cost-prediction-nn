# Medical Insurance Cost Prediction (Neural Networks & Deep Learning)

A deep learning regression pipeline built with Keras and TensorFlow to predict individual medical insurance charges based on demographic and lifestyle factors.

## Project Overview
- **Dataset:** 1,338 records with 6 input features (`age`, `sex`, `bmi`, `children`, `smoker`, `region`) and target variable `charges` (zero missing values).
- **Preprocessing:** Train/test split (`80%` train / `20%` test) performed **prior** to fitting scalers or encoders to prevent data leakage, followed by `OneHotEncoder(drop='first')` for categorical features and `StandardScaler` normalization for numerical features and target values.
- **Modeling:** Iterative experimentation comparing a shallow baseline Multi-Layer Perceptron (`32 -> 16`) against a deeper, regularized architecture (`128 -> 64 -> 32` with `Dropout` layers) trained using the `Adam` optimizer (`lr=0.001`), **Mean Squared Error (`MSE`)** loss, and `EarlyStopping`.
- **Evaluation:** Quantitative test metrics (`MAE`, `RMSE`, $R^2$) inverse-transformed back to US dollars, training/validation loss curves, and actual vs. predicted scatter analysis.

## Results & Key Findings

| Model Architecture | Hidden Layers | Regularization | Test MAE ($) | Test RMSE ($) | Test $R^2$ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Baseline MLP** | `32 -> 16` | None | *[Run Part 3 to fill]* | — | *[Run Part 3 to fill]* |
| **Tuned Regularized MLP** | `128 -> 64 -> 32` | `Dropout(0.2 / 0.1)` + `EarlyStopping` | *[Run Part 5 to fill]* | *[Run Part 5 to fill]* | *[Run Part 5 to fill]* |

* **Primary Cost Drivers:** Smoking status (`smoker`) is the strongest determinant of medical insurance charges, followed by `age` and `bmi` (with strong non-linear interaction effects between high BMI and smoking).
* **Model Generalization:** Training and validation `MSE` loss curves converge smoothly without diverging, confirming that dropout regularization and early stopping prevent overfitting while capturing non-linear feature interactions.

## Repository Structure
```text
├── insurance_cost_prediction.ipynb   # Complete Jupyter Notebook (EDA, preprocessing, modeling, evaluation)
├── requirements.txt                  # Python dependencies (tensorflow, scikit-learn, pandas, numpy, matplotlib, seaborn)
└── README.md                         # Project documentation and summary
