# Predicting Medical Insurance Charges with a Neural Network

A Keras neural network that predicts a person's yearly medical insurance charges from their age, sex, BMI, number of children, smoking status and region.

## What I did
- Explored 1,338 records with no missing values. Charges are right-skewed: median $9,382 vs. mean $13,270.
- One-hot encoded `sex`, `smoker` and `region` (11 features in total) and scaled the data
- Split the data into **training (856), validation (214) and test (268)** rows, keeping the test set untouched until the end
- Built and compared two networks with early stopping:
  - Model 1: one hidden layer with 3 units (40 parameters)
  - Model 2: one hidden layer with 16 units (209 parameters)
- Evaluated the best model with loss curves, a predicted-vs-actual scatter plot and error analysis by price range

## Results
| Model | Train MAE | Validation MAE (USD) |
|---|---|---|
| Model 1 (3 units) | 0.2435 | $3,234 |
| **Model 2 (16 units)** | **0.2186** | **$3,114** |

- **Test MAE: about $2,574**, so predictions are off by about $2,574 on average
- Test and training loss are almost equal (0.1416 vs. 0.1417), so the model is **not overfitting**
- **Smoking is the strongest factor:** smokers pay about $32,050 on average vs. $8,434 for non-smokers. Age is second.
- The model over-predicts cheap bills and under-predicts bills above about $20k. Many of these are smokers with a high BMI.

## Ideas for improvement
- Add a `smoker × BMI` interaction feature
- Predict `log(charges)` to handle the long right tail
- Try deeper networks with dropout, and use cross-validation to compare them

## Tools
Python, pandas, NumPy, scikit-learn, TensorFlow / Keras, matplotlib, Jupyter Notebook

## Files
- `notebook.ipynb`: the full workflow
- `requirements.txt`: Python packages needed to run the notebook

---
*Completed as part of the TripleTen bootcamp. Dataset: TripleTen insurance dataset.*
