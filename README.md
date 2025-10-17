# Kaggle Competition: Accident Risk Prediction

This repository contains a solution for a Kaggle competition focused on predicting accident risk. The approach uses an XGBoost Regressor model and achieves a public RMSE of **0.5569**.

The project follows a standard machine learning workflow, including data exploration, preprocessing, model training, and evaluation.

---

## Workflow

### 1. Exploratory Data Analysis (EDA)

The first step was to understand the dataset. This involved visualizing the distributions of the numerical features and the target variable (`accident_risk`) to identify any skewness or differences between the training and test sets.

---

### 2. Preprocessing

A preprocessing pipeline was built using `scikit-learn`'s `ColumnTransformer` to prepare the data for modeling:

* **Numerical Features**: Scaled using `StandardScaler`.
* **Categorical & Boolean Features**: Encoded using `OneHotEncoder`.
* **Target Variable**: The `accident_risk` was log-transformed (`np.log1p`) to normalize its distribution.

---

### 3. Model Training: XGBoost

An XGBoost Regressor was trained on the preprocessed data.

* **Hyperparameters**:
    * `objective`: 'reg:squarederror'
    * `learning_rate`: 0.1
    * `n_estimators`: 2000
    * `max_depth`: 5
* **Training**: The model was trained with an early stopping mechanism (`early_stopping_rounds=100`) to prevent overfitting. The optimal performance was achieved at **617 boosting rounds**.

The training curve below shows the validation RMSE decreasing over the training rounds.



---

### 4. Evaluation and Submission

The model's performance was evaluated on a validation set, achieving a local RMSE of **0.05569** on the original scale.

Finally, predictions were made on the test set, inverse-transformed, and saved to `submission.csv`.

---

## How to Run the Code

### Dependencies

Make sure you have the following Python libraries installed:

pandas numpy scikit-learn xgboost matplotlib seaborn

### Instructions

1.  **Place Data**: Download the competition data (`train.csv`, `test.csv`) and place it in the directory specified in the notebook (`/kaggle/input/playground-series-s5e10/`).
2.  **Run Notebook**: Execute the cells in the `accident-prediction.ipynb` notebook sequentially.
3.  **Output**: The notebook will generate a `submission.csv` file in the root directory.

