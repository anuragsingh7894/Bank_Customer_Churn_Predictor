# Bank Customer Churn Predictor

I built this project as a customer churn prediction and exploration dashboard. It uses the supplied bank customer dataset to estimate whether a customer may leave, and presents descriptive churn patterns alongside model performance so the prediction can be considered with broader context.

## App screenshots

**Home**

<img width="1677" height="840" alt="Screenshot 2026-12-22 205022" src="https://github.com/user-attachments/assets/bc9fe02d-be0b-48f3-b267-8a3ea77d0831" />

**Enter customer details to estimate churn risk**

<img width="1675" height="808" alt="Screenshot 2026-12-22 205036" src="https://github.com/user-attachments/assets/47bb7940-aa66-4bd6-8e56-2eccfea9fcf1" />

**Customer insights**

<img width="1678" height="811" alt="Screenshot 2026-12-22 205054" src="https://github.com/user-attachments/assets/1a2e5e9b-3acb-4c45-aab6-c36d2eb62a72" />

**Model performance**

<img width="1678" height="813" alt="Screenshot 2026-12-22 205105" src="https://github.com/user-attachments/assets/954d3252-4615-4e31-902c-c3eb826aa277" />

## What the app does

The Streamlit app provides Home, Predict Churn, Customer Insights, Model Performance, and About views. In **Predict Churn**, a user enters credit score, geography, gender, age, tenure, account balance, number of products, credit card status, active-member status, and estimated salary. The app applies saved outlier bounds and a saved preprocessor, then sends the transformed row to the saved Keras model. It displays an estimated churn probability and labels the result higher or lower risk relative to a saved threshold of 0.5.

**Customer Insights** summarizes the dataset’s customer count, observed churn count and rate, active members, and churn rates by geography and activity status. **Model Performance** shows held-out test metrics recorded in the app and notebook, a model accuracy comparison, and the Low-Loss Tuner ANN confusion matrix.

This is a decision-support prototype. The app states that predictions are estimates, not guarantees, and that customer context and human review should guide any action. It does not connect to bank systems or send customer data anywhere.

## Model and tools

The notebook trains binary artificial neural networks with TensorFlow/Keras. The app loads `bank_churn_low_loss.keras` for prediction. The notebook also builds baseline, dropout/early-stopping, and KerasTuner models and compares held-out test accuracy, ROC-AUC, and loss.

The preprocessing pipeline uses scikit-learn `ColumnTransformer`, `Pipeline`, `FunctionTransformer`, `StandardScaler`, and `OneHotEncoder`. The final input includes log-transformed and scaled age; scaled credit score, balance, product count, tenure, and salary; and one-hot encoded geography, gender, credit-card flag, and active-member flag. `generate_artifacts.py` fits and saves this preprocessor using the training portion of a stratified split.

## Training and app workflow

1. **Load and inspect the data.** `Churn.ipynb` explores the churn target and customer fields with pandas, NumPy, seaborn, and Matplotlib. It checks shape, missingness, duplicates, distributions, categorical churn rates, correlations, and feature relationships.
2. **Prepare features.** The notebook separates `Exited` as the target and removes `RowNumber`, `CustomerId`, and `Surname` from predictors. It caps selected numeric outliers at IQR bounds. Age is log transformed; numeric features are standardized and categorical fields are one-hot encoded.
3. **Split the data.** The notebook uses a stratified 80/20 train/test split with `random_state=42`. Preprocessing is fit on training features and applied to both training and test features. Class weights are computed from the training labels.
4. **Train and evaluate ANNs.** The notebook trains a baseline multi-layer ANN, a dropout and early-stopping ANN, and a KerasTuner search optimized for validation AUC. A further tuner searches for low validation loss with early stopping and learning-rate reduction. It evaluates models on the held-out test set and compares accuracy, ROC-AUC, loss, classification reports, and confusion matrices.
5. **Save model and preprocessing artifacts.** The notebook saves `best_bank_churn_ann.keras` for the accuracy-selected model and separately saves `bank_churn_low_loss.keras` for the low-loss tuned model. The app loads the latter. `generate_artifacts.py` creates the preprocessor, outlier bounds, and metadata expected by the app.
6. **Run the dashboard.** The app loads the Keras model and joblib artifacts from the project directory. Its prediction page clips input values to the stored bounds and applies the preprocessor before calling `model.predict()`.

## Files

| File | Purpose |
| --- | --- |
| `Churn Modeling.csv` | Customer churn dataset used by the notebook, training script, and insights page. |
| `Churn.ipynb` | Exploratory analysis, preprocessing, ANN training, tuning, held-out evaluation, and model export. |
| `app.py` | Streamlit user interface, customer form, prediction, dataset insights, and displayed performance figures. |
| `generate_artifacts.py` | Fits preprocessing on the training split and writes preprocessor, outlier bounds, and model metadata. It does not train the neural network. |
| `bank_churn_low_loss.keras` | Keras model loaded by the app for churn probability prediction. |
| `best_bank_churn_ann.keras` | ANN saved by the notebook’s accuracy-based model selection. |
| `preprocessor.joblib` | Fitted scikit-learn feature transformer loaded by the app. |
| `outlier_bounds.joblib` | IQR clipping bounds used by the app before preprocessing. |
| `model_metadata.joblib` | Model name, prediction threshold, recorded metrics, and transformed feature count. |
| `requirements.txt` | Python dependency names. |
| `README.md` | Project documentation. |

## Install and run

From the project directory, create and activate a Python virtual environment, then install the listed packages:

```bash
python -m venv .venv
```

Activate the environment for your operating system, then run:

```bash
python -m pip install -r requirements.txt
python generate_artifacts.py
streamlit run app.py
```

The app expects `bank_churn_low_loss.keras`, `preprocessor.joblib`, `outlier_bounds.joblib`, and `model_metadata.joblib` alongside `app.py`. The supplied project includes these files. Run `generate_artifacts.py` when you need to regenerate the preprocessing and metadata artifacts from `Churn Modeling.csv`; this script does not retrain either Keras model.

## Reported test results

The app’s Model Performance page and `model_metadata.joblib` record these results for the Low-Loss Tuner ANN:

| Metric | Recorded value |
| --- | ---: |
| Test accuracy | 86.20% |
| Test ROC-AUC | 0.8572 |
| Test loss | 0.3388 |
| Churn recall at 0.50 threshold | 182 of 407 churners (about 45%) |

The confusion matrix shown by the app is `[[1542, 51], [225, 182]]`, with rows for actual stay/churn and columns for predicted stay/churn. Accuracy alone does not describe how many churners are missed; the app itself cautions against using it as the only basis for outreach.

## Reproduction notes and limitations

- The preprocessing artifacts are regenerated by `generate_artifacts.py`, but the Keras model files are separate and are not recreated by that script. Recreating the model requires running the notebook training and tuning workflow.
- The app predicts with `bank_churn_low_loss.keras`. `best_bank_churn_ann.keras` is a separate model artifact saved through the notebook’s accuracy-based selection path; it is not the model loaded by the app.
- The outlier bounds in `generate_artifacts.py` are calculated before the train/test split, while the preprocessing transformer is fit on the stratified training split. This is the behavior of the supplied generator.
- The data is historical and the reported metrics are from the notebook’s held-out split. They do not guarantee performance on current customers.
- The customer insights are descriptive summaries from the supplied CSV, not causal findings.
- `requirements.txt` does not pin package versions. A compatible Python, TensorFlow/Keras, scikit-learn, and Streamlit environment is needed; exact tested versions are not specified in the supplied files.
- No deployment configuration or hosted app URL was supplied. These commands describe local use.
