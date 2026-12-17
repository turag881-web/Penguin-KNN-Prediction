# Penguin Species Prediction Using KNN

This project follows the Practical Machine Learning (PML) KNN question paper.

## Project files

- `train.py` — loads the Seaborn penguins dataset, preprocesses it, compares K=3, 5, 7, 9, trains/evaluates the final KNN model, and exports the model and scaler.
- `app.py` — Streamlit interface for predicting a penguin species from four numeric measurements.
- `knn_model.pkl` — created by running `train.py`.
- `scaler.pkl` — created by running `train.py`.
- `requirements.txt` — required Python packages.
- `.gitignore` — excludes temporary files.

## 1. Install packages

```bash
pip install -r requirements.txt
```

## 2. Train model and create .pkl files

```bash
python train.py
```

This creates `knn_model.pkl` and `scaler.pkl` in the project folder and shows accuracy and confusion matrix.

## 3. Run Streamlit

```bash
streamlit run app.py
```

## 4. GitHub upload

Upload all six required project files, including the two generated `.pkl` files, to a **public** GitHub repository.

## 5. Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ using GitHub.
2. Select **Create app**.
3. Choose your public repository and branch.
4. Set the main file path to `app.py`.
5. Click **Deploy**.

Make sure `knn_model.pkl` and `scaler.pkl` are in the repository root beside `app.py`.
