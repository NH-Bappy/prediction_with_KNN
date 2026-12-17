# Penguin Species Prediction with KNN

This project trains a K-Nearest Neighbors (KNN) classifier to predict a
penguin's species from four physical measurements. A Streamlit web application
provides a simple interface for making predictions.

## What I Built

- Loaded the Palmer Penguins dataset using Seaborn.
- Removed rows with missing values from the selected features.
- Used these four measurement features:
  - Bill length (mm)
  - Bill depth (mm)
  - Flipper length (mm)
  - Body mass (g)
- Standardized the features with `StandardScaler`.
- Split the data into training and test sets with stratification.
- Compared `k = 3`, `k = 5`, `k = 7`, and `k = 9`.
- Selected and saved the KNN model with the highest test accuracy.
- Built a Streamlit interface that accepts measurements and displays a species
  prediction.

The possible species predictions are:

- Adelie
- Chinstrap
- Gentoo

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy (through the Python data science libraries)
- Scikit-learn
- Seaborn
- Joblib

## Project Files

```text
app.py            Streamlit web application
train.py          Data loading, training, evaluation, and model export
knn_model.pkl     Saved KNN classifier
scaler.pkl        Saved StandardScaler
requirements.txt  Python dependencies
```

## Requirements

- Python 3.10 or newer
- Internet access may be needed the first time `seaborn.load_dataset(...)`
  downloads the Penguins dataset

## Setup and Installation

Clone the repository and open the project directory:

```bash
git clone https://github.com/NH-Bappy/prediction_with_KNN.git
cd prediction_with_KNN
```

Create and activate a virtual environment.

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Retraining the Model

To download/load the dataset, test several K values, evaluate the best model,
and replace `knn_model.pkl` and `scaler.pkl`, run:

```bash
python train.py
```

The script prints the accuracy for each K value, the best K, test accuracy,
and the confusion matrix.

## Running the Application

Make sure your virtual environment is activated, then run:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, usually
`http://localhost:8501`. Enter the four measurements and select
**Predict Species**.

## How to Use It

1. Start the Streamlit application.
2. Enter bill length and bill depth in millimeters.
3. Enter flipper length in millimeters.
4. Enter body mass in grams.
5. Click **Predict Species**.
6. Read the predicted species from the success message.

Keep the input units consistent with the units used during training.
