from pathlib import Path

import joblib
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]
TARGET_COLUMN = "species"
K_VALUES = [3, 5, 7, 9]
PROJECT_DIR = Path(__file__).resolve().parent


def load_and_clean_data():
    penguins = sns.load_dataset("penguins")
    penguins = penguins[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()
    return penguins


def train_and_export_model():
    penguins = load_and_clean_data()
    X = penguins[FEATURE_COLUMNS]
    y = penguins[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    best_k = None
    best_accuracy = -1.0
    best_model = None

    print("K value comparison:")
    for k in K_VALUES:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, predictions)
        print(f"k={k}: accuracy={accuracy:.4f}")

        if accuracy > best_accuracy:
            best_k = k
            best_accuracy = accuracy
            best_model = model

    final_predictions = best_model.predict(X_test_scaled)

    print(f"\nBest K: {best_k}")
    print(f"Test accuracy: {accuracy_score(y_test, final_predictions):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, final_predictions, labels=best_model.classes_))

    joblib.dump(best_model, PROJECT_DIR / "knn_model.pkl")
    joblib.dump(scaler, PROJECT_DIR / "scaler.pkl")
    print("\nSaved knn_model.pkl and scaler.pkl")


if __name__ == "__main__":
    train_and_export_model()
