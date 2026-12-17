import pandas as pd
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Part 1: Load the built-in Penguins dataset
df = sns.load_dataset("penguins")

# Select the four numerical features and target
features = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g"
]
target = "species"

# Handle missing values
data = df[features + [target]].dropna()
X = data[features]
y = data[target]

# Part 2: Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Fit scaler only on training data; transform both sets
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Compare the required K values
k_values = [3, 5, 7, 9]
results = []

for k in k_values:
    candidate_model = KNeighborsClassifier(n_neighbors=k)
    candidate_model.fit(X_train_scaled, y_train)
    candidate_predictions = candidate_model.predict(X_test_scaled)
    score = accuracy_score(y_test, candidate_predictions)
    results.append({"K": k, "Accuracy": score})

results_df = pd.DataFrame(results)
print("Accuracy for each K value:")
print(results_df.to_string(index=False))

best_k = int(results_df.loc[results_df["Accuracy"].idxmax(), "K"])

# Train the final model using the best K
knn_model = KNeighborsClassifier(n_neighbors=best_k)
knn_model.fit(X_train_scaled, y_train)
y_pred = knn_model.predict(X_test_scaled)

# Evaluate final model
print(f"\nBest K: {best_k}")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=knn_model.classes_))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Part 3: Export the trained model and fitted scaler
joblib.dump(knn_model, "knn_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nSaved knn_model.pkl and scaler.pkl successfully.")
