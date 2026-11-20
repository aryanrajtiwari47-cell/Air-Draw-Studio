import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

# -------------------------------------------------------------
# 1. Load Cleaned Dataset
# -------------------------------------------------------------
filename = "brest_cancer.csv"
print(f"[*] Loading dataset from '{filename}'...")
df = pd.read_csv(filename)

# Split features (X) and target diagnosis (y)
X = df.drop(columns=['diagnosis'])
y = df['diagnosis']

print(f"Total samples: {X.shape[0]} patients, {X.shape[1]} biological features")

# -------------------------------------------------------------
# 2. Train-Test Split (80% Train, 20% Test)
# -------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape[0]} samples | Testing set: {X_test.shape[0]} samples\n")

# -------------------------------------------------------------
# 3. Feature Normalization (StandardScaler)
# -------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------------------
# 4. Initialize the 3 Prescribed Lab Models
# -------------------------------------------------------------
models = {
   "Logistic Regression": {
    "model": LogisticRegression(random_state=42, max_iter=1000),
    "use_scaled": True
},

    "Support Vector Machine": {
        "model": SVC(kernel='rbf', probability=True, random_state=42),
        "use_scaled": True
    },
    "Random Forest": {
        "model": RandomForestClassifier(n_estimators=100, random_state=42),
        "use_scaled": False  # Tree-based models are scale-invariant
    }
}

evaluation_summary = []
trained_models = {}

print("Training models and calculating metrics...")
print("-" * 80)

for name, config in models.items():
    clf = config["model"]
    
    # Train and predict
    if config["use_scaled"]:
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        y_prob = clf.predict_proba(X_test_scaled)[:, 1]
    else:
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
    
    # Store for visualization
    trained_models[name] = (clf, y_pred, y_prob)
    
    # Calculate lab metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_prob)
    
    evaluation_summary.append({
        "Model": name,
        "Accuracy (%)": round(acc * 100, 2),
        "Precision (%)": round(prec * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "F1-Score (%)": round(f1 * 100, 2),
        "ROC-AUC": round(auc_score, 4)
    })

# -------------------------------------------------------------
# 5. Display Benchmark Results Table
# -------------------------------------------------------------
results_df = pd.DataFrame(evaluation_summary)
print("\n" + "=" * 75)
print("                   AI LAB MODEL BENCHMARK RESULTS")
print("=" * 75)
print(results_df.to_string(index=False))
print("=" * 75)

# -------------------------------------------------------------
# 6. Generate and Save Visualizations
# -------------------------------------------------------------
plt.figure(figsize=(15, 4.5))

# Plot 1: Confusion Matrix for Random Forest
plt.subplot(1, 3, 1)
_, rf_preds, _ = trained_models["Random Forest"]
cm = confusion_matrix(y_test, rf_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Benign (0)', 'Malignant (1)'], 
            yticklabels=['Benign (0)', 'Malignant (1)'])
plt.title("Confusion Matrix (Random Forest)")
plt.xlabel("Predicted")
plt.ylabel("Actual")

# Plot 2: ROC Curves
plt.subplot(1, 3, 2)
for name, (_, _, probs) in trained_models.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, lw=2, label=f"{name}")
plt.plot([0, 1], [0, 1], 'k--', lw=1)
plt.title("ROC Curves Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")

# Plot 3: Top 8 Feature Importances
plt.subplot(1, 3, 3)
rf_instance = trained_models["Random Forest"][0]
top_features = pd.Series(rf_instance.feature_importances_, index=X.columns).nlargest(8)
sns.barplot(x=top_features.values, y=top_features.index, palette="mako")
plt.title("Top 8 Diagnostic Features")
plt.xlabel("Relative Importance")

plt.tight_layout()
plt.savefig("model_results.png", dpi=300)
print("\n[+] Visualizations successfully saved to 'model_results.png'!")
plt.show()
