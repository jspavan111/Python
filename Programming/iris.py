# iris.py — full pipeline
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------- 1. Load ----------
iris = load_iris()
X, y = iris.data, iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df["species"] = [iris.target_names[i] for i in y]
print(df.head())
print(df["species"].value_counts(), "\n")

# ---------- 2. EDA ----------
sns.pairplot(df, hue="species", height=2)
plt.show()

sns.heatmap(df.drop(columns="species").corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()

# ---------- 3. Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- 4. Scale (fit on train only) ----------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ---------- 5. Compare models ----------
models = {
    "KNN (k=5)":           KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(random_state=42),
}
for name, m in models.items():
    s = cross_val_score(m, X_train_scaled, y_train, cv=5)
    print(f"{name:20s} CV accuracy: {s.mean():.3f} ± {s.std():.3f}")
print()

# ---------- 6. Final model + test evaluation ----------
final_model = RandomForestClassifier(random_state=42)
final_model.fit(X_train_scaled, y_train)
y_pred = final_model.predict(X_test_scaled)

print("Test accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ---------- 7. Confusion matrix ----------
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
plt.show()

# ---------- 8. Feature importance ----------
imp = pd.Series(final_model.feature_importances_, index=iris.feature_names).sort_values()
imp.plot(kind="barh"); plt.title("Feature Importance"); plt.show()
print(imp, "\n")

# ---------- 9. Save + predict ----------
joblib.dump(final_model, "iris_model.joblib")
joblib.dump(scaler, "iris_scaler.joblib")

def predict_species(sl, sw, pl, pw):
    Xn = scaler.transform([[sl, sw, pl, pw]])
    p = final_model.predict(Xn)[0]
    proba = dict(zip(iris.target_names, final_model.predict_proba(Xn)[0].round(2)))
    return iris.target_names[p], proba

print(predict_species(5.1, 3.5, 1.4, 0.2))
print(predict_species(6.7, 3.0, 5.2, 2.3))