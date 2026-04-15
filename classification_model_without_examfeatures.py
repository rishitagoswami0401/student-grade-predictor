import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import json
from joblib import dump
# load dataset
df = pd.read_csv("student_performance_data.csv")

#show first rows
print(df.head())

#check structure
print(df.info())

#basic stats
print(df.describe())

#drop unnecessary data 
X = df.drop(columns=[
    "student_id",
    "overall_score",
    "grade",
    "assignment_score",
    "midterm_score",
    "final_exam_score",
    "participation_score"
])

# target column (what we want to predict)
y = df["grade"]

# one-hot encode categorical columns in X
#convert str data to numerical data
X = pd.get_dummies(
    X,
    columns=['gender', 'internet_access', 'extra_classes', 'parent_education'],
    drop_first=True
)

# convert True/False → 1/0
X = X.astype(int)

# check result
print("After encoding:")
print("X shape:", X.shape)
print(X.head())

#save feature_columns for saved data
with open("models/feature_columns_without.json", "w") as f:
    json.dump(list(X.columns), f)

print("Feature columns (without exam) saved")

#train test split model
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42     # for reproducibility
)

# check shapes
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# create model
model = RandomForestClassifier(
    n_estimators=100,   # number of trees
    class_weight="balanced",
    random_state=42,
)

# train model
model.fit(X_train, y_train)

print("Model training done")

#save model 
dump(model, "models/model_without_exam.pkl")
print("Model saved successfully")


# predict on test data
y_pred = model.predict(X_test)

# show first 10 predictions
print("Predictions:", y_pred[:10])

# show actual values
print("Actual:", y_test[:10].values)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Precision
precision = precision_score(y_test, y_pred, average='weighted')

# Recall
recall = recall_score(y_test, y_pred, average='weighted')

# F1 Score
f1 = f1_score(y_test, y_pred, average='weighted')

# print results
print("\nEvaluation Metrics:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

#confusion matrix 
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Feature Importance

importance = pd.Series(model.feature_importances_, index=X.columns)

print("\nFeature Importance:")
print(importance.sort_values(ascending=False))

# Confusion Matrix Plot
plt.figure()

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)

plt.title("Confusion Matrix (Model without Exam Features)")

# ✅ SAVE IMAGE
plt.savefig("results/confusion_matrix_without_exam.png")
plt.show()

#feature importance chart
# get feature importance from model
importance = pd.Series(model.feature_importances_, index=X.columns)

# sort values (highest first)
importance = importance.sort_values(ascending=False)

# plot chart
plt.figure(figsize=(8,6))

# sort values
importance = importance.sort_values(ascending=True)

# plot horizontal
# get feature importance from model
importance = pd.Series(model.feature_importances_, index=X.columns)

# sort values (highest first)
importance = importance.sort_values(ascending=False)

# plot chart
plt.figure()

importance.plot(kind='bar')

plt.title("Feature Importance (Model without Exam Features)")
plt.xlabel("Features")
plt.ylabel("Importance")

# ✅ SAVE IMAGE
plt.savefig("results/feature_importance_without_exam.png")

plt.show()

#storing results in json file 

results = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1
}

with open("results_without_exam.json", "w") as f:
    json.dump(results, f)

print("Results saved (without exam features)")