import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

#load dataset
df = pd.read_csv("student_performance_data.csv")

#show first rows
print(df.head())

#check structure
print(df.info())

#basic stats
print(df.describe())

#drop unnecessary data 
X = df.drop(['student_id', 'overall_score', 'grade'], axis=1)
y = df["overall_score"]

# one-hot encode categorical columns in X
#convert str data to numerical data
X = pd.get_dummies(
    X,
    columns=['gender', 'internet_access', 'extra_classes', 'parent_education'],
    drop_first=True
)

# check result
print("check results")
print("X shape:", X.shape)
print("y shape:", y.shape)
print(X.head())

# convert True/False → 1/0
X = X.astype(int)
# check again
print("After conversion:")
print(X.head())

#train test split model

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# check shapes
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

#Train model
# create model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

# train model
model.fit(X_train, y_train)

print("Model training done ")

# Feature importance - must do
importance = pd.Series(model.feature_importances_, index=X.columns)
print(importance.sort_values(ascending=False))

# make predictions
y_pred = model.predict(X_test)

print("First 5 predictions:", y_pred[:5])

#evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# Regression Chart
# -------- Chart 1: Actual vs Predicted --------
plt.figure()

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Score")
plt.ylabel("Predicted Score")
plt.title("Actual vs Predicted Scores")

plt.show()


# -------- Chart 2: Error Distribution --------
errors = y_test - y_pred

plt.figure()

plt.hist(errors, bins=30)
plt.xlabel("Error (Actual - Predicted)")
plt.ylabel("Frequency")
plt.title("Error Distribution")

plt.show()