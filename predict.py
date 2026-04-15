from joblib import load
import pandas as pd

# load model
model = load("models/model_with_exam.pkl")

print("Model loaded\n")

# 👇 take input from user
study_hours = int(input("Enter study hours per day: "))
attendance = int(input("Enter attendance %: "))
sleep = int(input("Enter sleep hours: "))
assignment = int(input("Enter assignment score: "))
midterm = int(input("Enter midterm score: "))
final = int(input("Enter final exam score: "))
participation = int(input("Enter participation score: "))

gender = input("Gender (Male/Female): ")
internet = input("Internet access (Yes/No): ")
extra = input("Extra classes (Yes/No): ")
parent = input("Parent education (High School/Master/PhD): ")

# convert to model format
data = {
    "study_hours_per_day": study_hours,
    "attendance_percentage": attendance,
    "sleep_hours": sleep,
    "assignment_score": assignment,
    "midterm_score": midterm,
    "final_exam_score": final,
    "participation_score": participation,

    "gender_Male": 1 if gender == "Male" else 0,
    "internet_access_Yes": 1 if internet == "Yes" else 0,
    "extra_classes_Yes": 1 if extra == "Yes" else 0,

    "parent_education_High School": 1 if parent == "High School" else 0,
    "parent_education_Master": 1 if parent == "Master" else 0,
    "parent_education_PhD": 1 if parent == "PhD" else 0
}

# convert to dataframe
new_data = pd.DataFrame([data])

# predict
prediction = model.predict(new_data)

print("\nPredicted Grade:", prediction[0])