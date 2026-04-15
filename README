# 🎓 Student Grade Predictor
🚀 Live Demo: https://student-grade-predictor-n53fz3yuwry7dbawpkj9vl.streamlit.app

## 📌 Overview

This project is a Machine Learning web application that predicts student grades based on academic performance and lifestyle factors.

It provides two prediction modes:

- 📘 Full Academic Model — uses exam scores for high accuracy  
- 📊 Habits-Based Model — uses only behavioral data for early prediction  

This allows comparison between performance-driven and behavior-driven predictions.

## ✨ Features

- 🔄 Dual model selection — with and without exam data
- 🎯 Real-time grade prediction (A / B / C / D)
- 📈 Feature importance visualization per model
- 🧾 Confusion matrix for model evaluation
- ⚠️ Smart warning shown for lower accuracy model
- 🎨 Clean and interactive UI built with Streamlit


## 📸 Screenshots

Below are key visuals from the application demonstrating the user interface, model insights, and evaluation results.

### 🔹 App Interface
Shows the interactive UI where users input student details and select prediction mode.
![App UI](results/screenshot_app.png)

---

### 🔹 Feature Importance — With Exam Features
Highlights that exam-related features (midterm, final score) have the highest influence on predictions.
![Feature Importance With Exam](results/feature_importance_with_exam.png)

---

### 🔹 Feature Importance — Without Exam Features
Shows that behavioral factors like attendance and study hours have moderate influence.
![Feature Importance Without Exam](results/feature_importance_without_exam.png)

---

### 🔹 Confusion Matrix — With Exam Features
Demonstrates high prediction accuracy when exam data is included.
![Confusion Matrix With Exam](results/confusion_matrix_with_exam.png)

---

### 🔹 Confusion Matrix — Without Exam Features
Shows reduced accuracy and bias toward average grades when exam data is excluded.
![Confusion Matrix Without Exam](results/confusion_matrix_without_exam.png)

## 🧠 Machine Learning Details

| | With Exam Features | Without Exam Features |
|---|---|---|
| **Model** | Random Forest Classifier | Random Forest Classifier |
| **Accuracy** | 88.6% | 43% |
| **Top Feature** | Final Exam Score | Attendance Percentage |
| **Use Case** | Mid/End semester | Start of semester |

### Preprocessing
- One-hot encoding for categorical features (gender, internet access,
  extra classes, parent education)
- Feature columns saved as JSON for consistent prediction
- Target: Grade (A=3, B=2, C=1, D=0) — kept as string labels for
  RandomForestClassifier


### Evaluation
- Accuracy, Precision, Recall, F1 Score (weighted)
- Confusion matrix visualization
- Feature importance analysis
- Model comparison chart (with vs without exam features)


## 📊 Key Insights

- 🏆 Final exam and midterm scores are the strongest grade predictors
- 📅 Attendance percentage is the #1 behavioral predictor
- 📚 Study hours per day significantly influence performance
- 😴 Sleep hours have moderate impact on grades
- 👨‍👩‍👧 Parental education has minimal effect on grade prediction
- ⚡ Without exam scores, the model tends to predict average grades (B/C)

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| Scikit-learn | ML model training and evaluation |
| Streamlit | Web app UI and deployment |
| Matplotlib | Chart generation |
| Seaborn | Statistical visualizations |
| Joblib | Model saving and loading |

---

## 📁 Project Structure
student-grade-predictor/
├── app.py                                   ← Streamlit web app
├── classification_model_with_examfeatures.py ← Model 1 training
├── classification_model_without_examfeatures.py ← Model 2 training
├── predict.py                               ← Prediction logic
├── requirements.txt                         ← Dependencies
├── models/
│   ├── model_with_exam.pkl                  ← Trained model 1
│   ├── model_without_exam.pkl               ← Trained model 2
│   ├── feature_columns_with.json            ← Feature columns model 1
│   └── feature_columns_without.json         ← Feature columns model 2
├── results/
│   ├── confusion_matrix_with_exam.png
│   ├── confusion_matrix_without_exam.png
│   ├── feature_importance_with_exam.png
│   ├── feature_importance_without_exam.png
│   └── model_comparison.png
└── README.md

---

## ⚙️ Installation & Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/your-username/student-grade-predictor.git
cd student-grade-predictor

# 2. Create virtual environment
python -m venv env
source env/bin/activate      # Mac/Linux
env\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```
## 📊 Dataset

- **Source:** Kaggle — Student Performance Dataset
- **Size:** 10,000 student records
- **Features:** 14 columns including study hours, attendance,
  sleep hours, exam scores, parental education, internet access
- **Target:** Grade (A / B / C / D)

---

## 💡 What I Learned

- Difference between regression and classification problems
- Why **data leakage** is dangerous — initial R² was 0.99 due to
  target-correlated features, identified and fixed it
- How feature selection dramatically impacts accuracy (43% → 88.6%)
- Importance of `stratify=y` in train-test split for balanced classes
- Why `average='weighted'` matters in multi-class F1 scoring
- End-to-end ML pipeline: data → preprocessing → training →
  evaluation → deployment

## 🔮 Future Improvements

- [ ] Add SHAP explainability for individual predictions
- [ ] Add regression model to predict exact score (not just grade)
- [ ] Expand dataset with more diverse student records
- [ ] Add student progress tracking over multiple semesters

---

## 👨‍💻 Author

**Rishita Goswami**
- LinkedIn: www.linkedin.com/in/rishita-goswami-04937b274
- GitHub: https://github.com/rishitagoswami0401/student-grade-predictor

---

*Built as a first ML project to learn end-to-end machine learning pipeline*
