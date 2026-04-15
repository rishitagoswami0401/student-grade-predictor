import json
import matplotlib.pyplot as plt

# load results
with open("results_with_exam.json") as f:
    with_exam = json.load(f)

with open("results_without_exam.json") as f:
    without_exam = json.load(f)

# metrics
metrics = ["accuracy", "precision", "recall", "f1"]

with_values = [with_exam[m] for m in metrics]
without_values = [without_exam[m] for m in metrics]

x = range(len(metrics))

plt.figure(figsize=(8,6))

plt.plot(x, with_values, marker='o', label="With Exam Features")
plt.plot(x, without_values, marker='o', label="Without Exam Features")

plt.xticks(x, ["Accuracy", "Precision", "Recall", "F1 Score"])
plt.title("Model Performance Comparison")
plt.xlabel("Metrics")
plt.ylabel("Score")
plt.legend()

plt.tight_layout()

# ✅ SAVE IMAGE
plt.savefig("results/model_comparison.png")
plt.show()