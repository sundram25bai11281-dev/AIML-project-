# 🧠 Student Wellness & Burnout Risk Classifier
### BYOP Project | AI & ML Course | VIT Bhopal University

---

## Problem Statement

University students often struggle to recognize the onset of burnout until it physically or mentally stops them from working. While we track our steps and screen time, we rarely synthesize this data to predict our cognitive fatigue.

> **Goal:** Build a machine learning classification model that takes daily habit metrics as inputs and categorizes the student's risk of burnout for the next day — enabling proactive rest or schedule adjustments.

---

## Project Overview

This project implements an end-to-end supervised machine learning pipeline that:

1. **Generates** a realistic synthetic dataset of 1,200 daily student habit logs
2. **Performs EDA** — visualizes class distribution, feature correlations, and box plots
3. **Trains 5 classifiers** — Logistic Regression, KNN, SVM, Random Forest, Gradient Boosting
4. **Evaluates** each model using accuracy, 5-fold cross-validation, and AUC (OvR)
5. **Selects** the best model and saves it
6. **Provides** a prediction CLI to classify new habit logs with wellness advice

---

## Input Features

| Feature | Description | Range |
|---|---|---|
| `sleep_hours` | Hours of sleep last night | 3 – 10 |
| `study_hours` | Hours spent studying or coding | 0 – 14 |
| `screen_time_hours` | Recreational screen time | 0 – 8 |
| `exercise_minutes` | Physical activity duration | 0 – 90 |
| `meals_per_day` | Proper meals eaten | 1 – 4 |
| `social_interactions` | Meaningful social events | 0 – 6 |
| `stress_level` | Self-reported stress (1 = none, 10 = extreme) | 1 – 10 |
| `caffeine_intake` | Cups of tea or coffee | 0 – 6 |
| `mood_score` | Self-reported mood (1 = very low, 10 = great) | 1 – 10 |
| `assignment_deadlines` | Pending deadlines today | 0 – 5 |

## Output Classes

| Class | Meaning |
|---|---|
| 🟢 **Low** | Healthy routine, low burnout probability |
| 🟡 **Medium** | Moderate risk — proactive adjustments recommended |
| 🔴 **High** | High burnout risk — rest and schedule changes needed |

---

## Project Structure

```
burnout-classifier/
│
├── burnout_classifier.py   # Main pipeline: data gen, EDA, training, evaluation
├── predict.py              # Inference CLI with wellness recommendations
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── burnout_dataset.csv     # Generated after training (1,200 samples)
│
├── model/
│   ├── burnout_model.pkl   # Best trained model (sklearn Pipeline)
│   ├── feature_names.pkl   # Ordered feature list
│   └── class_order.pkl     # Class label order
│
└── plots/
    ├── class_distribution.png
    ├── correlation_heatmap.png
    ├── feature_boxplots.png
    ├── model_comparison.png
    ├── cm_<best_model>.png
    └── feature_importance_<best_model>.png
```

---

## Setup & Installation

### Prerequisites
- Python 3.9 or above
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Step 1 — Train the Model

```bash
python burnout_classifier.py
```

This will:
- Generate `burnout_dataset.csv`
- Run EDA and save plots to `plots/`
- Train all 5 models and print a leaderboard
- Save the best model to `model/burnout_model.pkl`

**Expected output:**

```
════════════════════════════════════════════════════
  Student Wellness & Burnout Risk Classifier
  BYOP  |  AI & ML  |  VIT Bhopal University
════════════════════════════════════════════════════

[1/5] Generating synthetic dataset …
       Samples: 1200  |  Class balance:
       Low      480
       Medium   420
       High     300

[2/5] Running Exploratory Data Analysis …
       [EDA] Plots saved → plots/

[3/5] Preprocessing …
       Train=960  Test=240

[4/5] Training & evaluating models …
  Logistic Regression          Acc=0.821  CV=0.819±0.014  AUC=0.934
  K-Nearest Neighbors          Acc=0.837  CV=0.826±0.018  AUC=0.931
  Support Vector Machine       Acc=0.862  CV=0.857±0.012  AUC=0.956
  Random Forest                Acc=0.891  CV=0.878±0.011  AUC=0.971
  Gradient Boosting            Acc=0.904  CV=0.892±0.009  AUC=0.974

  Best model: Gradient Boosting
```

### Step 2 — Predict Burnout Risk

**Interactive mode (enter your own day's data):**
```bash
python predict.py
```

**Demo mode (3 preset scenarios):**
```bash
python predict.py --demo
```

**Batch mode from CSV:**
```bash
python predict.py --csv my_days.csv
```

**Demo output example:**

```
══════════════════════════════════════════════════════
  Scenario : Pre-Exam Crunch
  Prediction : 🔴  HIGH RISK
  High burnout risk detected! Proactive rest is strongly recommended.

  Confidence breakdown:
    Low      ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   3.1%
    Medium   ████░░░░░░░░░░░░░░░░░░░░░░░░░░  13.4%
    High     █████████████████████████░░░░░  83.5% ◄

  Recommendations:
    1. Prioritise 8 hours of sleep — reschedule non-critical tasks.
    2. Take at least one full rest break tomorrow (2+ hours, no study).
    3. Avoid caffeine after 3 PM; it disrupts sleep quality.
    4. Talk to a friend or counsellor — social support reduces cortisol.
══════════════════════════════════════════════════════
```

---

## ML Concepts Demonstrated

| Concept | Implementation |
|---|---|
| Supervised Classification | Multi-class target: Low / Medium / High |
| Feature Engineering | Domain-informed burnout score for label generation |
| Data Preprocessing | `StandardScaler` inside `sklearn.Pipeline` |
| Model Comparison | 5 algorithms benchmarked side-by-side |
| Cross-Validation | `StratifiedKFold(n_splits=5)` for robust evaluation |
| Evaluation Metrics | Accuracy, Precision, Recall, F1, AUC (OvR) |
| Model Persistence | `joblib.dump` / `joblib.load` |
| Visualization | Confusion matrix, feature importance, correlation heatmap |

---

## Extending the Project (Ideas)

- Replace synthetic data with a real survey dataset (e.g., Kaggle Student Burnout)
- Add a Streamlit or Flask web dashboard for daily log entry
- Implement SMOTE for class imbalance handling
- Use SHAP values for explainability
- Add a weekly trend tracker with line charts
- Integrate with Google Fit / Apple Health via API for automatic data import

---

## Author

**Sundram**  
VIT Bhopal University — B.Tech CSE  
Course: Artificial Intelligence & Machine Learning  
BYOP (Build Your Own Project)

---

## License

MIT — free to use, modify, and extend for academic purposes.
