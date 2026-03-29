# Project Description
## Student Wellness & Burnout Risk Classifier
**BYOP | Artificial Intelligence & Machine Learning | VIT Bhopal University**

---

### One-Line Summary
A machine learning classification pipeline that predicts next-day burnout risk for university students from daily behavioral and physiological habit metrics — enabling proactive rest and schedule adjustments before exhaustion sets in.

---

### Background & Motivation

University students pursuing intensive technical programs face a paradox: they are equipped with sophisticated productivity tools, yet chronically underserved when it comes to cognitive wellness monitoring. The result is a predictable cycle — heavy coursework, missed sleep, poor nutrition, reduced exercise — that cascades into burnout, often undetected until it manifests as a performance crisis.

The core problem is a detection gap. Traditional self-awareness fails because burnout develops gradually and students normalize the symptoms. What is needed is a lightweight, data-driven system that synthesizes multiple daily signals and flags risk before it compounds.

This project applies supervised machine learning to close that gap.

---

### What the Project Does

The classifier takes ten daily habit inputs logged by a student and outputs a burnout risk classification for the following day:

- 🟢 **Low Risk** — Healthy routine; maintain current patterns
- 🟡 **Medium Risk** — Moderate warning signs; proactive adjustments recommended
- 🔴 **High Risk** — Significant burnout indicators; rest and schedule changes needed

Each prediction is accompanied by a confidence breakdown across all three classes and a set of personalized wellness recommendations specific to the predicted risk level.

---

### Technical Approach

The project implements a complete supervised ML workflow:

**Data** — A 1,200-sample synthetic dataset was generated, simulating realistic student daily logs. Features include sleep duration, study hours, screen time, exercise, meals consumed, social interactions, self-reported stress, caffeine intake, mood score, and pending assignment deadlines. Labels are derived from a domain-informed weighted burnout score with added Gaussian noise.

**Preprocessing** — Features are standardized using StandardScaler, encapsulated inside an sklearn Pipeline to prevent data leakage. An 80/20 stratified train/test split preserves class proportions.

**Models** — Five classifiers are trained and benchmarked: Logistic Regression, K-Nearest Neighbors, Support Vector Machine (RBF kernel), Random Forest, and Gradient Boosting.

**Evaluation** — Each model is evaluated on test accuracy, 5-fold stratified cross-validation (mean ± std), and weighted AUC (One-vs-Rest). The best model is selected and serialized using joblib.

**Inference** — A command-line prediction tool accepts inputs interactively, from preset demo scenarios, or from a CSV file. It returns the predicted class, per-class probability bars, and wellness advice.

---

### Results

The Gradient Boosting classifier achieved the strongest performance:

| Metric              | Value  |
|---------------------|--------|
| Test Accuracy       | ~90%   |
| CV Mean (5-fold)    | ~89.2% |
| CV Std              | ±0.009 |
| AUC (OvR weighted)  | ~0.974 |

The top predictive features were stress_level, sleep_hours, and mood_score — consistent with established research on burnout drivers in academic populations.

---

### ML Concepts Demonstrated

This project was designed as a comprehensive demonstration of the AI & ML course curriculum:

- Supervised multi-class classification
- Domain-informed feature and label engineering
- Preprocessing pipelines with leakage prevention
- Model selection via cross-validation
- Evaluation using accuracy, precision, recall, F1, and AUC
- Ensemble methods (Random Forest, Gradient Boosting)
- Model persistence and deployment
- Exploratory data analysis with matplotlib and seaborn

---

### Files Delivered

| File | Description |
|------|-------------|
| `burnout_classifier.py` | Full training pipeline |
| `predict.py` | CLI inference tool with wellness advice |
| `requirements.txt` | Python dependencies |
| `README.md` | Setup guide, usage, and documentation |

---

### Real-World Relevance

This project sits at the intersection of health technology and machine learning — one of the fastest-growing application domains. The approach is directly extensible to real datasets (student surveys, wearable sensors), richer models (LSTMs for temporal patterns), and production interfaces (Streamlit dashboards or mobile apps). It demonstrates not just technical ML proficiency, but the ability to frame a human problem as a solvable classification task and ship a working system end-to-end.

---

*Submitted as part of the BYOP (Build Your Own Project) component of the AI & ML course.*
*VIT Bhopal University | March 2026*
