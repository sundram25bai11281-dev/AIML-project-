"""
predict.py — Student Burnout Risk Predictor
=============================================
Loads the trained model and classifies a new day's habit log.

Usage
-----
    python predict.py                        # interactive prompt
    python predict.py --demo                 # run a preset demo case
    python predict.py --csv my_day.csv       # predict from a CSV row
"""

import argparse
import json
import joblib
import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# Load artefacts
# ──────────────────────────────────────────────────────────────────────────────

MODEL_PATH    = "model/burnout_model.pkl"
FEATURES_PATH = "model/feature_names.pkl"
CLASSES_PATH  = "model/class_order.pkl"

FEATURE_META = {
    "sleep_hours":          ("Hours of sleep last night",            3.0, 10.0),
    "study_hours":          ("Hours spent studying/coding",          0.0, 14.0),
    "screen_time_hours":    ("Recreational screen time (hours)",     0.0,  8.0),
    "exercise_minutes":     ("Exercise/activity (minutes)",          0.0, 90.0),
    "meals_per_day":        ("Proper meals eaten today",             1.0,  4.0),
    "social_interactions":  ("Meaningful social events today",       0.0,  6.0),
    "stress_level":         ("Stress level (1 = low, 10 = extreme)", 1.0, 10.0),
    "caffeine_intake":      ("Cups of tea/coffee today",             0.0,  6.0),
    "mood_score":           ("Overall mood (1 = very low, 10 = great)",1.0,10.0),
    "assignment_deadlines": ("Pending assignment deadlines",         0.0,  5.0),
}

RISK_ADVICE = {
    "Low": (
        "🟢  LOW RISK",
        "Great job maintaining a healthy routine! Keep up the good habits.",
        [
            "Maintain consistent sleep and study schedule.",
            "Continue exercising and socialising regularly.",
            "Use this balanced state to tackle challenging tasks.",
        ],
    ),
    "Medium": (
        "🟡  MEDIUM RISK",
        "Moderate burnout indicators detected. Consider some proactive adjustments.",
        [
            "Aim for at least 7 hours of sleep tonight.",
            "Break study sessions with 10-min movement breaks (Pomodoro).",
            "Limit recreational screen time to under 2 hours in the evening.",
            "Eat a complete meal — skipping meals amplifies fatigue.",
        ],
    ),
    "High": (
        "🔴  HIGH RISK",
        "High burnout risk detected! Proactive rest is strongly recommended.",
        [
            "Prioritise 8 hours of sleep — reschedule non-critical tasks.",
            "Take at least one full rest break tomorrow (2+ hours, no study).",
            "Avoid caffeine after 3 PM; it disrupts sleep quality.",
            "Talk to a friend or counsellor — social support reduces cortisol.",
            "Consider a light 20-minute walk to reset your nervous system.",
            "Review deadlines with a TA/professor if overwhelmed.",
        ],
    ),
}


def load_model():
    try:
        model    = joblib.load(MODEL_PATH)
        features = joblib.load(FEATURES_PATH)
        classes  = joblib.load(CLASSES_PATH)
        return model, features, classes
    except FileNotFoundError:
        print("\n  [ERROR] Model not found. Run burnout_classifier.py first.\n")
        raise SystemExit(1)


# ──────────────────────────────────────────────────────────────────────────────
# Input helpers
# ──────────────────────────────────────────────────────────────────────────────

def prompt_user(features: list) -> dict:
    print("\n" + "─" * 55)
    print("  Enter today's habit data (press Enter for default)")
    print("─" * 55)
    data = {}
    defaults = {
        "sleep_hours": 6.5, "study_hours": 7.0, "screen_time_hours": 3.0,
        "exercise_minutes": 20, "meals_per_day": 3, "social_interactions": 2,
        "stress_level": 6.0, "caffeine_intake": 2.0, "mood_score": 5.0,
        "assignment_deadlines": 2,
    }
    for feat in features:
        desc, lo, hi = FEATURE_META[feat]
        default = defaults.get(feat, (lo + hi) / 2)
        while True:
            raw = input(f"  {desc} [{lo}–{hi}] (default {default}): ").strip()
            if raw == "":
                data[feat] = default
                break
            try:
                val = float(raw)
                if lo <= val <= hi:
                    data[feat] = val
                    break
                print(f"    ⚠  Please enter a value between {lo} and {hi}.")
            except ValueError:
                print("    ⚠  Invalid input — enter a number.")
    return data


DEMO_CASES = [
    {   # Healthy student
        "sleep_hours": 8.0, "study_hours": 5.0, "screen_time_hours": 1.5,
        "exercise_minutes": 45, "meals_per_day": 3, "social_interactions": 4,
        "stress_level": 3.0, "caffeine_intake": 1.0, "mood_score": 8.0,
        "assignment_deadlines": 1,
        "_label": "Healthy Baseline",
    },
    {   # At-risk student
        "sleep_hours": 5.0, "study_hours": 11.0, "screen_time_hours": 5.0,
        "exercise_minutes": 5, "meals_per_day": 1, "social_interactions": 0,
        "stress_level": 8.5, "caffeine_intake": 5.0, "mood_score": 3.0,
        "assignment_deadlines": 4,
        "_label": "Pre-Exam Crunch",
    },
    {   # Moderate case
        "sleep_hours": 6.5, "study_hours": 8.0, "screen_time_hours": 3.0,
        "exercise_minutes": 20, "meals_per_day": 2, "social_interactions": 2,
        "stress_level": 6.0, "caffeine_intake": 3.0, "mood_score": 5.5,
        "assignment_deadlines": 2,
        "_label": "Typical Weekday",
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# Prediction & display
# ──────────────────────────────────────────────────────────────────────────────

def predict_and_display(model, features: list, data: dict, case_label: str = "") -> str:
    X = np.array([[data[f] for f in features]])
    label = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    class_order = joblib.load(CLASSES_PATH)

    title, summary, tips = RISK_ADVICE[label]

    print("\n" + "═" * 55)
    if case_label:
        print(f"  Scenario : {case_label}")
    print(f"  Prediction : {title}")
    print(f"  {summary}")
    print()

    # Probability bar chart (ASCII)
    print("  Confidence breakdown:")
    for cls, prob in zip(class_order, proba):
        bar_len = int(prob * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        marker = " ◄" if cls == label else ""
        print(f"    {cls:<8} {bar}  {prob*100:5.1f}%{marker}")

    print()
    print("  Recommendations:")
    for i, tip in enumerate(tips, 1):
        print(f"    {i}. {tip}")
    print("═" * 55 + "\n")
    return label


def predict_from_csv(model, features: list, path: str) -> None:
    df = pd.read_csv(path)
    for i, row in df.iterrows():
        data = {f: row[f] for f in features if f in row}
        predict_and_display(model, features, data, case_label=f"Row {i+1}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Student Burnout Risk Predictor")
    parser.add_argument("--demo", action="store_true", help="Run preset demo cases")
    parser.add_argument("--csv",  type=str,            help="Path to CSV with input rows")
    args = parser.parse_args()

    print("\n" + "═" * 55)
    print("  Student Wellness & Burnout Risk Predictor")
    print("  BYOP  |  AI & ML  |  VIT Bhopal University")
    print("═" * 55)

    model, features, classes = load_model()
    print(f"  Model loaded. Classes: {classes}\n")

    if args.demo:
        for case in DEMO_CASES:
            label = case.pop("_label")
            predict_and_display(model, features, case, case_label=label)
    elif args.csv:
        predict_from_csv(model, features, args.csv)
    else:
        while True:
            data = prompt_user(features)
            predict_and_display(model, features, data)
            again = input("  Predict another day? (y/n): ").strip().lower()
            if again != "y":
                print("  Stay well, take breaks, and hydrate. 💧\n")
                break


if __name__ == "__main__":
    main()
