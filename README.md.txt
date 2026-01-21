# Iris Classifier (Decision Tree)

## Overview
End‑to‑end ML example from Digital Marketing Mastery Module → builds a decision‑tree classifier on the classic Iris dataset using scikit‑learn.

## Quick start
```bash
git clone https://github.com/<YOUR_USERNAME>/iris-classifier.git
cd iris-classifier
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/train.py

Project Structure
iris-classifier/
├── data/ # (empty – Iris is loaded from scikit‑learn)
├── notebooks/
│ └── iris_model.ipynb # walk‑through notebook
├── src/
│ └── train.py # reproducible CLI script
├── tests/
│ └── test_train.py # basic pytest
├── outputs/ # created automatically (model & figures)
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt