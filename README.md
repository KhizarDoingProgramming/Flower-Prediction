# ProgForAi — Flower Classification using Machine Learning

A desktop application built with Python, Tkinter, pandas, and scikit-learn to classify 10 flower species from their physical measurements.

---

## Features

* **10 Flower Species**: Rose, Tulip, Sunflower, Lily, Daisy, Orchid, Iris, Lavender, Marigold, and Hibiscus.
* **CSV-Driven Training**: Trains a `RandomForestClassifier` with `StandardScaler` on `flowers_dataset.csv`.
* **Clean Desktop UI**: Simple Tkinter interface with input validation, Clear button, and result display.
* **Prediction History**: Automatically saves each prediction with timestamp and measurements in `prediction_history.json`.

---

## Setup and Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the application:**
   ```bash
   python app.py
   ```

---

## How It Works

1. `FlowerClassifier` loads `flowers_dataset.csv`, scales the 4 input features (`Petal_Size`, `Sepal_Width`, `Stem_Length`, `Leaf_Width`) using `StandardScaler`, and trains a `RandomForestClassifier`.
2. `ProgForAiApp` provides the Tkinter interface, validates user inputs, displays the predicted species, and saves the record to `prediction_history.json`.
