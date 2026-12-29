# ProgForAi — Flower Classification using Machine Learning
# Built with Python, Tkinter, pandas, and scikit-learn

import os
import json
from datetime import datetime
import tkinter as tk
from tkinter import messagebox
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Constants (variables that store fixed configuration values)
DATASET_FILE = "flowers_dataset.csv"
HISTORY_FILE = "prediction_history.json"
APP_TITLE = "ProgForAi — Flower Classification"

# List of feature column names matching the CSV file
FEATURE_COLUMNS = ["Petal_Size", "Sepal_Width", "Stem_Length", "Leaf_Width"]

# Dictionary mapping CSV column names to user-friendly labels
FEATURE_LABELS = {
    "Petal_Size": "Petal Size (cm)",
    "Sepal_Width": "Sepal Width (cm)",
    "Stem_Length": "Stem Length (cm)",
    "Leaf_Width": "Leaf Width (cm)",
}


class FlowerClassifier:
    """Handles loading the dataset, training the ML model, and making predictions."""

    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.model = None
        self.scaler = StandardScaler()
        self.flower_names = []

    def train(self):
        """Load the CSV dataset and train the Random Forest model."""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                f"Dataset file '{self.csv_path}' not found in the project folder."
            )

        # Read dataset using pandas
        df = pd.read_csv(self.csv_path)

        # Extract sorted list of unique flower species
        self.flower_names = sorted(df["Flower_Type"].unique().tolist())

        # Separate input features (X) and target labels (y)
        X = df[FEATURE_COLUMNS]
        y = df["Flower_Type"]

        # Scale features so all measurements are on a similar range
        X_scaled = self.scaler.fit_transform(X)

        # Train Random Forest Classifier
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_scaled, y)

    def predict(self, measurements):
        """Predict flower species from a list of 4 float measurements."""
        if self.model is None:
            raise RuntimeError("Model is not trained yet.")

        # Convert input list into a DataFrame with matching column names
        input_df = pd.DataFrame([measurements], columns=FEATURE_COLUMNS)
        scaled_values = self.scaler.transform(input_df)
        prediction = self.model.predict(scaled_values)[0]
        return str(prediction)


def load_history():
    """Load saved prediction records from the local JSON file."""
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            if isinstance(data, list):
                return data
            return []
    except (json.JSONDecodeError, OSError):
        return []


def save_history(history_list):
    """Save prediction records to the local JSON file."""
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as file:
            json.dump(history_list, file, indent=4)
    except OSError as error:
        print(f"Could not save history: {error}")


class ProgForAiApp:
    """Main Tkinter GUI application for ProgForAi Flower Classification."""

    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("540x760")
        self.root.configure(bg="#1e1e2f")

        # Initialize and train the machine learning classifier
        self.classifier = FlowerClassifier(DATASET_FILE)
        try:
            self.classifier.train()
        except Exception as error:
            messagebox.showerror("Startup Error", str(error))
            self.root.destroy()
            return

        # Load existing prediction history from JSON
        self.history = load_history()

        # Dictionary to store Tkinter Entry widgets
        self.inputs = {}

        # Build the user interface
        self._build_ui()
        self._refresh_history_box()

    def _build_ui(self):
        """Create and arrange all GUI widgets."""
        # Header section
        header_frame = tk.Frame(self.root, bg="#2d2d44", height=90)
        header_frame.pack(fill="x")

        tk.Label(
            header_frame,
            text="ProgForAi",
            font=("Helvetica", 22, "bold"),
            bg="#2d2d44",
            fg="#a5a5ff",
        ).pack(pady=(15, 2))

        tk.Label(
            header_frame,
            text="Flower Classification using Machine Learning",
            font=("Helvetica", 11),
            bg="#2d2d44",
            fg="#cccccc",
        ).pack(pady=(0, 15))

        # Main content frame
        main_frame = tk.Frame(self.root, bg="#1e1e2f")
        main_frame.pack(expand=True, fill="both", padx=35, pady=15)

        tk.Label(
            main_frame,
            text="Enter Flower Measurements",
            font=("Helvetica", 12, "bold"),
            bg="#1e1e2f",
            fg="#8888aa",
        ).pack(pady=(0, 10))

        # Create input fields using a loop over FEATURE_COLUMNS
        for col in FEATURE_COLUMNS:
            label_text = FEATURE_LABELS[col]
            tk.Label(
                main_frame,
                text=label_text,
                font=("Helvetica", 10, "bold"),
                bg="#1e1e2f",
                fg="#ffffff",
            ).pack(anchor="w", pady=(6, 2))

            entry = tk.Entry(
                main_frame,
                font=("Helvetica", 11),
                bg="#2d2d44",
                fg="white",
                insertbackground="white",
                bd=0,
                highlightthickness=1,
            )
            entry.config(highlightbackground="#444466", highlightcolor="#a5a5ff")
            entry.pack(fill="x", ipady=6, pady=(0, 6))
            self.inputs[col] = entry

        # Buttons frame (Predict and Clear)
        btn_frame = tk.Frame(main_frame, bg="#1e1e2f")
        btn_frame.pack(fill="x", pady=15)

        self.predict_btn = tk.Button(
            btn_frame,
            text="PREDICT SPECIES",
            command=self.predict_flower,
            bg="#6c5ce7",
            fg="white",
            font=("Helvetica", 11, "bold"),
            activebackground="#5849be",
            activeforeground="white",
            cursor="hand2",
            bd=0,
            pady=10,
        )
        self.predict_btn.pack(side="left", expand=True, fill="x", padx=(0, 8))

        self.clear_btn = tk.Button(
            btn_frame,
            text="CLEAR",
            command=self.clear_inputs,
            bg="#3b3b58",
            fg="white",
            font=("Helvetica", 11, "bold"),
            activebackground="#4c4c70",
            activeforeground="white",
            cursor="hand2",
            bd=0,
            pady=10,
            width=10,
        )
        self.clear_btn.pack(side="right")

        # Result display card
        self.result_card = tk.Frame(main_frame, bg="#2d2d44", padx=15, pady=12)
        self.result_card.pack(fill="x", pady=(0, 15))

        self.result_label = tk.Label(
            self.result_card,
            text="Ready for Analysis",
            font=("Helvetica", 13, "bold"),
            bg="#2d2d44",
            fg="#8888aa",
        )
        self.result_label.pack()

        # Prediction history section
        tk.Label(
            main_frame,
            text="Recent Prediction History (Saved in JSON)",
            font=("Helvetica", 10, "bold"),
            bg="#1e1e2f",
            fg="#8888aa",
        ).pack(anchor="w", pady=(5, 4))

        self.history_listbox = tk.Listbox(
            main_frame,
            height=5,
            bg="#2d2d44",
            fg="#dcdcdc",
            font=("Helvetica", 9),
            bd=0,
            highlightthickness=1,
            highlightbackground="#444466",
            selectbackground="#6c5ce7",
        )
        self.history_listbox.pack(fill="x")

        # Footer showing supported species
        footer_frame = tk.Frame(self.root, bg="#1e1e2f", pady=10)
        footer_frame.pack(fill="x")

        species_text = "Supported Species: " + " | ".join(self.classifier.flower_names)
        tk.Label(
            footer_frame,
            text=species_text,
            font=("Helvetica", 8),
            bg="#1e1e2f",
            fg="#666688",
            wraplength=480,
        ).pack()

    def predict_flower(self):
        """Read user inputs, validate them, predict the species, and save history."""
        try:
            user_values = []
            for col in FEATURE_COLUMNS:
                raw_text = self.inputs[col].get().strip()
                if raw_text == "":
                    raise ValueError("All measurement fields are required.")
                value = float(raw_text)
                if value <= 0:
                    raise ValueError("Measurements must be positive numbers.")
                user_values.append(value)

            # Run ML prediction
            prediction = self.classifier.predict(user_values)

            # Update result card
            self.result_label.config(text=f"Predicted Species: {prediction}", fg="#00ff88")
            self.result_card.config(highlightthickness=2, highlightbackground="#00ff88")

            # Create a dictionary record and save to JSON history
            record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "measurements": {
                    FEATURE_COLUMNS[i]: user_values[i] for i in range(len(FEATURE_COLUMNS))
                },
                "predicted_species": prediction,
            }
            self.history.append(record)
            save_history(self.history)
            self._refresh_history_box()

            messagebox.showinfo("Prediction Result", f"Predicted Flower: {prediction}")

        except ValueError as error:
            messagebox.showerror("Input Error", str(error))
        except Exception as error:
            messagebox.showerror("Error", f"An error occurred: {error}")

    def clear_inputs(self):
        """Clear all input fields and reset the result card."""
        for col in FEATURE_COLUMNS:
            self.inputs[col].delete(0, tk.END)

        self.result_label.config(text="Ready for Analysis", fg="#8888aa")
        self.result_card.config(highlightthickness=0)

    def _refresh_history_box(self):
        """Display the most recent 10 predictions in the listbox."""
        self.history_listbox.delete(0, tk.END)
        # Show newest predictions first
        recent_records = self.history[-10:][::-1]
        for item in recent_records:
            time_str = item.get("timestamp", "")
            species = item.get("predicted_species", "Unknown")
            self.history_listbox.insert(tk.END, f"[{time_str}]  ->  {species}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ProgForAiApp(root)
    root.mainloop()
