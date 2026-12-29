import os
import json
from datetime import datetime
import tkinter as tk
from tkinter import messagebox
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

DATASET_FILE = "flowers_dataset.csv"
HISTORY_FILE = "prediction_history.json"
APP_TITLE = "ProgForAi — Flower Classification"
FEATURE_COLUMNS = ["Petal_Size", "Sepal_Width", "Stem_Length", "Leaf_Width"]
FEATURE_LABELS = {
    "Petal_Size": "Petal Size (cm)",
    "Sepal_Width": "Sepal Width (cm)",
    "Stem_Length": "Stem Length (cm)",
    "Leaf_Width": "Leaf Width (cm)",
}


class FlowerClassifier:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.model = None
        self.scaler = StandardScaler()
        self.flower_names = []

    def train(self):
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Dataset file '{self.csv_path}' not found in the project folder.")
        df = pd.read_csv(self.csv_path)
        self.flower_names = sorted(df["Flower_Type"].unique().tolist())
        X_scaled = self.scaler.fit_transform(df[FEATURE_COLUMNS])
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_scaled, df["Flower_Type"])

    def predict(self, measurements):
        if self.model is None:
            raise RuntimeError("Model is not trained yet.")
        input_df = pd.DataFrame([measurements], columns=FEATURE_COLUMNS)
        return str(self.model.predict(self.scaler.transform(input_df))[0])


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_history(history_list):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as file:
            json.dump(history_list, file, indent=4)
    except OSError as error:
        print(f"Could not save history: {error}")


class ProgForAiApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("540x760")
        self.root.configure(bg="#1e1e2f")

        self.classifier = FlowerClassifier(DATASET_FILE)
        try:
            self.classifier.train()
        except Exception as error:
            messagebox.showerror("Startup Error", str(error))
            self.root.destroy()
            return

        self.history = load_history()
        self.inputs = {}
        self._build_ui()
        self._refresh_history_box()

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#2d2d44", height=90)
        header.pack(fill="x")
        tk.Label(header, text="ProgForAi", font=("Helvetica", 22, "bold"), bg="#2d2d44", fg="#a5a5ff").pack(pady=(15, 2))
        tk.Label(header, text="Flower Classification using Machine Learning", font=("Helvetica", 11), bg="#2d2d44", fg="#cccccc").pack(pady=(0, 15))

        main = tk.Frame(self.root, bg="#1e1e2f")
        main.pack(expand=True, fill="both", padx=35, pady=15)
        tk.Label(main, text="Enter Flower Measurements", font=("Helvetica", 12, "bold"), bg="#1e1e2f", fg="#8888aa").pack(pady=(0, 10))

        for col in FEATURE_COLUMNS:
            tk.Label(main, text=FEATURE_LABELS[col], font=("Helvetica", 10, "bold"), bg="#1e1e2f", fg="#ffffff").pack(anchor="w", pady=(6, 2))
            entry = tk.Entry(main, font=("Helvetica", 11), bg="#2d2d44", fg="white", insertbackground="white", bd=0, highlightthickness=1)
            entry.config(highlightbackground="#444466", highlightcolor="#a5a5ff")
            entry.pack(fill="x", ipady=6, pady=(0, 6))
            self.inputs[col] = entry

        btns = tk.Frame(main, bg="#1e1e2f")
        btns.pack(fill="x", pady=15)
        tk.Button(btns, text="PREDICT SPECIES", command=self.predict_flower, bg="#6c5ce7", fg="white", font=("Helvetica", 11, "bold"), activebackground="#5849be", activeforeground="white", cursor="hand2", bd=0, pady=10).pack(side="left", expand=True, fill="x", padx=(0, 8))
        tk.Button(btns, text="CLEAR", command=self.clear_inputs, bg="#3b3b58", fg="white", font=("Helvetica", 11, "bold"), activebackground="#4c4c70", activeforeground="white", cursor="hand2", bd=0, pady=10, width=10).pack(side="right")

        self.result_card = tk.Frame(main, bg="#2d2d44", padx=15, pady=12)
        self.result_card.pack(fill="x", pady=(0, 15))
        self.result_label = tk.Label(self.result_card, text="Ready for Analysis", font=("Helvetica", 13, "bold"), bg="#2d2d44", fg="#8888aa")
        self.result_label.pack()

        tk.Label(main, text="Recent Prediction History (Saved in JSON)", font=("Helvetica", 10, "bold"), bg="#1e1e2f", fg="#8888aa").pack(anchor="w", pady=(5, 4))
        self.history_listbox = tk.Listbox(main, height=5, bg="#2d2d44", fg="#dcdcdc", font=("Helvetica", 9), bd=0, highlightthickness=1, highlightbackground="#444466", selectbackground="#6c5ce7")
        self.history_listbox.pack(fill="x")

        footer = tk.Frame(self.root, bg="#1e1e2f", pady=10)
        footer.pack(fill="x")
        tk.Label(footer, text="Supported Species: " + " | ".join(self.classifier.flower_names), font=("Helvetica", 8), bg="#1e1e2f", fg="#666688", wraplength=480).pack()

    def predict_flower(self):
        try:
            values = []
            for col in FEATURE_COLUMNS:
                raw = self.inputs[col].get().strip()
                if not raw:
                    raise ValueError("All measurement fields are required.")
                val = float(raw)
                if val <= 0:
                    raise ValueError("Measurements must be positive numbers.")
                values.append(val)

            prediction = self.classifier.predict(values)
            self.result_label.config(text=f"Predicted Species: {prediction}", fg="#00ff88")
            self.result_card.config(highlightthickness=2, highlightbackground="#00ff88")

            self.history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "measurements": dict(zip(FEATURE_COLUMNS, values)),
                "predicted_species": prediction,
            })
            save_history(self.history)
            self._refresh_history_box()
            messagebox.showinfo("Prediction Result", f"Predicted Flower: {prediction}")
        except ValueError as error:
            messagebox.showerror("Input Error", str(error))
        except Exception as error:
            messagebox.showerror("Error", f"An error occurred: {error}")

    def clear_inputs(self):
        for col in FEATURE_COLUMNS:
            self.inputs[col].delete(0, tk.END)
        self.result_label.config(text="Ready for Analysis", fg="#8888aa")
        self.result_card.config(highlightthickness=0)

    def _refresh_history_box(self):
        self.history_listbox.delete(0, tk.END)
        for item in self.history[-10:][::-1]:
            self.history_listbox.insert(tk.END, f"[{item.get('timestamp', '')}]  ->  {item.get('predicted_species', 'Unknown')}")


if __name__ == "__main__":
    root = tk.Tk()
    ProgForAiApp(root)
    root.mainloop()
