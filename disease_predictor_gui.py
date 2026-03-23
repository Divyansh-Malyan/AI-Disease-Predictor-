import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import pandas as pd
import numpy as np

# ---------- CONFIG ----------
MODEL_PATH = r"C:\Projects Web\AI_Disease_Prediction\disease_rf_model.joblib"
TRAIN_PATH = r"C:\Projects Web\AI_Disease_Prediction\Training.csv"
# ----------------------------

# Load model and metadata
payload = joblib.load(MODEL_PATH)
model = payload["model"]

# Load training CSV to get symptom columns
df_train = pd.read_csv(TRAIN_PATH)
label_col = "prognosis"
symptom_cols = [c for c in df_train.columns if c != label_col]

# ---------- GUI ----------
root = tk.Tk()
root.title("AI Disease Predictor (Random Forest)")
root.geometry("1100x700")
root.configure(bg="#f5f6fa")

# ---------- Title ----------
title_label = tk.Label(
    root,
    text="AI Disease Predictor",
    font=("Helvetica", 20, "bold"),
    bg="#f5f6fa",
    fg="#1e3799",
)
title_label.pack(pady=10)

# ---------- Main Frames (Left: symptoms / Right: selected list) ----------
main_frame = tk.Frame(root, bg="#f5f6fa")
main_frame.pack(fill="both", expand=True, padx=20, pady=10)

left_frame = tk.Frame(main_frame, bg="#ffffff", bd=2, relief="groove")
left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

right_frame = tk.Frame(main_frame, bg="#ffffff", bd=2, relief="groove")
right_frame.pack(side="right", fill="both", expand=False, ipadx=20)

# ---------- Search Bar ----------
search_frame = tk.Frame(left_frame, bg="#ffffff")
search_frame.pack(pady=8, padx=8, anchor="w")

tk.Label(search_frame, text="Search symptom:", bg="#ffffff", fg="#2f3640").pack(side="left")
search_var = tk.StringVar()
search_entry = ttk.Entry(search_frame, textvariable=search_var, width=35)
search_entry.pack(side="left", padx=6)

# ---------- Scrollable Symptom List ----------
canvas = tk.Canvas(left_frame, bg="#ffffff", highlightthickness=0)
scrollbar = ttk.Scrollbar(left_frame, orient="vertical", command=canvas.yview)
scrollable_frame = tk.Frame(canvas, bg="#ffffff")

scrollable_frame.bind(
    "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)
canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# ---------- Variables & checkboxes ----------
var_dict = {}

def update_selected_list():
    """Show selected symptoms live in the right panel."""
    selected = [sym for sym, var in var_dict.items() if var.get() == 1]
    list_box.config(state="normal")
    list_box.delete(1.0, "end")
    if selected:
        list_box.insert("end", "\n".join(selected))
    else:
        list_box.insert("end", "— No symptoms selected —")
    list_box.config(state="disabled")

def create_checkboxes(filtered):
    for widget in scrollable_frame.winfo_children():
        widget.destroy()
    for col in filtered:
        var = var_dict.get(col, tk.IntVar())
        cb = tk.Checkbutton(
            scrollable_frame,
            text=col,
            variable=var,
            bg="#ffffff",
            fg="#2f3640",
            selectcolor="#dcdde1",
            font=("Helvetica", 10),
            anchor="w",
            padx=10,
            command=update_selected_list,
        )
        cb.pack(fill="x", pady=1, anchor="w")
        var_dict[col] = var

create_checkboxes(symptom_cols)

# ---------- Search Filtering ----------
def on_search(*args):
    query = search_var.get().strip().lower()
    filtered = [s for s in symptom_cols if query in s.lower()] if query else symptom_cols
    create_checkboxes(filtered)

search_var.trace_add("write", on_search)

# ---------- Buttons ----------
btn_frame = tk.Frame(left_frame, bg="#ffffff")
btn_frame.pack(pady=8)

def select_all():
    for v in var_dict.values():
        v.set(1)
    update_selected_list()

def deselect_all():
    for v in var_dict.values():
        v.set(0)
    update_selected_list()

ttk.Button(btn_frame, text="Select All", command=select_all).pack(side="left", padx=8)
ttk.Button(btn_frame, text="Deselect All", command=deselect_all).pack(side="left", padx=8)

# ---------- Prediction ----------
def predict_disease():
    input_data = np.zeros(len(symptom_cols))
    for i, col in enumerate(symptom_cols):
        if var_dict.get(col, tk.IntVar()).get() == 1:
            input_data[i] = 1
    X_input = pd.DataFrame([input_data], columns=symptom_cols)

    selected_count = int(sum(input_data))
    if selected_count < 2:
        messagebox.showinfo("Select More", "Please select at least 2 symptoms.")
        return

    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_input)[0]
            classes = model.classes_
            top3_idx = np.argsort(-proba)[:3]
            result_text = "\n".join(
                [f"{classes[i]}  —  {proba[i]*100:.2f}%" for i in top3_idx]
            )
        else:
            pred = model.predict(X_input)[0]
            result_text = f"{pred}"
    except Exception as e:
        messagebox.showerror("Error", f"Prediction failed:\n{e}")
        return

    result_box.config(state="normal")
    result_box.delete(1.0, "end")
    result_box.insert("end", f"Top 3 Predicted Diseases:\n\n{result_text}")
    result_box.config(state="disabled")

predict_btn = ttk.Button(root, text="Predict Disease", command=predict_disease)
predict_btn.pack(pady=10)

# ---------- Results ----------
result_box = tk.Text(root, height=6, width=80, bg="#ffffff", fg="#1e3799", font=("Consolas", 12))
result_box.pack(pady=(5, 10))
result_box.insert("end", "Select symptoms and click 'Predict Disease'")
result_box.config(state="disabled")

# ---------- Right Panel ----------
tk.Label(
    right_frame,
    text="Selected Symptoms",
    bg="#ffffff",
    fg="#1e3799",
    font=("Helvetica", 14, "bold"),
).pack(pady=10)

list_box = tk.Text(right_frame, height=25, width=30, bg="#ffffff", fg="#2f3640", font=("Helvetica", 10))
list_box.pack(padx=10, pady=10)
list_box.insert("end", "— No symptoms selected —")
list_box.config(state="disabled")

root.mainloop()

# Run using command:- [python disease_predictor_gui.py]