# AI Disease Prediction 🧠🩺

## Overview

AI Disease Prediction is a Machine Learning project that predicts possible diseases based on selected symptoms.
The system uses a **Random Forest Classifier** trained on a symptom–disease dataset and provides the **top 3 predicted diseases with confidence scores** through a simple **Tkinter GUI**.

---

# Features

* Predicts diseases based on user-selected symptoms
* Displays **top 3 possible diseases**
* Shows **confidence probability for each prediction**
* Simple **Tkinter graphical interface**
* Symptom **search bar**
* **Select All / Deselect All** options
* Displays **currently selected symptoms**

---

# How It Works

## Dataset

* **Training.csv** → Used to train the model
* **Testing.csv** → Used to evaluate model accuracy

## Data Preprocessing

* Removed unnecessary columns
* Converted symptom data into **binary values (0 = absent, 1 = present)**

## Model Training

* Algorithm used: **Random Forest Classifier**
* Ensemble of decision trees
* Training split: **80% of dataset**

## Model Evaluation

* Tested using `Testing.csv`

**Training Accuracy:** 100%
**Testing Accuracy:** ~97.6%

## Model Saving

The trained model is saved using **joblib**:

```
disease_rf_model.joblib
```

---

# GUI Application

The project includes a **Tkinter GUI** that allows users to interact with the model easily.

### Features

* Symptom selection using checkboxes
* Search bar to find symptoms quickly
* Selected symptoms panel
* Predict button to generate results

### Output

After clicking **Predict**, the system shows:

* Top 3 predicted diseases
* Probability score for each disease

---

# Technologies Used

* **Python 3.12**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Joblib**
* **Tkinter**

---

# Project Structure

```
AI_DISEASE_PREDICTION
│
├── disease_predictor_gui.py
├── train_random_forest.py
├── evaluate_saved_model.py
├── disease_rf_model.joblib
├── Training.csv
├── Testing.csv
```

---

# Example Test Case

### Typhoid Symptoms Example

Use these exact symptom column names:

```
vomiting
fatigue
high_fever
nausea
loss_of_appetite
constipation
abdominal_pain
diarrhoea
toxic_look_(typhos)
```

Expected result:

```
Typhoid should appear as the top prediction
(confidence typically between 50–70%)
```

---

# Result

Training Accuracy → **100%**
Testing Accuracy → **97.6%**

The system successfully predicts diseases and works smoothly through a **clean, user-friendly GUI interface**.
