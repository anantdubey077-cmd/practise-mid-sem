# ============================================================
# COMP 4980 - Midterm
# Universal Classification Pipeline Version
# - Replace dataset file and run again
# - Trains multiple classification models
# - Saves graphs
# - Saves a final PDF report
#
# Install once:
# pip install pandas matplotlib scikit-learn reportlab
#
# Run:
# python main.py
# ============================================================

import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
)

# ============================================================
# USER SETTINGS
# Change only these if needed
# ============================================================
DATASET_FILE = "gender_submission.csv"     # replace with your dataset filename
TARGET_COLUMN = "Survived"               # None = use last column as target
TEST_SIZE = 0.2
RANDOM_STATE = 42
RESULTS_FOLDER = "results"

# ============================================================
# THIS BLOCK IS FOR: Creating results folder
# ============================================================
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def safe_text(value):
    """Convert any value to safe string for PDF/reporting."""
    return str(value)

def get_dataset_title(file_path):
    """Generate a readable title from dataset filename."""
    return Path(file_path).stem.replace("_", " ").title()

def choose_target_column(dataframe, target_name=None):
    """Choose target column safely."""
    if target_name is not None:
        if target_name not in dataframe.columns:
            raise ValueError(
                f"Target column '{target_name}' was not found in dataset.\n"
                f"Available columns: {list(dataframe.columns)}"
            )
        return target_name
    return dataframe.columns[-1]

def convert_target_if_needed(y_series):
    """
    Make target classification-friendly.
    If target is object/category -> encode it.
    If target is numeric, keep it as is.
    Returns transformed y, target encoder, and class labels for reporting.
    """
    target_encoder = None

    if y_series.dtype == "object" or str(y_series.dtype).startswith("category"):
        target_encoder = LabelEncoder()
        y_encoded = pd.Series(target_encoder.fit_transform(y_series), index=y_series.index)
        class_labels = list(target_encoder.classes_)
    else:
        y_encoded = y_series.copy()
        class_labels = sorted(list(pd.Series(y_encoded).unique()))

    return y_encoded, target_encoder, class_labels

def build_sample_input(X_reference):
    """
    Build a generic sample row from an existing feature row.
    This avoids hardcoding bank-specific columns.
    """
    sample_input = X_reference.iloc[[0]].copy()
    return sample_input

def prediction_to_label(prediction_value, target_encoder):
    """Convert predicted class back to original label if encoded."""
    if target_encoder is not None:
        return target_encoder.inverse_transform([prediction_value])[0]
    return prediction_value

def cm_to_text(cm):
    """Convert confusion matrix to generic text."""
    return str(cm)

# ============================================================
# THIS BLOCK IS FOR: Loading dataset
# ============================================================
if not os.path.exists(DATASET_FILE):
    raise FileNotFoundError(
        f"Dataset file '{DATASET_FILE}' was not found in this folder."
    )

data = pd.read_csv(DATASET_FILE)

if "Unnamed: 0" in data.columns:
    data = data.drop("Unnamed: 0", axis=1)

dataset_name = get_dataset_title(DATASET_FILE)

print("\n============================================================")
print("DATASET LOADED")
print("============================================================")
print(data.head())
print("\nDataset shape:", data.shape)
print("Columns:", list(data.columns))

# ============================================================
# THIS BLOCK IS FOR: Choosing target column
# ============================================================
target_column = choose_target_column(data, TARGET_COLUMN)

print("\n============================================================")
print("TARGET COLUMN SELECTED")
print("============================================================")
print("Target Column:", target_column)

# ============================================================
# THIS BLOCK IS FOR: Checking and handling missing values
# ============================================================
print("\n============================================================")
print("MISSING VALUES")
print("============================================================")
missing_before = data.isnull().sum()
print(missing_before)

rows_before_dropna = len(data)
data = data.dropna()
rows_after_dropna = len(data)
rows_removed = rows_before_dropna - rows_after_dropna

print("\nRows before dropna():", rows_before_dropna)
print("Rows after dropna():", rows_after_dropna)
print("Rows removed:", rows_removed)

# ============================================================
# THIS BLOCK IS FOR: Splitting dataset into X and y
# ============================================================
X = data.drop(target_column, axis=1).copy()
y_raw = data[target_column].copy()

# ============================================================
# THIS BLOCK IS FOR: Encoding feature columns
# ============================================================
label_encoders = {}

for column in X.columns:
    if X[column].dtype == "object" or str(X[column].dtype).startswith("category"):
        le = LabelEncoder()
        X[column] = le.fit_transform(X[column].astype(str))
        label_encoders[column] = le

# ============================================================
# THIS BLOCK IS FOR: Encoding target if needed
# ============================================================
y, target_encoder, class_labels = convert_target_if_needed(y_raw)

print("\n============================================================")
print("ENCODING COMPLETED")
print("============================================================")
print(X.head())
print("\nTarget unique classes:", pd.Series(y).nunique())
print("Class labels:", class_labels)

if pd.Series(y).nunique() < 2:
    raise ValueError("Target column must contain at least 2 classes for classification.")

# ============================================================
# THIS BLOCK IS FOR: Train-test split
# ============================================================
y_value_counts = pd.Series(y).value_counts()
can_stratify = y_value_counts.min() >= 2

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y if can_stratify else None
)

print("\n============================================================")
print("TRAIN-TEST SPLIT COMPLETED")
print("============================================================")
print("Training Size:", X_train.shape)
print("Testing Size:", X_test.shape)
print("Stratified Split Used:", can_stratify)

# ============================================================
# THIS BLOCK IS FOR: Feature importance analysis
# ============================================================
rf_feature_model = RandomForestClassifier(random_state=RANDOM_STATE)
rf_feature_model.fit(X_train, y_train)

feature_importance = pd.Series(
    rf_feature_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\n============================================================")
print("FEATURE IMPORTANCE")
print("============================================================")
print(feature_importance)

plt.figure(figsize=(10, 6))
feature_importance.plot(kind="bar")
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_FOLDER, "feature_importance.png"), dpi=200)
plt.close()

# ============================================================
# THIS BLOCK IS FOR: Model 1 - Logistic Regression with scaling
# ============================================================
log_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=3000))
])

log_params = {
    "model__C": [0.1, 1, 10]
}

log_grid = GridSearchCV(
    log_pipeline,
    param_grid=log_params,
    cv=5,
    scoring="accuracy"
)
log_grid.fit(X_train, y_train)
log_model = log_grid.best_estimator_

# ============================================================
# THIS BLOCK IS FOR: Model 2 - Random Forest
# ============================================================
rf_params = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    param_grid=rf_params,
    cv=5,
    scoring="accuracy"
)
rf_grid.fit(X_train, y_train)
rf_model = rf_grid.best_estimator_

# ============================================================
# THIS BLOCK IS FOR: Model 3 - Gradient Boosting
# ============================================================
gb_params = {
    "n_estimators": [100, 200],
    "learning_rate": [0.05, 0.1],
    "max_depth": [3]
}

gb_grid = GridSearchCV(
    GradientBoostingClassifier(random_state=RANDOM_STATE),
    param_grid=gb_params,
    cv=5,
    scoring="accuracy"
)
gb_grid.fit(X_train, y_train)
gb_model = gb_grid.best_estimator_

# ============================================================
# THIS BLOCK IS FOR: Model 4 - Support Vector Machine (SVM)
# ============================================================
svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC())
])

svm_params = {
    "model__C": [0.1, 1, 10],
    "model__kernel": ["linear", "rbf"]
}

svm_grid = GridSearchCV(
    svm_pipeline,
    param_grid=svm_params,
    cv=5,
    scoring="accuracy"
)
svm_grid.fit(X_train, y_train)
svm_model = svm_grid.best_estimator_

# ============================================================
# THIS BLOCK IS FOR: Evaluating models and saving confusion matrices
# ============================================================
def evaluate_model(model, model_name, image_filename):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\n============================================================")
    print(f"{model_name.upper()} RESULTS")
    print("============================================================")
    print("Accuracy:", round(acc, 4))
    print("Confusion Matrix:\n", cm)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_FOLDER, image_filename), dpi=200)
    plt.close()

    return {
        "name": model_name,
        "accuracy": round(acc, 4),
        "confusion_matrix": cm.tolist()
    }

log_results = evaluate_model(
    log_model, "Logistic Regression", "logistic_confusion_matrix.png"
)

rf_results = evaluate_model(
    rf_model, "Random Forest", "rf_confusion_matrix.png"
)

gb_results = evaluate_model(
    gb_model, "Gradient Boosting", "gb_confusion_matrix.png"
)

svm_results = evaluate_model(
    svm_model, "SVM", "svm_confusion_matrix.png"
)

# ============================================================
# THIS BLOCK IS FOR: Choosing best model
# ============================================================
all_results = [log_results, rf_results, gb_results, svm_results]
best_result = max(all_results, key=lambda x: x["accuracy"])
best_model_name = best_result["name"]

if best_model_name == "Logistic Regression":
    best_model = log_model
elif best_model_name == "Random Forest":
    best_model = rf_model
elif best_model_name == "Gradient Boosting":
    best_model = gb_model
else:
    best_model = svm_model

print("\n============================================================")
print("BEST MODEL")
print("============================================================")
print("Best Model:", best_model_name)
print("Best Accuracy:", best_result["accuracy"])

# ============================================================
# THIS BLOCK IS FOR: Creating a generic sample record
# ============================================================
sample_input = build_sample_input(X_test)

# ============================================================
# THIS BLOCK IS FOR: Predicting on the sample record
# ============================================================
prediction = best_model.predict(sample_input)[0]
prediction_label = prediction_to_label(prediction, target_encoder)

print("\n============================================================")
print("SAMPLE PREDICTION")
print("============================================================")
print("Prediction for sample record:", prediction_label)

# ============================================================
# THIS BLOCK IS FOR: Saving results summary as CSV
# ============================================================
summary_df = pd.DataFrame([
    ["Logistic Regression", log_results["accuracy"]],
    ["Random Forest", rf_results["accuracy"]],
    ["Gradient Boosting", gb_results["accuracy"]],
    ["SVM", svm_results["accuracy"]],
], columns=["Model", "Accuracy"])

summary_df.to_csv(os.path.join(RESULTS_FOLDER, "model_summary.csv"), index=False)

# ============================================================
# THIS BLOCK IS FOR: Building the final PDF report
# ============================================================
pdf_path = os.path.join(RESULTS_FOLDER, "COMP4980_Midterm_Report.pdf")
doc = SimpleDocTemplate(
    pdf_path,
    pagesize=letter,
    rightMargin=40,
    leftMargin=40,
    topMargin=40,
    bottomMargin=40
)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="MyTitle",
    parent=styles["Title"],
    fontSize=20,
    leading=24,
    textColor=colors.darkblue,
    spaceAfter=12
))
styles.add(ParagraphStyle(
    name="MyHeading",
    parent=styles["Heading2"],
    fontSize=13,
    leading=16,
    textColor=colors.darkblue,
    spaceBefore=10,
    spaceAfter=8
))
styles.add(ParagraphStyle(
    name="MyBody",
    parent=styles["BodyText"],
    fontSize=10,
    leading=14,
    spaceAfter=6
))

story = []

# Title
story.append(Paragraph("COMP 4980 - Midterm Report", styles["MyTitle"]))
story.append(Paragraph(f"{dataset_name} Classification Analysis", styles["MyHeading"]))
story.append(Spacer(1, 0.15 * inch))

# Section 1
story.append(Paragraph("1. Data Preprocessing", styles["MyHeading"]))
pre_text = f"""
The dataset was loaded using pandas from the file <b>{safe_text(DATASET_FILE)}</b>.
The target column used for classification was <b>{safe_text(target_column)}</b>.
Missing values were handled using the <b>dropna()</b> method to remove incomplete records.
Categorical input features were encoded using <b>LabelEncoder</b>, and numerical features were standardized where required in model pipelines.
The dataset was then split into training and testing sets using an <b>80:20</b> ratio.
"""
story.append(Paragraph(pre_text, styles["MyBody"]))

pre_table = Table([
    ["Item", "Value"],
    ["Dataset Shape After Cleaning", safe_text(data.shape)],
    ["Number of Input Features", safe_text(X.shape[1])],
    ["Target Column", safe_text(target_column)],
    ["Training Set Size", safe_text(X_train.shape)],
    ["Testing Set Size", safe_text(X_test.shape)],
    ["Rows Removed by dropna()", safe_text(rows_removed)]
], colWidths=[2.6 * inch, 3.4 * inch])

pre_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("PADDING", (0, 0), (-1, -1), 6),
]))
story.append(pre_table)
story.append(Spacer(1, 0.2 * inch))

# Section 2
story.append(Paragraph("2. Feature Selection / Engineering", styles["MyHeading"]))
top_features = ", ".join(feature_importance.head(5).index.tolist())

feat_text = f"""
Feature selection was examined using a <b>filter-based method</b> through Random Forest feature importance scores.
The most important features in this dataset were: <b>{safe_text(top_features)}</b>.
All available features were retained for model building so that full dataset information could be used.
"""
story.append(Paragraph(feat_text, styles["MyBody"]))
story.append(Image(os.path.join(RESULTS_FOLDER, "feature_importance.png"), width=6.2 * inch, height=3.6 * inch))
story.append(Spacer(1, 0.2 * inch))

# Section 3
story.append(Paragraph("3. Model Selection", styles["MyHeading"]))
model_text = """
Four classification models were trained and tuned using GridSearchCV with 5-fold cross-validation:
Logistic Regression, Random Forest, Gradient Boosting, and Support Vector Machine (SVM).
"""
story.append(Paragraph(model_text, styles["MyBody"]))

model_table = Table([
    ["Model", "Best Accuracy"],
    [log_results["name"], safe_text(log_results["accuracy"])],
    [rf_results["name"], safe_text(rf_results["accuracy"])],
    [gb_results["name"], safe_text(gb_results["accuracy"])],
    [svm_results["name"], safe_text(svm_results["accuracy"])]
], colWidths=[3.2 * inch, 2.8 * inch])

model_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("PADDING", (0, 0), (-1, -1), 6),
]))
story.append(model_table)
story.append(Spacer(1, 0.2 * inch))

# Page break before visuals
story.append(PageBreak())

# Section 4
story.append(Paragraph("4. Model Evaluation", styles["MyHeading"]))

for result, image_name in [
    (log_results, "logistic_confusion_matrix.png"),
    (rf_results, "rf_confusion_matrix.png"),
    (gb_results, "gb_confusion_matrix.png"),
    (svm_results, "svm_confusion_matrix.png")
]:
    story.append(Paragraph(result["name"], styles["MyHeading"]))
    eval_text = f"""
    Accuracy: {safe_text(result['accuracy'])}<br/>
    Confusion Matrix: {safe_text(cm_to_text(result['confusion_matrix']))}
    """
    story.append(Paragraph(eval_text, styles["MyBody"]))
    story.append(Image(os.path.join(RESULTS_FOLDER, image_name), width=4.7 * inch, height=4.0 * inch))
    story.append(Spacer(1, 0.15 * inch))

# Section 5
story.append(Paragraph("5. Model Deployment / Prediction", styles["MyHeading"]))
deploy_text = f"""
The best-performing model was <b>{safe_text(best_model_name)}</b> with an accuracy of <b>{safe_text(best_result['accuracy'])}</b>.
To keep the system compatible with different datasets, a generic sample record was automatically selected from the test set and passed to the best model for prediction.
The final predicted class for this sample record was: <b>{safe_text(prediction_label)}</b>.
"""
story.append(Paragraph(deploy_text, styles["MyBody"]))

sample_rows = [["Feature", "Sample Value"]]
for col in sample_input.columns:
    sample_rows.append([safe_text(col), safe_text(sample_input.iloc[0][col])])

sample_table = Table(sample_rows, colWidths=[2.6 * inch, 3.4 * inch])
sample_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("PADDING", (0, 0), (-1, -1), 6),
]))
story.append(sample_table)

doc.build(story)

print("\n============================================================")
print("ALL FILES SAVED SUCCESSFULLY")
print("============================================================")
print("PDF Report:", pdf_path)
print("Feature Graph:", os.path.join(RESULTS_FOLDER, "feature_importance.png"))
print("Logistic CM:", os.path.join(RESULTS_FOLDER, "logistic_confusion_matrix.png"))
print("RF CM:", os.path.join(RESULTS_FOLDER, "rf_confusion_matrix.png"))
print("GB CM:", os.path.join(RESULTS_FOLDER, "gb_confusion_matrix.png"))
print("SVM CM:", os.path.join(RESULTS_FOLDER, "svm_confusion_matrix.png"))
print("Model Summary CSV:", os.path.join(RESULTS_FOLDER, "model_summary.csv"))