# ============================================================
# ML Assignment 2 - Streamlit Web Application
# Adult Census Income Prediction Dashboard
# Features: CSV Upload, Model Selection, Metrics Display, Confusion Matrix
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

# ==================== Page Configuration ====================
st.set_page_config(
    page_title="ML Classification Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== Custom CSS Styling ====================
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: 700;
    color: #1F4E79;
    text-align: center;
    margin-bottom: 0.2rem;
}
.sub-header {
    font-size: 1.1rem;
    color: #555;
    text-align: center;
    margin-bottom: 1.5rem;
}
.section-header {
    color: #1F4E79;
    border-bottom: 2px solid #1F4E79;
    padding-bottom: 5px;
}
div[data-testid="stMetricValue"] {
    font-size: 1.3rem;
    font-weight: 700;
    color: #1F4E79;
}
.footer-text {
    text-align: center;
    color: #888;
    font-size: 0.85rem;
    padding: 20px 0;
}
</style>
""", unsafe_allow_html=True)

# ================= Helper Functions =================

@st.cache_data
def load_results():
    """Load pre-computed model evaluation results."""
    with open('model/results.json', 'r') as f:
        return json.load(f)

@st.cache_resource
def load_model(model_name):
    """Load a trained model from its pickle file."""
    model_filename = model_name.lower().replace(' ', '_').replace('-', '_')
    with open(f'model/{model_filename}.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_resource
def load_preprocessing():
    """Load all saved preprocessing objects."""
    objects = {}
    for name in ['scaler', 'label_encoders', 'target_encoder',
                 'feature_names', 'cat_cols', 'num_cols']:
        with open(f'model/{name}.pkl', 'rb') as f:
            objects[name] = pickle.load(f)
    return objects

def plot_confusion_matrix(cm, class_labels, title="Confusion Matrix"):
    """Create a styled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=ax,
        xticklabels=class_labels,
        yticklabels=class_labels,
        linewidths=0.5, linecolor='white',
        annot_kws={"size": 14, "weight": "bold"}
    )
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    return fig

def plot_metrics_comparison(results):
    """Create a bar chart comparing all models across all metrics."""
    models_list = list(results.keys())
    metrics = ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']
    short_names = ['LR', 'DT', 'KNN', 'NB', 'RF', 'XGB']
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B', '#44BBA4']

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    for idx, metric in enumerate(metrics):
        ax = axes[idx // 3][idx % 3]
        values = [results[model][metric] for model in models_list]
        bars = ax.bar(short_names, values, color=colors, edgecolor='white', linewidth=0.8)

        # Add value labels on top of each bar
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.008,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold'
            )

        ax.set_title(metric, fontsize=13, fontweight='bold')
        ax.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 1.0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


def plot_radar_chart(results, selected_model):
    """Create a radar chart for the selected model's metrics."""
    metrics = ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']
    values = [results[selected_model][i] for i in metrics]

    # Close the polygon
    values += values[:1]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    ax.fill(angles, values, color='#2E86AB', alpha=0.25)
    ax.plot(angles, values, color='#2E86AB', linewidth=2, marker='o', markersize=6)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.set_title(f'{selected_model}', fontsize=13, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

# ===================== Load Data =====================
try:
    results = load_results()
    preprocessing = load_preprocessing()
    model_names = list(results.keys())
    class_labels = list(preprocessing['target_encoder'].classes_)
except Exception as e:
    st.error(f'⚠️ Error loading model data: {e}')
    st.info("Please ensure you have run 'model/model_training.py' first to generate the model files.")
    st.stop()


# =================== Header ===================
st.markdown('<p class="main-header">⚪ ML Classification Model Dashboard</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Adult Census Income Prediction &nbsp;|&nbsp; '
    'Binary Classification &nbsp;|&nbsp; 6 ML Models Compared</p>',
    unsafe_allow_html=True
)

# =================== Student Information ===================
st.markdown(
    '<div style="background-color: #f0f2f6; padding: 15px; border-radius: 8px; margin-bottom: 20px;">'
    '<p style="margin: 0; font-weight: bold; color: #1F4E79;">Student Information</p>'
    '<p style="margin: 5px 0 0 0; color: #555;">'
    'Name: <strong>Vaman Gaonkar</strong>&nbsp;&nbsp;&nbsp; BITS ID: <strong>2025AA05907</strong><br>'
    'Email: <strong>2025aa05907@wilp.bits-pilani.ac.in</strong>'
    '</p>'
    '</div>',
    unsafe_allow_html=True
)


# ================= Sidebar =================
st.sidebar.title("🧭 Dashboard Controls")

# --- Model Selection Dropdown (1 mark) ---
st.sidebar.markdown("### 🔍 Model Selection")
selected_model = st.sidebar.selectbox(
    "Choose a classification model:",
    model_names,
    index=0,
    help="Select one of the 6 trained ML models to view detailed results."
)

st.sidebar.markdown("---")

# --- CSV Upload (1 mark) ---
st.sidebar.markdown("### 📥 Upload Test Data (CSV)")
st.sidebar.caption("Upload preprocessed test data to get live predictions. \
Use `data/test_data.csv` from the repository as a sample.")
uploaded_file = st.sidebar.file_uploader(
    "Choose a CSV file.",
    type=["csv"],
    help="Upload a CSV with feature columns and an optional 'target' column."
)

st.sidebar.markdown("---")

# --- Dataset Info ---
st.sidebar.markdown("### 🧾 Dataset Info")
st.sidebar.markdown("""
| Property | Value |
|---|---|
|**Name**| Adult Census Income |
|**Source**| UCI / OpenML |
|**Task**| Binary Classification |
|**Features**| 14 |
|**Instances**| 48,842 |
|**Target**| Income >50K |
""")

st.sidebar.markdown("---")
st.sidebar.caption("ML Assignment 2 • BITS Pilani")

# ================= Create Tabs =================
tab1, tab2, tab3 = st.tabs(["📊 Model Comparison", "🔍 Model Details", "🔮 Predictions"])

# ================= TAB 1: Model Comparison =================
with tab1:
    st.markdown("<h2 class='section-header'> All Models - Comparison</h2>", unsafe_allow_html=True)
    st.markdown("Side-by-side comparison of all 6 classification models trained on the Adult Census Income dataset.")
    st.markdown("")

    # --- Evaluation Metrics Display (1 mark) ---
    # Build comparison DataFrame
    comparison_data = []
    for name in model_names:
        m = results[name]
        comparison_data.append({
            'Model': name,
            'Accuracy': m['Accuracy'],
            'AUC': m['AUC'],
            'Precision': m['Precision'],
            'Recall': m['Recall'],
            'F1 Score': m['F1'],
            'MCC': m['MCC']
        })

    comparison_df = pd.DataFrame(comparison_data)

    # Display table with best values highlighted
    st.dataframe(
        comparison_df.style
        .highlight_max(
            axis=0,
            subset=['Accuracy', 'AUC', 'Precision', 'Recall', 'F1 Score', 'MCC'],
            color='#90EE90'
        )
        .format({
            'Accuracy': '{:.4f}',
            'AUC': '{:.4f}',
            'Precision': '{:.4f}',
            'Recall': '{:.4f}',
            'F1 Score': '{:.4f}',
            'MCC': '{:.4f}'
        }),
        use_container_width=True,
        hide_index=True
    )
    # Best model callout
    best_by_acc = max(results, key=lambda x: results[x]['Accuracy'])
    best_by_auc = max(results, key=lambda x: results[x]['AUC'])
    best_by_mcc = max(results, key=lambda x: results[x]['MCC'])

    col_best1, col_best2, col_best3 = st.columns(3)
    col_best1.success(f"🏆 **Best Accuracy:** {best_by_acc} ({results[best_by_acc]['Accuracy']:.4f})")
    col_best2.success(f"🏆 **Best AUC:** {best_by_auc} ({results[best_by_auc]['AUC']:.4f})")
    col_best3.success(f"🏆 **Best MCC:** {best_by_mcc} ({results[best_by_mcc]['MCC']:.4f})")

    # Visual comparison bar charts
    st.markdown('---')
    st.subheader("📊 Visual Comparison")
    fig_comparison = plot_metrics_comparison(results)
    st.pyplot(fig_comparison)

# ================= TAB 2: Individual Model Details =================

with tab2:
    st.markdown(
        f"<h2 class='section-header'> {selected_model} - Detailed Analysis</h2>",
        unsafe_allow_html=True
    )

    m = results[selected_model]

    # --- Metrics Cards ---
    st.subheader("📊 Evaluation Metrics")
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Accuracy", f"{m['Accuracy']:1.4f}")
    col2.metric("AUC Score", f"{m['AUC']:1.4f}")
    col3.metric("Precision", f"{m['Precision']:1.4f}")
    col4.metric("Recall", f"{m['Recall']:1.4f}")
    col5.metric("F1 Score", f"{m['F1']:1.4f}")
    col6.metric("MCC Score", f"{m['MCC']:1.4f}")

    st.markdown("---")

    # --- Confusion Matrix & Classification Report (1 mark) ---
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("🔍 Confusion Matrix")
        cm = np.array(m["confusion_matrix"])
        fig_cm = plot_confusion_matrix(cm, class_labels, f"Confusion Matrix - {selected_model}")
        st.pyplot(fig_cm)

    with col_right:
        st.subheader("📄 Classification Report")
        report = m["classification_report"]
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(
            report_df.style.format(precision=4),
            use_container_width=True,
            height=250
        )

    st.markdown("---")

    # --- Radar Chart ---
col_radar, col_desc = st.columns([1, 1])

with col_radar:
    st.subheader("⚙️ Metrics Radar Chart")
    fig_radar = plot_radar_chart(results, selected_model)
    st.pyplot(fig_radar)

with col_desc:
    st.subheader("📄 Model Description")

    descriptions = {
        'Logistic Regression': """
        "Logistic Regression" is a linear classifier that models the probability of a binary outcome
        using the logistic (sigmoid) function. It finds the optimal linear decision boundary separating
        the two income classes.

        **Key characteristics:**
        - Fast training and prediction
        - Highly interpretable (feature coefficients)
        - Works well when classes are linearly separable
        - Regularization prevents overfitting
        """,

        'Decision Tree': """
        "Decision Tree Classifier" builds a tree-like model of decisions by recursively splitting
        data based on the most informative features (Gini impurity / information gain).

        **Key characteristics:**
        - Captures non-linear relationships
        - Easy to visualize and interpret
        - max_depth=10 controls overfitting
        - Feature importance is naturally computed
        """,

        'K-Nearest Neighbors': """
        "K-Nearest Neighbors (KNN)" classifies instances based on the majority vote of their k
        closest neighbors in the feature space (k=7 used here).

        **Key characteristics:**
        - Instance-based (lazy) learning - no explicit model
        - Sensitive to feature scaling (StandardScaler applied)
        - Performance depends on choice of k and distance metric
        - Computationally expensive at prediction time
        """,

                'Naive Bayes': """
        **"Gaussian Naive Bayes"** is a probabilistic classifier based on Bayes' theorem that assumes feature independence and Gaussian-distributed features.

        **Key characteristics:**
        - Extremely fast training and prediction
        - Works well with limited data
        - Strong independence assumption (often violated)
        - Good baseline for comparison
        """,

        'Random Forest': """
        **"Random Forest"** is an ensemble of decision trees trained using bagging (bootstrap aggregating) with random feature subsets at each split.

        **Key characteristics:**
        - Reduces overfitting compared to single trees
        - Handles mixed feature types well
        - Provides feature importance rankings
        - Robust to noise and outliers
        """,

        'XGBoost': """
        **"XGBoost (Extreme Gradient Boosting)"** is an advanced ensemble method that builds trees sequentially - each new tree corrects the errors of previous trees.

        **Key characteristics:**
        - State-of-the-art performance on tabular data
        - Built-in L1/L2 regularization
        - Handles class imbalance effectively
        - Learning rate controls contribution of each tree
        """
                  }

    st.markdown(descriptions.get(selected_model, "No description available."))

# ---------------- TAB 3: Upload & Predict ----------------
with tab3:
    st.markdown(
        "<h2 class='section-header'> Upload Test Data & Get Predictions</h2>",
        unsafe_allow_html=True
    )

    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! Shape: 🧾 {data.shape[0]} rows 📊 {data.shape[1]} columns")
            
            # Preview uploaded data
            st.markdown("### 📋 Data Preview (first 10 rows)")
            st.dataframe(data.head(10), use_container_width=True)

            # Check for target column
            has_target = 'target' in data.columns
            if has_target:
                X_upload = data.drop(columns=['target'])
                y_upload = data['target'].values
            else:
                X_upload = data.copy()
                y_upload = None

            # Validate feature count
            expected_features = len(preprocessing['feature_names'])
            if X_upload.shape[1] != expected_features:
                st.warning(f"⚠️ Expected {expected_features} features but got {X_upload.shape[1]}.")
                st.warning("Please ensure your CSV matches the training data format.")

            # Load selected model and make predictions
            st.subheader(f"🔮 Predictions using {selected_model}")
            model = load_model(selected_model)
            y_pred = model.predict(X_upload)

            # Get probabilities if available
            has_proba = hasattr(model, 'predict_proba')
            if has_proba:
                y_prob = model.predict_proba(X_upload)[:, 1]

            # Map predictions to class labels
            target_encoder = preprocessing['target_encoder']
            predicted_labels = target_encoder.inverse_transform(y_pred)

            # Build predictions DataFrame
            pred_display = pd.DataFrame({'Predicted Class': predicted_labels})
            if has_proba:
                pred_display['Probability (>50%)'] = np.round(y_prob, 4)

            col_pred, col_dist = st.columns([2, 1])

            with col_pred:
                st.dataframe(pred_display.head(20), use_container_width=True)
                st.caption(f"Showing first 20 of {len(pred_display)} predictions")

            with col_dist:
                st.markdown("**Prediction Distribution**")
                fig_pie, ax_pie = plt.subplots(figsize=(5, 4))
                pred_counts = pd.Series(predicted_labels).value_counts()
                ax_pie.pie(
                    pred_counts.values,
                    labels=pred_counts.index,
                    autopct="%.1f%%",
                    colors=['#2E86AB', '#F18F01'],
                    startangle=90,
                    textprops={'fontsize': 11}
                )
                ax_pie.set_title("Prediction Distribution", fontweight='bold')
                st.pyplot(fig_pie)

            # If true labels exist, compute and display evaluation metrics
            if has_target:
                st.markdown("## Evaluation Metrics on Uploaded Data")
                st.subheader("📊 Evaluation Metrics on Uploaded Data")

                acc = accuracy_score(y_upload, y_pred)
                auc = roc_auc_score(y_upload, y_prob) if has_proba else 0.0
                prec = precision_score(y_upload, y_pred, average='weighted')
                rec = recall_score(y_upload, y_pred, average='weighted')
                f1_val = f1_score(y_upload, y_pred, average='weighted')
                mcc_val = matthews_corrcoef(y_upload, y_pred)

                mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
                mc1.metric("Accuracy", f"{acc:.4f}")
                mc2.metric("AUC", f"{auc:.4f}")
                mc3.metric("Precision", f"{prec:.4f}")
                mc4.metric("Recall", f"{rec:.4f}")
                mc5.metric("F1 Score", f"{f1_val:.4f}")
                mc6.metric("MCC", f"{mcc_val:.4f}")

                # Confusion Matrix for uploaded data
                st.markdown("## Confusion Matrix for uploaded data")
                cm_col, cr_col = st.columns(2)

                with cm_col:
                    st.subheader("🔄 Confusion Matrix")
                    cm_upload = confusion_matrix(y_upload, y_pred)
                    fig_cm_upload = plot_confusion_matrix(
                        cm_upload, class_labels,
                        f"Confusion Matrix - {selected_model}"
                    )
                    st.pyplot(fig_cm_upload)

                with cr_col:
                    st.subheader("📋 Classification Report")
                    report_upload = classification_report(
                        y_upload, y_pred,
                        target_names=class_labels,
                        output_dict=True
                    )

                    report_upload_df = pd.DataFrame(report_upload).transpose()
                    st.dataframe(
                        report_upload_df.style.format(precision=4),
                        use_container_width=True
                    )

            # Download predictions as CSV
            st.markdown("""---""")
            download_df = X_upload.copy()
            download_df['Predicted_Class'] = predicted_labels
            if has_proba:
                download_df['Probability'] = np.round(y_prob, 4)

            csv_download = download_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇️ Download Predictions as CSV",
                data=csv_download,
                file_name="predictions.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"❌ Error processing file: {e}")
            st.info(
                "Please ensure your CSV has the correct format. "
                "Use `data/test_data.csv` from the repository as a reference."
            )

    else:
        st.info("✅ Upload a CSV file from the 'sidebar' to make predictions with the selected model.")

    # 📋 How to Use
    st.markdown("""
    ## 📋 How to Use
    1. Select a **model** from the sidebar dropdown
    2. Upload a **CSV file** using the sidebar uploader
    3. View **predictions**, **metrics**, and **confusion matrix**
    """)

    # 📄 CSV Format
    st.markdown("""
    ### 📄 CSV Format
    The CSV should contain **preprocessed numeric features** matching the training data.  
    Optionally include a **target** column (0/1) to see evaluation metrics.  
    A sample test file is available at `data/test_data.csv` in the repository.
    """)

    # 📑 Expected Feature Columns
    st.markdown("### 📑 Expected Feature Columns:")
    st.code(", ".join(preprocessing['feature_names']), language=None)

# =================== Footer ===================
st.markdown("---")
st.markdown(
    '<p class="footer-text">'
    'Student Information: Vaman Gaonkar | 2025AA05907 | 2025aa05907@wilp.bits-pilani.ac.in'
    '</p>',
    unsafe_allow_html=True
)






    




