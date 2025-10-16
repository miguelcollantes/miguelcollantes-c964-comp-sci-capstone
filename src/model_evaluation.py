"""
model_evaluation.py:
includes precision, recall, f-1 score and error analysis for model assessment
"""

import pandas as pd
# precision, recall, f-1 score; error analysis
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt  # plot utils
import seaborn as sns  # high-level stat data visualizations; prettier info plots
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as mpatches


def evaluate_model(model, X_test, y_test, report_name):
    # ML model guess outcome on unseen data
    y_pred = model.predict(X_test)

    # display model metrics (model assessment)
    print(f"\nCLASSIFICATION REPORT: {report_name}\n")
    print(classification_report(y_test, y_pred))

    # auto detect class or label
    if "kdd" in report_name.lower():
        class_names = ["Normal", "Anomoly"]
    else:
        class_names = ["Legitimate", "Phishing"]

    # display confusion matrix as heatmap
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()


# bargraph
def barchart(test_train):
    # load data frame
    data_frame = pd.read_csv(f"data/saved_data/{test_train}_full.csv")

    # auto detect class or label
    label_column = "class" if "class" in data_frame.columns else "label"

    # name x axis
    if label_column == "label":
        label_map = {0.0: "Legitimate", 1.0: "Phishing"}
        order = ["Legitimate", "Phishing"]
        color_map = {"Legitimate": "#0033a0", "Phishing": "#d0342c"}
    elif label_column == "class":
        label_map = {0.0: "Normal", 1.0: "Anomoly"}
        order = ["Normal", "Anomoly"]
        color_map = {"Normal": "#0033a0", "Anomoly": "#d0342c"}
    else:
        label_map = {}
        order = []
        color_map = {}

    data_frame["label_readable"] = data_frame[label_column].map(label_map)

    colors = [color_map[label] for label in order]

    # bargraph
    plt.figure(figsize=(6, 4))
    sns.countplot(x="label_readable", hue="label_readable", data=data_frame,
                  order=order, palette=colors, legend=False)
    plt.title("Label Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


def three_dim_scatter(test_train):
    # load data frame
    data_frame = pd.read_csv(f"data/saved_data/{test_train}_full.csv")

    # auto detect class or label
    label_column = "class" if "class" in data_frame.columns else "label"

    # Define label map and palette
    if label_column == "label":
        label_map = {0.0: "Legitimate", 1.0: "Phishing"}
        order = ["Legitimate", "Phishing"]
        palette = {"Legitimate": "#0033a0", "Phishing": "#d0342c"}
    elif label_column == "class":
        label_map = {0.0: "Normal", 1.0: "Anomoly"}
        order = ["Normal", "Anomoly"]
        palette = {"Normal": "#0033a0", "Anomoly": "#d0342c"}
    else:
        label_map = {}
        order = []
        palette = {}

    data_frame["label_readable"] = data_frame[label_column].map(label_map)

    feature_columns = [col for col in data_frame.columns if col not in [
        label_column, 'label_readable', 'domain']]

    # Combine network + domain/ranking-related feature triplets
    feature_triplets = [
        # Network features
        # ("count", "srv_count", "dst_host_count"),
        # ("duration", "src_bytes", "dst_bytes"),
        ("serror_rate", "rerror_rate", "srv_serror_rate"),
        # ("num_compromised", "num_root", "num_file_creations"),
        # ("same_srv_rate", "diff_srv_rate", "srv_diff_host_rate"),
        # ("num_failed_logins", "logged_in", "root_shell"),
        # ("count", "dst_host_srv_count", "dst_host_diff_srv_rate"),
        # Domain & ranking related features
        # ("ranking", "ratio_Rrem", "ratio_Arem"),
        ("card_rem", "jaccard_RA", "jaccard_AA")]

    for features in feature_triplets:
        if set(features).issubset(feature_columns):
            feature_x, feature_y, feature_z = features
            print(f"Plotting features: {feature_x}, {feature_y}, {feature_z}")

            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')

            colors = data_frame["label_readable"].map(palette)

            scatter = ax.scatter(
                data_frame[feature_x],
                data_frame[feature_y],
                data_frame[feature_z],
                c=colors,
                alpha=0.6
            )

            ax.set_xlabel(feature_x)
            ax.set_ylabel(feature_y)
            ax.set_zlabel(feature_z)
            ax.set_title(
                f"3D Scatter Plot: {feature_x}, {feature_y}, {feature_z}")

            handles = [mpatches.Patch(
                color=palette[label], label=label) for label in order]
            ax.legend(handles=handles, title="Label")

            plt.tight_layout()
            plt.show()
        else:
            print(
                f"Skipping features {features}, not all found in data columns.")


"""
# scatterplot
def scatterplot(test_train):
    # load data frame
    data_frame = pd.read_csv(f"data/saved_data/{test_train}_full.csv")

    # auto detect class or label
    label_column = "class" if "class" in data_frame.columns else "label"

    # name x axis
    if label_column == "label":
        label_map = {0.0: "Legitimate", 1.0: "Phishing"}
        order = ["Legitimate", "Phishing"]
        palette = {"Legitimate": "#0033a0", "Phishing": "#d0342c"}
    elif label_column == "class":
        label_map = {0.0: "Normal", 1.0: "Anomoly"}
        order = ["Normal", "Anomoly"]
        palette = {"Normal": "#0033a0", "Anomoly": "#d0342c"}
    else:
        label_map = {}
        order = []
        palette = {}

    data_frame["label_readable"] = data_frame[label_column].map(label_map)

    # List feature columns for quick selection (excluding label columns)
    feature_columns = [col for col in data_frame.columns if col not in [
        label_column, 'label_readable', 'domain']]
    # print("Feature columns available for plotting:", feature_columns)

    # auto select most informative pair based on dataset
    if set(["count", "serror_rate"]).issubset(feature_columns):
        feature_x, feature_y = "count", "serror_rate"
    elif set(["ranking", "ratio_Rrem"]).issubset(feature_columns):
        feature_x, feature_y = "ranking", "ratio_Rrem"
    else:
        feature_x, feature_y = feature_columns[:2]

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=feature_x,
        y=feature_y,
        hue='label_readable',
        data=data_frame,
        alpha=0.6,
        palette=palette
    )
    plt.title(f"Scatter Plot: {feature_x} vs. {feature_y}")
    plt.xlabel(feature_x)
    plt.ylabel(feature_y)
    plt.legend(title="Label")
    plt.tight_layout()
    plt.show()
"""
