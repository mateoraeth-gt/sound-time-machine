import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report


def plot_classification_report(y_true: list, y_pred: list, label_list: list, title: str = "Classification report") -> matplotlib.figure.Figure:
    """Generate and plot a Classification Report"""
    report = classification_report(y_true, y_pred, labels=label_list, output_dict=True)

    df_report = pd.DataFrame(report).transpose()

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(df_report.iloc[:-1, :-1], annot=True)

    plt.title(title)

    plt.tight_layout()

    return fig
