import argparse
import joblib
import sys

from sound_time_machine.model_evaluate.classification_report import plot_classification_report
from sound_time_machine.model_evaluate.confusion_matrix import plot_confusion_matrix
from sound_time_machine.model_training.registery import load_model
from sound_time_machine.params import (
    TARGET_GENRE, TARGET_GENRES,
    TARGET_DECADE, TARGET_DECADES,
    BASIC,
    SPECTROGRAM
)
from sound_time_machine.data_load.local import load_data_from_ids
from sound_time_machine.predict.predict import predict_dataFrame, get_top_category
from sound_time_machine.params import PROJECT_PATH, MODEL_PATH
from pathlib import Path


def save_reports(model_name: str, target: str):
    """Function to save reports:
        - Classifiaction Report
        - Confusion Matrix
    """
    model = load_model(model_name, target)

    # Get test_set
    test_ids = get_test_ids_of_a_model(model_name, target)
    if not test_ids:
        sys.exit("No ids found.")

    targe_column_name = TARGET_GENRE if target == "genre" else TARGET_DECADE
    X_test, y_true = load_data_from_ids(
        ids=test_ids,
        input=SPECTROGRAM,
        target=targe_column_name
    )
    print(f"target : {target}")
    label_list = TARGET_GENRES if target == "genre" else TARGET_DECADES
    print(f"label_list {label_list}")

    y_pred = predict_dataFrame(model, X_test, target_categories=label_list)
    y_pred2 = get_top_category(y_pred, target=targe_column_name)

    fig_conf = plot_confusion_matrix(
        y_true, y_pred2, label_list,
        title=f"Confusion Matrix for: {target}/{model_name}"
    )

    fig_class = plot_classification_report(
        y_true, y_pred2, label_list,
        title=f"Classification Report for: {target}/{model_name}"
    )

    folder_path = f"{MODEL_PATH}/{target}/reports/"
    folder_path
    Path(folder_path).mkdir(parents=True, exist_ok=True)

    fig_conf.savefig(f'{folder_path}/{model_name}_confusion_matrix.png')
    fig_class.savefig(f'{folder_path}/{model_name}_classification_report.png')


def get_test_ids_of_a_model(model_name: str, target: str, strategy=BASIC):
    """"Load test ids"""
    test_ids_file_path = f'{MODEL_PATH}/{target}/{model_name}_test_ids.joblib'
    test_ids = joblib.load(test_ids_file_path)
    return test_ids




if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Mandatory arguments
    parser.add_argument("-mn", "--model_name", help="Name of the model", type=str, required=True)
    parser.add_argument("-mt", "--target", help="Target type [genre/decade] also used as folder of the model", type=str, required=True)

    # Optional arguments:
    parser.add_argument("-e", "--epochs", help="nb of epochs for evaluation", type=int)
    parser.add_argument("-b", "--batch_size", help="batch_size for evaluation", type=int)
    parser.add_argument("-s", "--size", help="Nb of mp3 for evaluation", type=int)

    # Parse arguments received
    args = parser.parse_args()

    # Delete None args received
    args_dict = {k: v for k, v in vars(args).items() if v is not None}
    print(args_dict)
    save_reports(**args_dict)

    print("End of reports creation")
