import os
import zipfile
from src.data_prep import load_nslkdd_arff, load_phishing
from src.model_training import train_model_random_forest, save_model_random_forest, save_data_frame_csv
from src.model_evaluation import evaluate_model, barchart, three_dim_scatter


# train and save model
def train_save_random_forest(X_train, y_train, report_name):
    model = train_model_random_forest(X_train, y_train)
    print(f"\n{report_name} successfully input into training model.")
    save_model_random_forest(model, "rf.model.pkl")
    print(f"{report_name} model saved as rf.model.pkl")
    return model


def evaluation_menu(model, X_test, y_test, report_name):
    while True:
        print(f"\n=======================")
        print(f"   [EVALUATION MENU] ")
        print(f"=======================")
        print(f"\n{report_name}")
        print(f"\nAvailable options:")
        print(f"\t1\tView Classification Report & Confusion Matrix")
        print(f"\t2\tView Training Bar Chart")
        print(f"\t3\tView Training Scatterplot")
        print(f"\t4\tView Testing Bar Chart")
        print(f"\t5\tView Testing Scatterplot")
        print(f"\t6\tChoose New Dataset")

        option = input(f"\nWhich option would you like to select? ")

        if option == "1":
            evaluate_model(model, X_test, y_test, report_name)
            input(f"\n press ENTER to continue")

        elif option == "2":
            barchart("train")
            input(f"\n press ENTER to continue")

        elif option == "3":
            three_dim_scatter("train")
            input(f"\n press ENTER to continue")

        elif option == "4":
            barchart("test")
            input(f"\n press ENTER to continue")

        elif option == "5":
            three_dim_scatter("test")
            input(f"\n press ENTER to continue")

        elif option == "6":
            break

        else:
            print(f"{option} is not a valid input")
            input(f"\n press ENTER to continue")


# start menu
def run():
    while True:
        print("\nChoose a NSL-KDD train/test split OR use phishing URLs dataset:")
        print(
            "\t1\tFull Train / Full Test (KDDTrain+ / KDDTest+) [Realistic Simulation]")
        print(
            "\t2\tReduced Train / Full Test (KDDTrain+_20Percent / KDDTest+) [Robustness Validation]")
        print(
            "\t3\tReduced Train / Reduced Test (KDDTrain+_20Percent / KDDTest-21) [Model Behavior Validation]")
        print("\t4\tUse Phishing URLs [Realistic Simulation]")
        print("\t5\tClose Application")

        option = input("\nWhich option would you like to select? ").strip()

        if option == "1":
            train_arff_path = "data/nslkdd/KDDTrain+.arff"
            test_arff_path = "data/nslkdd/KDDTest+.arff"
            report_name = "Full Train / Full Test (KDDTrain+ / KDDTest+) [Realistic Simulation]"
            X_train, y_train, X_test, y_test = load_nslkdd_arff(
                train_arff_path, test_arff_path)
            model = train_save_random_forest(X_train, y_train, report_name)
            evaluation_menu(model, X_test, y_test, report_name)

        elif option == "2":
            train_arff_path = "data/nslkdd/KDDTrain+_20Percent.arff"
            test_arff_path = "data/nslkdd/KDDTest+.arff"
            report_name = "Reduced Train / Full Test (KDDTrain+_20Percent / KDDTest+) [Robustness Validation]"
            X_train, y_train, X_test, y_test = load_nslkdd_arff(
                train_arff_path, test_arff_path)
            model = train_save_random_forest(X_train, y_train, report_name)
            evaluation_menu(model, X_test, y_test, report_name)

        elif option == "3":
            train_arff_path = "data/nslkdd/KDDTrain+_20Percent.arff"
            test_arff_path = "data/nslkdd/KDDTest-21.arff"
            report_name = "Reduced Train / Reduced Test (KDDTrain+_20Percent / KDDTest-21) [Behavior Validation]"
            X_train, y_train, X_test, y_test = load_nslkdd_arff(
                train_arff_path, test_arff_path)
            model = train_save_random_forest(X_train, y_train, report_name)
            evaluation_menu(model, X_test, y_test, report_name)

        elif option == "4":
            report_name = "Phishing URLs [Realistic Simulation]"
            X_train, y_train, X_test, y_test = load_phishing(
                "data/phishing-urls/urlset.csv")
            model = train_save_random_forest(X_train, y_train, report_name)
            evaluation_menu(model, X_test, y_test, report_name)

        elif option == "5":
            print(f"\nClosing application, have a nice day!\n")
            break

        else:
            print(f"{option} is not a valid input")
            input(f"\n press ENTER to continue")

        """
        elif option == "6":
            train_arff_path = "data/nslkdd/KDDTrain+.arff"
            test_arff_path = "data/nslkdd/KDDTest-21.arff"
            report_name = "Full Train / Reduced Test (KDDTrain+ / KDDTest-21) [Easier Baseline Simulation]"
            X_train, y_train, X_test, y_test = load_nslkdd_arff(
                train_arff_path, test_arff_path)
            model = train_save_random_forest(X_train, y_train, report_name)
            evaluation_menu(model, X_test, y_test, report_name)
        """


if __name__ == "__main__":
    # create data folders
    os.makedirs("data", exist_ok=True)
    os.makedirs("data/nslkdd", exist_ok=True)
    os.makedirs("data/phishing-urls", exist_ok=True)

    # unpack nslkdd zip files
    if os.path.exists("nslkdd.zip"):
        print("Extracting nslkdd.zip to data/nslkdd...")
        with zipfile.ZipFile("nslkdd.zip", "r") as zip_ref:
            zip_ref.extractall("data/nslkdd")
    else:
        print("nslkdd.zip not found, skipping.")

    if os.path.exists("phishing-urls.zip"):
        print("Extracting phishing-urls.zip to data/phishing-urls...")
        with zipfile.ZipFile("phishing-urls.zip", "r") as zip_ref:
            zip_ref.extractall("data/phishing-urls")
    else:
        print("phishing-urls.zip not found, skipping.")

    run()
