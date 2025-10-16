"""
data_prep.py:
load, cleanup missing values, split dataset in preparation for training / testing
"""

import os  # os handles file and folder ops
import pandas as pd  # handles tabular data (csv data)
import arff  # loads arff files
import re  # text processing
# splits data into train / test sets
from sklearn.model_selection import train_test_split
# encode features to numeric output for ML models
from sklearn.preprocessing import LabelEncoder


# function to fix ARFF header
def fix_arff_header(input_arff, output_arff):
    with open(input_arff, "r") as file:
        lines = file.readlines()

    with open(output_arff, "w") as file:
        for line in lines:
            if line.strip().lower().startswith("@attribute"):
                # replace real with numeric
                line = re.sub(r"\breal\b", "numeric",
                              line, flags=re.IGNORECASE)

                pattern = r'(\{)(.*?)(\})'  # ident {}

                # remove preceding space and last space inside {}
                def clean_braces(match):
                    inner = match.group(2)
                    inner_clean = inner.lstrip().rstrip()
                    return match.group(1) + inner_clean + match.group(3)
                line = re.sub(pattern, clean_braces, line)
            file.write(line)


# function to convert arff files to csv
def convert_arff_to_csv(arff_file_path, csv_file_path):
    # create copy of arff file to be fixed
    fixed_arff_path = arff_file_path.replace(".arff", "_fixed.arff")
    print(f"Succesfully created {fixed_arff_path}")
    # fix arff header
    fix_arff_header(arff_file_path, fixed_arff_path)

    # read and store arff file as data
    data = arff.load(open(fixed_arff_path, "r"))

    # clean attributes by removing quotes and spaces
    clean_attr = []
    for attr in data["attributes"]:
        # attr resembles ('class', ['normal', 'anomoly'])
        clean_first_element = attr[0].strip().strip("'").strip('"')
        clean_attr.append(clean_first_element)

    # 'data' = rows, 'attributes' = columns
    data_frame = pd.DataFrame(
        data["data"], columns=clean_attr)
    # saves as csv file with no row indices
    data_frame.to_csv(csv_file_path, index=False)
    print(f"Succesfully converted {fixed_arff_path} to {csv_file_path}")


# function to encode data frame
def encode_categoricals(data_frame):
    # identify and convert categorical columns to numeric values
    for column in data_frame.select_dtypes(include=["object", "category"]):
        # instantiate label encoder from import
        label_encoder = LabelEncoder()

        # replace columns with their encoded versions; cast columns to string for mixed data types
        data_frame[column] = label_encoder.fit_transform(
            data_frame[column].astype(str))

    # returns encoded data frame
    return data_frame


# load and preprocess NSL-KDD arffs for use by ML model
def load_nslkdd_arff(train_arff_path, test_arff_path):
    # convert .arff with .csv in file name
    train_csv_path = train_arff_path.replace(".arff", ".csv")
    test_csv_path = test_arff_path.replace(".arff", ".csv")

    # auto convert arff to csv as needed
    if not os.path.isfile(train_csv_path):
        convert_arff_to_csv(train_arff_path, train_csv_path)
    if not os.path.isfile(test_csv_path):
        convert_arff_to_csv(test_arff_path, test_csv_path)

    # load csvs into pandas for manipulation
    data_frame_train = pd.read_csv(train_csv_path)
    data_frame_test = pd.read_csv(test_csv_path)
    # print(repr(data_frame_train.columns))  # debug: check column names
    # print(repr(data_frame_test.columns))   # debug: check column names

    # scrub incomplete data (remove missing values; align rows with new int indices)
    data_frame_train.dropna(inplace=True)
    data_frame_test.dropna(inplace=True)
    data_frame_train.reset_index(drop=True, inplace=True)
    data_frame_test.reset_index(drop=True, inplace=True)
    print("train shape after dropna:", data_frame_train.shape)  # debug:
    print("test shape after dropna:", data_frame_test.shape)    # debug:

    # encode and align data frames for ML compatability
    data_frame_train = encode_categoricals(data_frame_train)
    data_frame_test = encode_categoricals(data_frame_test)
    data_frame_train.reset_index(drop=True, inplace=True)
    data_frame_test.reset_index(drop=True, inplace=True)
    print("train shape after encoding:", data_frame_train.shape)  # debug:
    print("test shape after encoding:", data_frame_test.shape)    # debug:

    # creating directory to save data frame
    save_dir = "data/saved_data"
    os.makedirs(save_dir, exist_ok=True)

    train_save_path = os.path.join(save_dir, "train_full.csv")
    test_save_path = os.path.join(save_dir, "test_full.csv")
    data_frame_train.to_csv(train_save_path, index=False)
    data_frame_test.to_csv(test_save_path, index=False)

    # separate features and classes for ML
    X_train = data_frame_train.drop("class", axis=1)
    y_train = data_frame_train["class"]
    X_test = data_frame_test.drop("class", axis=1)
    y_test = data_frame_test["class"]
    print(f"Saved processed NSL-KDD train data to {train_save_path}")  # debug:
    print(f"Saved processed NSL-KDD test data to {test_save_path}")   # debug:

    # debug:
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    # Assertions to check consistent lengths
    assert X_train.shape[0] == y_train.shape[0], "Mismatch between X_train and y_train sample sizes"
    assert X_test.shape[0] == y_test.shape[0], "Mismatch between X_test and y_test sample sizes"

    # return features and labels
    return X_train, y_train, X_test, y_test


# load and preprocess phishing-urls csv for use by model)
def load_phishing(csv_path="data/phishing-urls/urlset.csv"):
    # read and store csv, scrub, encode, seperate features and labels for ML
    data_frame = pd.read_csv(csv_path, encoding="latin1", on_bad_lines="skip")

    # debug: print statement to inspect columns
    # print("Columns in phishing data:", data_frame.columns.tolist())

    # data cleaning
    data_frame.dropna(inplace=True)
    data_frame.reset_index(drop=True, inplace=True)
    data_frame = encode_categoricals(data_frame)
    data_frame.reset_index(drop=True, inplace=True)

    X = data_frame.drop("label", axis=1)
    y = data_frame["label"]

    # unpack train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=964, stratify=y)

    # creating directory to save data frame
    save_dir = "data/saved_data"
    os.makedirs(save_dir, exist_ok=True)

    data_frame_train = X_train.copy()
    data_frame_train["label"] = y_train
    data_frame_test = X_test.copy()
    data_frame_test["label"] = y_test

    train_save_path = os.path.join(save_dir, "train_full.csv")
    test_save_path = os.path.join(save_dir, "test_full.csv")
    data_frame_train.to_csv(train_save_path, index=False)
    data_frame_test.to_csv(test_save_path, index=False)

    # return in correct order
    return X_train, y_train, X_test, y_test
