# C964 Computer Science Capstone Project - Cybersecurity Intrusion Detection System

## Overview
This application trains and evaluates a Random Forest machine learning model to detect anomalies in network traffic using NSL-KDD datasets and to identify phishing URLs using a phishing URL dataset. It features an interactive command-line interface allowing users to select which dataset to use for training. The application provides a comprehensive evaluation report along with associated visualizations, including a confusion matrix, bar graph, and scatter plot.
## Features
* Loads and preprocesses the NSL-KDD and Phishing URL datasets.

* Trains a Random Forest classifier with train / test splits.

* Provides evaluation metrics including precision, recall, F1-score, and confusion matrix.

* Displays multiple visualizations:
    * Bar plots for train and test datasets.
    * Scatter plots of key feature triplets.
    * Confusion matrix heatmap for model performance.

## Prerequisites
* Windows 10 or higher (developed and tested on Windows 10)

* Recommend Python 3.7 or higher (developed and tested with Python 3.13.5)

* Supporting Python packages (install via pip inside terminal):

    ```powershell
    pip install pandas scikit-learn matplotlib seaborn joblib liac-arff
    ```
## File Structure
*  `main.py` - Main script containing interactive command-line interface.

* `src/data_prep.py` -  Functions for preprocessing datasets.

* `src/model_training.py` - Functions for training, saving, and loading the Random Forest model.

* `src/model_evaluation` - Functions to evaluate and visualize model results.

* `data/` - Contains extracted dataset files.

* `data/saved_data/` - Stores processed CSVs and saved model files.

## How to Run
1. #### Open project directory
    Navigate and open the `miguelcollantes-c964-comp-sci-capstone/` project directory or locate and open using the terminal (PowerShell):

    ```powershell
    cd [file_path]/miguelcollantes-c964-comp-sci-capstone
    ```
2. ### Create Virtual Environment
    Create a virtual environment to isolate project dependencies:

    ```powershell
    python -m venv venv
    ```
3. ### Activate Virtual Environment
    * Windows (PowerShell):
    ```powershell
    .\venv\Scripts\Activate.ps1
    ```
4. ### Install Dependencies
    Use pip to install required packages in `requirements.txt`:
    ```powershell
    pip install -r requirements.txt
    ```
5. ### Run Application
    Execute `main.py`, or enter:
    ```powershell
    python main.py
    ```
## User Input and Output
### Input:
* User chooses dataset via command-line prompt.
### Output:
* Console outputs messages showing progress and classification report.

* Visual pop-up windows displaying:
    * Confusion matrix heatmap.
    * Distribution bar charts.
    * Scatter plots of key feature triplet relationships.

* Preprocessed CSV data saved under data/saved_data/.

* Trained Random Forest model saved as rf.model.pkl.

## Notes
* Do not remove, alter, or unpack the dataset zip files. This is handled by the application.

* The application is known to support the Windows 10 environment with Python 3.13.5.

* Commands and instructions are provided via command-line interface and does not requiring a GUI.
## Sources
* NSL-KDD Dataset:

    Zaib, H. (2019, April 25). NSL-KDD. Kaggle. Retrieved August 14, 2025, from https://www.kaggle.com/datasets/hassan06/nslkdd

    Sourced from ISCX NSL-KDD dataset:

    Canadian Institute for Cybersecurity, University of New Brunswick. (2009). NSL-KDD Dataset [Dataset]. Dataset no longer available. Originally retrieved from https://www.unb.ca/cic/datasets/nsl.html

    Origin Source KDD’99 dataset:

    Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). A detailed analysis of the KDD Cup 99 data set. 2009 IEEE Symposium on Computational Intelligence for Security and Defense Applications, 1–6. https://doi.org/10.1109/cisda.2009.5356528

* Phishing URLs Dataset (Arvidsson, 2023):

    Arvidsson, J. (2023, August 14). Phishing URLs. Kaggle. Retrieved August 14, 2025, from https://www.kaggle.com/datasets/joebeachcapital/phishing-urls


## Contact
### GitHub: [miguelcollantes](https://github.com/miguelcollantes)
