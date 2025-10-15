Titanic Survival Prediction Analysis
This repository contains a machine learning project focused on predicting passenger survival on the Titanic, based on the Kaggle competition dataset. The analysis involves data cleaning, feature engineering, and training a Random Forest Classifier to generate a final submission file.

1. Project Overview
The goal of this project is to determine which factors influenced a passenger's chance of survival on the Titanic. The core script, Titanic Survival Analysis.py, implements a complete machine learning workflow:

Data Loading and Merging: Loading training and testing data.

Feature Engineering: Creating new features (e.g., passenger title, family size) and handling categorical variables.

Missing Value Imputation: Filling missing Age, Fare, and Embarked values using various strategies.

Model Training: Utilizing a Random Forest Classifier for prediction.

Prediction and Submission: Generating the final submission.csv file with the predicted survival status (0 or 1).

2. Repository Contents
File Name

Description

Titanic Survival Analysis.py

The main Python script for all data preprocessing, feature engineering, model training, and prediction logic.

train.csv

The training data set, including the target variable Survived.

test.csv

The test data set, used for making final predictions.

submission.csv

The final output file containing PassengerId and the predicted Survived status.

3. How to Run the Analysis
Prerequisites
To run the Python script, you must have the following libraries installed:

Python 3.x

pandas

numpy

scikit-learn

You can install the necessary packages using pip:

pip install pandas numpy scikit-learn

Execution
Ensure the train.csv and test.csv files are in the same directory as Titanic Survival Analysis.py.

Run the main script from your terminal:

python "Titanic Survival Analysis.py"

The script will print the steps as it processes the data, trains the model, and will automatically generate or overwrite the submission.csv file in the directory.

4. Key Features Engineered
The model's performance relies heavily on effective feature engineering. Key features created or processed in the script include:

Title: Extracted from the Name column (e.g., 'Mr.', 'Mrs.', 'Miss.', 'Master.').

FamilySize: The sum of SibSp (siblings/spouse) and Parch (parents/children) plus one (for the passenger themselves).

AgeGroup: Categorizing continuous Age into groups after imputation.

FareBin: Converting the continuous Fare into discrete bins.

One-Hot Encoding: Converting categorical features like Sex, Embarked, Pclass, and Title into numerical format.

Missing Data: Missing Age is imputed based on the mean age for the passenger's Title and Pclass.

5. Modeling Approach
The predictive model used is the Random Forest Classifier from scikit-learn, configured with parameters suitable for this classification task (e.g., n_estimators=1000, max_depth=7, and class_weight='balanced').
