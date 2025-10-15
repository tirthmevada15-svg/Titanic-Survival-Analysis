import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- 1. Load Data ---
print("1. Loading Data...")
# Load the training and test datasets.
# The `gender_submission.csv` is used only as a template for the final output.
try:
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
except FileNotFoundError:
    print("Error: train.csv or test.csv not found. Please ensure they are in the correct directory.")
    exit()

# Store PassengerId for creating the submission file later
test_passenger_ids = test_df['PassengerId']

# Combine datasets for consistent preprocessing
# 'Survived' is the target variable and is only in the train set.
combined_df = pd.concat([train_df.drop('Survived', axis=1), test_df], ignore_index=True)
train_len = len(train_df)

print(f"Original Training set size: {train_len}")
print(f"Combined set size: {len(combined_df)}")


# --- 2. Feature Engineering and Preprocessing Function ---
def process_data(df):
    """
    Cleans, imputes missing values, and creates new features for the Titanic data.
    """
    print("2. Starting Feature Engineering and Preprocessing...")

    # A. Handle Missing Values

    # 1. Fare: Fill missing Fare with the median fare of the corresponding Pclass
    df['Fare'] = df['Fare'].fillna(df.groupby('Pclass')['Fare'].transform('median'))
    
    # 2. Embarked: Fill missing Embarked with the most frequent value (mode)
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # 3. Age Imputation using Title: Extract title for better age imputation
    
    # Function to extract Title from Name
    def get_title(name):
        title_search = re.search(' ([A-Za-z]+)\.', name)
        if title_search:
            return title_search.group(1)
        return ""

    df['Title'] = df['Name'].apply(get_title)
    
    # Group rare titles into common categories
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')

    # Impute missing Age based on the median Age for each Title
    title_age_median = df.groupby('Title')['Age'].transform('median')
    df['Age'] = df['Age'].fillna(title_age_median)

    # 4. Cabin: Extract the first letter of the Cabin (Deck) and fill NaNs with 'Missing'
    df['Deck'] = df['Cabin'].apply(lambda x: str(x)[0] if pd.notna(x) else 'Missing')


    # B. Create New Features

    # 1. Family Size: Number of siblings/spouses (SibSp) + parents/children (Parch) + the person itself (1)
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # 2. IsAlone: A traveler is alone if their FamilySize is 1
    df['IsAlone'] = 0
    df.loc[df['FamilySize'] == 1, 'IsAlone'] = 1
    
    # 3. Age Bins: Group ages into categories
    df['AgeBin'] = pd.cut(df['Age'], bins=[0, 12, 18, 25, 35, 60, 100], labels=['Child', 'Teen', 'YoungAdult', 'Adult', 'MiddleAged', 'Senior'])
    
    # 4. Fare Bins: Group fares into categories
    df['FareBin'] = pd.qcut(df['Fare'], 4, labels=['Low', 'Medium', 'High', 'VeryHigh'])


    # C. Encoding Categorical Features and Dropping Unnecessary Columns

    # 1. Convert categorical columns to dummy variables (One-Hot Encoding)
    df = pd.get_dummies(df, columns=['Sex', 'Embarked', 'Title', 'AgeBin', 'FareBin', 'Pclass', 'Deck'], drop_first=True)

    # 2. Drop columns that are no longer needed
    df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin', 'SibSp', 'Parch', 'Age', 'Fare'], axis=1)
    
    return df

# Apply the function to the combined dataset
processed_combined_df = process_data(combined_df.copy())
print("Preprocessing complete.")
print(f"Number of final features: {processed_combined_df.shape[1]}")


# --- 3. Prepare Training and Test Data for Modeling ---

# Separate the processed combined data back into training and test sets
X_train = processed_combined_df.iloc[:train_len]
X_test = processed_combined_df.iloc[train_len:]
y_train = train_df['Survived']

# Sanity check for feature alignment
print("\nTraining and Test feature sets are ready for modeling.")
# print(X_train.head())
# print(X_test.head())


# --- 4. Model Training (Random Forest Classifier) ---
print("\n4. Training Random Forest Model...")

# Initialize the model with good parameters
# A Random Forest is robust and generally performs well on this dataset
model = RandomForestClassifier(
    n_estimators=1000,          # Number of trees in the forest
    max_depth=7,                # Max depth of the tree
    random_state=42,            # For reproducibility
    min_samples_leaf=3,         # Minimum number of samples required to be at a leaf node
    class_weight='balanced'     # Adjusts weights inversely proportional to class frequencies
)

# Train the model
model.fit(X_train, y_train)
print("Model training complete.")


# --- 5. Prediction and Evaluation (Optional: Use Cross-Validation for real evaluation) ---

# Optional: Simple in-sample prediction on training data for quick check
train_predictions = model.predict(X_train)
train_accuracy = accuracy_score(y_train, train_predictions)
print(f"Training Set Accuracy (Internal Check): {train_accuracy:.4f}")

# Make predictions on the actual test set
test_predictions = model.predict(X_test)


# --- 6. Create Submission File ---
print("\n6. Creating submission.csv file...")

# Create the DataFrame in the required format
submission_df = pd.DataFrame({
    'PassengerId': test_passenger_ids,
    'Survived': test_predictions
})

# Convert predictions to integer type (0 or 1)
submission_df['Survived'] = submission_df['Survived'].astype(int)

# Save the final file
submission_df.to_csv('submission.csv', index=False)

print("--- FINISHED ---")
print("Prediction file 'submission.csv' generated successfully.")
print("The first 5 predicted entries:")
print(submission_df.head())
