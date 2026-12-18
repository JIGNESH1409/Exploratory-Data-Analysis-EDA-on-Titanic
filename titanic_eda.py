import pandas as pd

# 1. Load the Titanic dataset directly into a Pandas DataFrame
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("=" * 60)
print("1. BASIC DATAFRAME OPERATIONS")
print("=" * 60)

# First 5 rows
print("\n--- First 5 Rows (head) ---")
print(df.head())

# Dataset shape, columns, and data types
print("\n--- Dataset Info (info) ---")
df.info()

# Statistical summary of numerical columns
print("\n--- Statistical Summary (describe) ---")
print(df.describe())

# Statistical summary including categorical columns
print("\n--- Categorical Summary ---")
print(df.describe(include="object"))

print("\n" + "=" * 60)
print("2. HANDLING MISSING VALUES AND DUPLICATES")
print("=" * 60)

# Check missing values before cleaning
print("\n--- Missing Values Before Cleaning ---")
print(df.isnull().sum())

# Check duplicate rows before cleaning
duplicate_count = df.duplicated().sum()
print(f"\nNumber of duplicate rows found: {duplicate_count}")

# Create a cleaned copy of the DataFrame
df_clean = df.copy()

# Drop duplicates if any exist
df_clean = df_clean.drop_duplicates()

# Fill missing 'Age' values with the median age
df_clean["Age"] = df_clean["Age"].fillna(df_clean["Age"].median())

# Fill missing 'Embarked' values with the mode (most frequent port)
df_clean["Embarked"] = df_clean["Embarked"].fillna(df_clean["Embarked"].mode()[0])

# Drop the 'Cabin' column due to excessive missing values (>75% missing)
df_clean = df_clean.drop(columns=["Cabin"])

# Verify missing values after cleaning
print("\n--- Missing Values After Cleaning ---")
print(df_clean.isnull().sum())

print(f"\nCleaned dataset shape: {df_clean.shape}")

print("\n" + "=" * 60)
print("3. GROUPING AND AGGREGATION ANALYSIS")
print("=" * 60)

# Overall survival rate
overall_survival = df_clean["Survived"].mean() * 100
print(f"\nOverall Survival Rate: {overall_survival:.2f}%")

# Survival rate by Gender (Sex)
print("\n--- Survival Rate & Stats by Gender ---")
print(
    df_clean.groupby("Sex").agg(
        Passenger_Count=("PassengerId", "count"),
        Survived_Count=("Survived", "sum"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
        Avg_Age=("Age", lambda x: round(x.mean(), 2)),
        Avg_Fare=("Fare", lambda x: round(x.mean(), 2)),
    )
)

# Survival rate by Passenger Class (Pclass)
print("\n--- Survival Rate & Stats by Passenger Class ---")
print(
    df_clean.groupby("Pclass").agg(
        Passenger_Count=("PassengerId", "count"),
        Survived_Count=("Survived", "sum"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
        Avg_Age=("Age", lambda x: round(x.mean(), 2)),
        Avg_Fare=("Fare", lambda x: round(x.mean(), 2)),
    )
)

# Survival rate by Embarkation Port (Embarked)
print("\n--- Survival Rate by Embarkation Port ---")
print(
    df_clean.groupby("Embarked").agg(
        Passenger_Count=("PassengerId", "count"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
        Avg_Fare=("Fare", lambda x: round(x.mean(), 2)),
    )
)

# Survival rate grouped by both Passenger Class and Gender
print("\n--- Survival Rate (%) by Class and Gender ---")
print(
    (df_clean.groupby(["Pclass", "Sex"])["Survived"].mean() * 100)
    .round(2)
    .unstack()
)

# Save cleaned dataset (optional)
df_clean.to_csv("titanic_cleaned.csv", index=False)
print("\nCleaned dataset saved as 'titanic_cleaned.csv'.")
