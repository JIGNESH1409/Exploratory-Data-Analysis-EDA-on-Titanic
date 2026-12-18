# Project 01: Exploratory Data Analysis (EDA) on Titanic

An exploratory data analysis of the classic Titanic dataset using **Python** and **Pandas** to clean raw data and uncover key survival insights.

## Requirements Covered
- **DataFrame Operations:** Inspected dataset structure, data types, and summary statistics using `head()`, `info()`, and `describe()`.
- **Handling Missing Values & Duplicates:** Identified and removed duplicate rows (if present), imputed missing `Age` values with the median, imputed missing `Embarked` values with the mode, and dropped the `Cabin` column due to excessive missing data.
- **Grouping & Aggregation Analysis:** Analyzed survival rates, average ages, and average fares grouped by gender (`Sex`), passenger class (`Pclass`), and embarkation port (`Embarked`).

## How to Run
1. Install Pandas:
   ```bash
   pip install pandas
