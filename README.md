# Car Dheko: Used Car Price Prediction

A machine learning project that estimates the price of a used car from details such as brand, model, year, kilometres driven and fuel type. It includes an interactive Streamlit app.

**Live app:** https://car-dheko-price-abdul.streamlit.app/

## Results

| Measure (1,652 unseen test cars) | First model (Linear Regression) | Final model (tuned Gradient Boosting) |
|---|---|---|
| R² | 0.787 | **0.931** |
| MAE (average error) | ₹2.51 lakh | **₹1.17 lakh** |
| MSE | 3.81e+11 | **1.24e+11** |

- Half of the test cars were off by less than about ₹47,000.
- The average R² in 5-fold cross-validation was 0.885, which is the more careful estimate.

## Data

Used car listings from CarDekho for Bangalore, Chennai, Delhi, Hyderabad, Jaipur and Kolkata: 8,369 cars in six Excel files. Most details were packed as text inside a few columns.

## Method

### 1. Structuring the data
- Converted the packed text into proper columns using `ast.literal_eval`.
- Added a `City` column and joined the six files into one table.

### 2. Cleaning
- Changed text such as `₹ 4 Lakh`, `1,20,000` and `23.1 kmpl` into numbers.
- Converted 198 torque values from kgm to Nm.
- Joined repeated insurance names.
- Removed 102 repeated rows.
- Filled missing numbers with the median of the same car model, then the overall median.
- Used the IQR method to find 48 unusual km values. Only 7 impossible ones were removed (0 km or more than 3,00,000 km), because the rest were believable.

The clean data has 8,260 cars and 17 columns.

### 3. Exploratory data analysis
- Prices are right-skewed: the median is ₹6.02 lakh and the mean is ₹9.59 lakh.
- Power has the strongest correlation with price (0.75).
- Newer cars cost more, and automatics have a higher median price than manuals.

![Price distribution](report/01_price_distribution.png)
![Correlation heatmap](report/04_correlation_heatmap.png)

### 4. Preparing the data for the model
- One-hot encoding for text columns, because their values have no natural order.
- Min-Max scaling for number columns.
- An 80-20 split into training and testing data.
- A scikit-learn pipeline, so encoding and scaling are learned only from training data.

A new feature, `feature_count` (how many features the car has), became the 4th most important column.

### 5. Comparing models

| Model | Test R² | Test MAE | Cross-validation R² |
|---|---|---|---|
| Linear Regression | 0.787 | ₹2.51 lakh | 0.787 |
| Decision Tree | 0.761 | ₹1.89 lakh | 0.817 |
| Random Forest | 0.922 | ₹1.34 lakh | 0.846 |
| Gradient Boosting | 0.898 | ₹1.78 lakh | 0.852 |

Ridge and Lasso regularization were also tested. Ridge improved the linear model only slightly, from 0.787 to 0.793 in cross-validation.

After tuning with Random Search, cross-validation R² was 0.850 for Random Forest and 0.885 for Gradient Boosting.

### 6. Why Gradient Boosting?
- It had the best cross-validation score after tuning.
- Price does not follow straight lines, so tree-based models suit it better than linear ones.
- It was chosen using training data only. The test data was not used to choose the settings.

![Actual and predicted prices](report/06_actual_vs_predicted.png)
![Feature importance](report/07_feature_importance.png)

## User guide

1. Open the app.
2. Choose the brand, model, fuel type and transmission.
3. Enter the model year, kilometres driven, number of owners, insurance and city.
4. Click **Predict price**.

The app fills in the engine, power, torque and similar details using the median of similar cars. It shows a warning when there is too little data for a reliable price.

## Run it on your computer

```
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app/app.py
```

To rebuild everything from the raw data, run these in order:

```
python src/structure_data.py
python src/clean_data.py
python src/eda.py
python src/train_model.py
python src/regularization.py
python src/tune_model.py
python src/final_model.py
python src/feature_importance.py
```

## Project structure

| Folder | Contents |
|---|---|
| `app` | Streamlit app |
| `data/raw` | Original Excel files |
| `data/cleaned` | Structured and cleaned tables |
| `models` | Saved model |
| `report` | Charts |
| `src` | Code for cleaning, analysis and modelling |

## Assumptions and limitations

- Torque values below 60 that did not mention Nm were treated as kgm.
- PS and bhp were treated as equal. The difference is under 2%.
- The model is less accurate for expensive cars. The average error was ₹0.51 lakh for cars under ₹10 lakh and ₹3.24 lakh for cars of ₹10 lakh and above.
- Very old or rare cars have few examples, so their estimates are less reliable.
- Missing values were filled before the train-test split, so a small amount of information from the test cars may have reached the training data.
- The newest cars in the data are from 2023, so prices may not match today's market.
- The data holds asking prices from listings, which may differ from the final sale price.

## Tools

Python, pandas, scikit-learn, matplotlib, seaborn, Streamlit

## Author

Abdul Hameed G ([GitHub](https://github.com/abdulhameed2996))