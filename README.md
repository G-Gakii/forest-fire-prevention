# Forest Fires: Exploring and Modelling Burned Area

An end-to-end data analysis and modelling project using the UCI **Forest Fires** dataset, which records forest fires in the Montesinho Natural Park in Portugal.

The project explores environmental, weather, fuel-moisture, location and temporal factors associated with burned area. It also develops regression models to predict fire size and a classification model to predict whether a recorded fire has a non-zero burned area.

**Main question:** What environmental, weather and temporal factors are associated with the size of forest fires?

**Short answer:** Month strongly influences fire-weather conditions, including fuel dryness, spread potential and temperature. However, no single variable strongly explains burned area. The regression and classification models also demonstrate limited predictive performance, performing only slightly better than simple baseline models.

---

## Dataset

- **Source:** [UCI Machine Learning Repository – Forest Fires (ID 162)](https://archive.ics.uci.edu/dataset/162/forest+fires), retrieved using `ucimlrepo`.
- **Original size:** 517 records.
- **Cleaned size:** 513 records after removing 4 duplicate rows.
- **Regression target:** `area` – burned area in hectares.
- **Classification target:** `burn` – indicates whether the recorded burned area is greater than zero.

### Dataset variables

| Variable       | Description                                                                                                     |
| -------------- | --------------------------------------------------------------------------------------------------------------- |
| `X`, `Y`       | Grid coordinates of the location within the park map                                                            |
| `month`, `day` | Month of the year and day of the week                                                                           |
| `FFMC`         | Fine Fuel Moisture Code: moisture of surface litter and fine fuels (higher values indicate drier fuels)         |
| `DMC`          | Duff Moisture Code: moisture of loosely compacted organic layers                                                |
| `DC`           | Drought Code: moisture of deeper organic layers, indicating long-term dryness                                   |
| `ISI`          | Initial Spread Index: indicator of expected fire spread potential                                               |
| `temp`         | Temperature (°C)                                                                                                |
| `RH`           | Relative humidity (%)                                                                                           |
| `wind`         | Wind speed (km/h)                                                                                               |
| `rain`         | Rainfall (mm/m²)                                                                                                |
| `area`         | Burned area (hectares). A value of 0 represents less than 0.01 ha burned, not necessarily the absence of a fire |
| `burn`         | Binary target: 1 if `area > 0`, otherwise 0                                                                     |

---

## Project Structure

```text
forest-fires/
├── README.md
├── environment.yml
├── notebooks/
│   ├── 01_data_understanding_and_preparation.ipynb
│   ├── 02_exploration_data_analysis.ipynb
│   ├── 03_linear_regression.ipynb
│   └── 04_logistic_regression.ipynb
└── utils/
    └── wrangle.py
```

### Notebook descriptions

| Notebook                                | Purpose                                                                                                                                                                                      |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01_data_understanding_and_preparation` | Inspects missing values, duplicates, invalid formats, incorrect data types and inconsistent values. Removes 4 duplicate records and creates the shared `utils/wrangle.py` cleaning function. |
| `02_exploration_data_analysis`          | Performs univariate, numerical correlation and numerical-versus-categorical analysis. Concludes by answering the project's business questions.                                               |
| `03_linear_regression`                  | Develops an OLS baseline, a log-transformed model with squared and interaction terms, and Ridge and Lasso regression models to predict burned area.                                          |
| `04_logistic_regression`                | Develops a classification model to predict whether the recorded burned area is greater than zero (`area > 0`) and compares it with a majority-class baseline.                                |

The `utils/wrangle.py` file contains the shared `data_cleaning()` function, which currently removes duplicate records. The notebooks import this function to apply the same cleaning process consistently.

---

## Getting Started

### 1. Clone the repository

```bash
git clone
cd forest-fire-prevention
```

### 2. Create and activate the environment

```bash
conda env create -f environment.yml
conda activate forest_env
```

The environment includes Python 3.14, pandas, NumPy, scikit-learn, statsmodels, seaborn, matplotlib, SciPy, `ucimlrepo`, JupyterLab and `category_encoders`.

### 3. Run the notebooks

```bash
cd notebooks
jupyter lab
```

Run the notebooks from the `notebooks/` directory and in order, starting with notebook 01.

Notebook 01 creates or updates `utils/wrangle.py`. Each notebook adds the project root (`Path.cwd().parent`) to the Python path to import the shared cleaning function.

An internet connection is required because the dataset is retrieved through `ucimlrepo`.

## Key Findings

### 1. Exploratory Data Analysis

- **Burned area is extremely right-skewed and zero-inflated.** The median is approximately 0.54 ha, the mean is approximately 12.9 ha, and the maximum is approximately 1,090 ha. At least a quarter of the observations have an area recorded as zero.
- **Rainfall is almost always zero.** Its median is zero, with approximately 11 mm recorded in total, making it a potentially weak predictor.
- **DC has a bimodal distribution**, with a larger dry-season cluster around 600–850 and a smaller cluster below approximately 150. ISI also contains an extreme value near 56.
- **Fire-weather variables are correlated.** DMC and DC have a correlation of 0.68, FFMC and ISI 0.53, and temperature and RH -0.53. These relationships raise potential multicollinearity concerns.
- **Burned area has weak linear correlations with all numerical predictors.** The absolute Pearson correlation coefficients are below 0.10. The strongest relationships are temperature (0.10), RH (-0.08) and DMC (0.07).
- **Month is the main categorical factor.** DMC, DC, ISI and temperature generally rise from June and peak around August and September, while values are much lower in winter and spring.
- **Day of the week shows no meaningful pattern.** Grid locations show modest differences in fuel dryness, but burned-area distributions overlap substantially across months, days and locations.
- **Sample sizes are uneven.** August and September account for approximately 70% of the records, while January, May, November and some grid locations have very few observations. Findings for these smaller groups should be interpreted cautiously.

### 2. Linear Regression: Predicting Burned Area

The regression analysis investigates whether weather, fuel-moisture, location and calendar variables can explain variation in burned area.

#### OLS model comparison

| Model                                                 |    R² | Adjusted R² | F-test p-value |
| ----------------------------------------------------- | ----: | ----------: | -------------: |
| OLS, raw `area`                                       | 0.085 |       0.020 |          0.137 |
| OLS, `log1p(area)` with squared and interaction terms | 0.077 |      -0.001 |          0.490 |

Neither model is jointly statistically significant at the 5% level. Both explain very little variation in burned area.

_Note: The two models use different target scales, so their R² values should not be treated as a direct like-for-like comparison._

#### Regularised regression comparison

| Model             | Train MAE | Test MAE |
| ----------------- | --------: | -------: |
| Linear Regression |     23.07 |    16.31 |
| Ridge Regression  |     20.94 |    14.52 |
| Lasso Regression  |     20.94 |    14.52 |

Ridge and Lasso achieve slightly lower MAE than ordinary Linear Regression. However, their predictive performance is almost identical.

The errors remain substantial relative to the median burned area of approximately 0.54 ha, partly because a small number of very large fires influence the error measurements.

### 3. Logistic Regression: Predicting Non-zero Burned Area

A binary target, `burn`, was created from `area`:

- `1`: Recorded burned area greater than zero.
- `0`: Recorded burned area equal to zero.

The classifier was evaluated against a baseline that always predicts the majority class.

#### Classification performance

| Metric            | Value |
| ----------------- | ----: |
| Baseline accuracy | 0.515 |
| Accuracy          | 0.544 |
| Precision         | 0.523 |
| Recall            | 0.680 |
| F1-score          | 0.591 |

The classifier achieves approximately 54.4% accuracy, compared with 51.5% for the majority-class baseline.

Its recall of 68% means it identifies 68% of observations with non-zero burned area. However, it also misses approximately 32% of those observations.

The improvement over the baseline is small, suggesting that the available features do not reliably distinguish observations with zero recorded burned area from those with non-zero burned area.

---

## Limitations

- **Missing explanatory variables:** Burned area may depend on ignition sources, terrain, vegetation, fire-fighting response and other factors not captured in the dataset.
- **Small dataset:** The cleaned dataset contains only 513 observations, making model performance sensitive to the train/test split.
- **Seasonal confounding:** Fire-weather variables are related to the season, meaning apparent differences across locations or days may partly reflect the months represented.
- **Skewed target:** Burned area contains many zero values and a few extremely large observations, making ordinary regression challenging.
- **Limited validation:** The modelling notebooks use a single train/test split (`random_state=42`), rather than repeated or cross-validation-based evaluation.

## Conclusion

The analysis shows that seasonal weather conditions strongly influence the environmental conditions associated with forest fires. However, these variables alone do not adequately explain or predict the size of burned areas.

Both regression and classification models demonstrate limited predictive performance, suggesting that additional environmental, geographical and fire-management information would be needed to improve predictions.

The project highlights the importance of data cleaning, exploratory analysis, statistical reasoning and model evaluation when working with real-world environmental datasets.

---

## Data Citation

Cortez, P., & Morais, A. (2007). _A Data Mining Approach to Predict Forest Fires using Meteorological Data._ In Proceedings of the 13th EPIA 2007, Portuguese Conference on Artificial Intelligence.

**Dataset:** [UCI Machine Learning Repository – Forest Fires](https://archive.ics.uci.edu/dataset/162/forest+fires)
