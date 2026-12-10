# Forest Fires: Exploring and Modelling Burned Area

An end-to-end data analysis and modelling project using the UCI **Forest Fires** dataset, which records forest fires in the Montesinho Natural Park in Portugal.

The project explores weather, fuel-moisture, location and calendar factors associated with burned area. It then evaluates regression models for predicting fire size and a classification model for predicting whether a recorded fire has a non-zero burned area.

**Main question:** What environmental, weather and temporal factors are associated with the size of forest fires?

**Short answer:** Month strongly shapes fire-weather conditions, including fuel dryness, spread potential and temperature. However, no single variable explains burned area well. The regression and classification models demonstrate limited predictive performance, suggesting that the available features are insufficient to reliably predict fire size or distinguish between zero and non-zero burned area.

---

## Contents

- [Forest Fires: Exploring and Modelling Burned Area](#forest-fires-exploring-and-modelling-burned-area)
  - [Contents](#contents)
  - [Dataset](#dataset)
    - [Dataset Variables](#dataset-variables)
  - [Project Structure](#project-structure)
    - [Notebook Descriptions](#notebook-descriptions)
  - [Getting Started](#getting-started)
    - [1. Clone the repository](#1-clone-the-repository)
    - [2. Create and activate the environment](#2-create-and-activate-the-environment)
    - [3. Run the notebooks](#3-run-the-notebooks)
  - [Key Findings](#key-findings)
    - [1. Exploratory Data Analysis](#1-exploratory-data-analysis)
    - [2. Linear Regression: Predicting Burned Area](#2-linear-regression-predicting-burned-area)
      - [OLS Model Comparison](#ols-model-comparison)
      - [Multicollinearity Analysis](#multicollinearity-analysis)
      - [Residual Diagnostics](#residual-diagnostics)
      - [Regularised Regression Comparison](#regularised-regression-comparison)
    - [3. Logistic Regression: Predicting Non-zero Burned Area](#3-logistic-regression-predicting-non-zero-burned-area)
      - [Classification Performance](#classification-performance)
      - [Confusion Matrix](#confusion-matrix)
      - [Classification Interpretation](#classification-interpretation)
  - [Limitations](#limitations)
  - [Conclusion](#conclusion)
  - [Data Citation](#data-citation)

---

## Dataset

- **Source:** [UCI Machine Learning Repository – Forest Fires (ID 162)](https://archive.ics.uci.edu/dataset/162/forest+fires), retrieved using `ucimlrepo`.
- **Original size:** 517 records.
- **Cleaned size:** 513 records after removing 4 duplicate rows.
- **Regression target:** `area` – burned area in hectares.
- **Classification target:** `burn` – 1 if `area > 0`, otherwise 0.

### Dataset Variables

| Variable       | Description                                                                                                      |
| -------------- | ---------------------------------------------------------------------------------------------------------------- |
| `X`, `Y`       | Grid coordinates of the location within the park map                                                             |
| `month`, `day` | Month of the year and day of the week                                                                            |
| `FFMC`         | Fine Fuel Moisture Code: moisture of surface litter and fine fuels. Higher values indicate drier fuels.          |
| `DMC`          | Duff Moisture Code: moisture of loosely compacted organic layers                                                 |
| `DC`           | Drought Code: moisture of deeper organic layers, indicating long-term dryness                                    |
| `ISI`          | Initial Spread Index: indicator of expected fire spread potential                                                |
| `temp`         | Temperature (°C)                                                                                                 |
| `RH`           | Relative humidity (%)                                                                                            |
| `wind`         | Wind speed (km/h)                                                                                                |
| `rain`         | Rainfall (mm/m²)                                                                                                 |
| `area`         | Burned area (hectares). A value of 0 represents less than 0.01 ha burned, not necessarily the absence of a fire. |
| `burn`         | Binary target: 1 if `area > 0`, otherwise 0                                                                      |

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

### Notebook Descriptions

| Notebook                                | Purpose                                                                                                                                                                                                                     |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01_data_understanding_and_preparation` | Inspects missing values, duplicates, invalid formats and incorrect data types. Removes 4 duplicate records and creates the shared `utils/wrangle.py` cleaning function.                                                     |
| `02_exploration_data_analysis`          | Performs univariate, correlation and numerical-versus-categorical analysis. Concludes by answering the project's business questions.                                                                                        |
| `03_linear_regression`                  | Develops OLS linear, quadratic and logarithmic models, investigates multicollinearity using VIF, examines residual distributions using histograms and Q-Q plots, and compares Linear, Ridge and Lasso regression using MAE. |
| `04_logistic_regression`                | Develops a logistic regression classifier to predict whether recorded burned area is greater than zero and compares its performance against a majority-class baseline.                                                      |

The `utils/wrangle.py` file contains the shared `data_cleaning()` function, which currently removes duplicate records. The notebooks import this function to apply consistent cleaning.

---

## Getting Started

### 1. Clone the repository

```bash
git clone `repository link`
cd forest-fires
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

Run the notebooks in order, starting with notebook 01.

Notebook 01 creates or updates `utils/wrangle.py`. Each subsequent notebook adds the project root (`Path.cwd().parent`) to the Python path to import the shared cleaning function.

An internet connection is required because the dataset is retrieved through `ucimlrepo`.

---

## Key Findings

### 1. Exploratory Data Analysis

The exploratory analysis examined the distribution of burned area, relationships between numerical variables, seasonal patterns and differences across locations.

Key findings:

- **Burned area is extremely right-skewed and zero-inflated.** The median is approximately 0.52 ha, while the mean is approximately 12.9 ha. The maximum is approximately 1,090 ha. Roughly 75% of fires are under 6.6 ha, indicating that a small number of extremely large fires strongly influence the mean.

- **Rainfall is almost always zero.** More than 75% of observations record zero rainfall, making it a potentially weak predictor of burned area.

- **DC has a bimodal distribution.** A larger cluster occurs around 600–850, representing drier conditions, while a smaller cluster occurs below approximately 150. ISI also contains an extreme value near 56.

- **Fire-weather variables are correlated.** DMC and DC have a correlation of 0.68, FFMC and ISI 0.53, and temperature and relative humidity −0.53. These relationships indicate potential multicollinearity among predictors.

- **Burned area has weak linear correlations with numerical predictors.** The absolute Pearson correlation coefficients are approximately 0.10 or lower. The strongest relationships are with temperature, relative humidity and DMC.

- **Month is the main categorical factor.** DMC, DC, ISI and temperature generally increase from June and peak around August and September. Values are considerably lower during winter and spring.

- **Day of the week shows no meaningful pattern.** Burned-area distributions overlap substantially across different days, months and grid locations.

- **Sample sizes are uneven.** August and September account for approximately 70% of the records, while January, May, November and some grid locations have very few observations. Findings for these smaller groups should therefore be interpreted cautiously.

### 2. Linear Regression: Predicting Burned Area

The regression analysis investigated whether weather, fuel-moisture, location and calendar variables could explain variation in burned area.

Three OLS models were developed using the training split (80% of the data), with raw `area` as the target.

#### OLS Model Comparison

| Model                                       |    R² | Adjusted R² | F-test p-value |  AIC |  BIC |
| ------------------------------------------- | ----: | ----------: | -------------: | ---: | ---: |
| Linear (baseline)                           | 0.048 |      −0.020 |          0.862 | 4691 | 4803 |
| Quadratic (squared numeric terms)           | 0.056 |      −0.032 |          0.946 | 4703 | 4848 |
| Logarithmic (`log1p` of DMC, ISI, RH, rain) | 0.055 |      −0.034 |          0.958 | 4704 | 4848 |

None of the models is statistically significant overall at the 5% significance level. All explain less than 6% of the variation in burned area.

The linear baseline performs best based on adjusted R², AIC and BIC. Adding squared or logarithmic terms does not meaningfully improve model performance.

The negative adjusted R² values indicate that, after accounting for the number of predictors, the models perform worse than an intercept-only model under this criterion.

#### Multicollinearity Analysis

VIF was used to investigate multicollinearity among the predictors.

The linear model showed particularly high VIF values for:

- September dummy: 54
- August dummy: 44
- DC: 27

Adding squared terms increased multicollinearity further, with DC reaching 233, DC² reaching 136 and DMC reaching 84.

This suggests substantial overlap among some predictors, particularly seasonal variables and fuel-moisture indices. High multicollinearity can make individual coefficient estimates unstable and difficult to interpret.

#### Residual Diagnostics

Histograms and Q-Q plots were used to examine the distribution of residuals across the three OLS models.

The Q-Q plots show that most residuals are concentrated around zero, approximately between −1 and +1. However, a few large positive residuals, reaching approximately 10 and 15, create a heavy right tail.

The residuals therefore deviate substantially from normality.

Changing the functional form did not resolve this pattern, suggesting that the highly skewed target and a small number of extremely large fires contribute to the problem.

Consequently, OLS p-values and confidence intervals should be interpreted cautiously.

#### Regularised Regression Comparison

Linear, Ridge and Lasso regression models were evaluated using pipelines incorporating one-hot encoding, standard scaling and 5-fold cross-validation to select the regularisation strength.

MAE is measured in hectares.

| Model             | Train MAE | Test MAE |
| ----------------- | --------: | -------: |
| Linear Regression |     23.07 |    16.31 |
| Ridge Regression  |     20.94 |    14.52 |
| Lasso Regression  |     20.94 |    14.52 |

Ridge and Lasso achieve approximately 11% lower test MAE than ordinary Linear Regression, with almost identical performance.

However, two important observations emerged:

- **Test MAE is lower than training MAE.** This may be because some extremely large fires occurred in the training split, making its prediction errors higher. It also highlights how sensitive the evaluation metrics are to the particular train/test split.

- **Prediction errors remain substantial.** A test MAE of approximately 14.5 ha is considerably higher than the median burned area of approximately 0.52 ha. A naive baseline using the training median or mean has not yet been calculated, so the improvement over a simple prediction cannot be established.

**Regression conclusion:** The available environmental and temporal variables provide limited explanatory and predictive power for burned area. Although Ridge and Lasso reduce MAE slightly, the results do not demonstrate reliable fire-size prediction.

### 3. Logistic Regression: Predicting Non-zero Burned Area

A binary classification target, `burn`, was created from `area`:

- `1`: Recorded burned area greater than zero.
- `0`: Recorded burned area equal to zero.

The logistic regression classifier was evaluated against a baseline model that always predicts the majority class (no burn).

#### Classification Performance

| Metric            | Value |
| ----------------- | ----: |
| Baseline accuracy | 0.515 |
| Accuracy          | 0.544 |
| Precision         | 0.523 |
| Recall            | 0.680 |
| F1-score          | 0.591 |

#### Confusion Matrix

The following confusion matrix shows the classifier's predictions on the test set of 103 observations.

|                    | Predicted no burn | Predicted burn |
| ------------------ | ----------------: | -------------: |
| **Actual no burn** |                22 |             31 |
| **Actual burn**    |                16 |             34 |

#### Classification Interpretation

- **Accuracy (54.4%):** The model correctly classifies approximately 54% of all observations. This is only slightly higher than the majority-class baseline of 51.5%.

- **Precision (52.3%):** Of all observations predicted to have non-zero burned area, approximately 52% actually had non-zero burned area.

- **Recall (68%):** The model correctly identifies 68% of observations with non-zero burned area, detecting 34 out of 50 actual positive cases.

- **F1-score (59.1%):** The F1-score indicates a moderate balance between precision and recall, although overall classification performance remains limited.

The confusion matrix also shows that the model incorrectly classifies 31 zero-area observations as burns, while missing 16 observations with non-zero burned area.

The classifier makes 56 correct predictions out of 103 observations, compared with 53 correct predictions from the majority-class baseline. This is an improvement of only three observations.

**Classification conclusion:** Although the classifier achieves a higher recall than precision, its overall performance is only marginally better than the majority-class baseline. The small improvement does not provide strong evidence that the available features can reliably distinguish between zero and non-zero burned area.

---

## Limitations

Several limitations affected the analysis and modelling process:

- **Missing explanatory variables:** Burned area may depend on ignition sources, terrain, vegetation, fire-fighting response and other factors not captured in the dataset.

- **Small dataset:** The cleaned dataset contains only 513 observations, with a test set of approximately 100 observations. This makes model performance sensitive to the train/test split.

- **Skewed and zero-inflated target:** Burned area contains many zero values and a few extremely large observations, making ordinary regression challenging and contributing to non-normal residuals.

- **Seasonal confounding:** Fire-weather variables are related to seasonal conditions. Apparent differences across locations or days may partly reflect the months represented.

- **Multicollinearity:** Month dummy variables and fuel-moisture indices overlap substantially, making individual regression coefficients less stable and harder to interpret.

- **Limited validation:** Model evaluation relies on a single train/test split (`random_state=42`), rather than repeated or cross-validation-based evaluation of final predictive performance.

- **Missing regression baseline:** Regression models have not yet been compared against a simple mean or median prediction, limiting conclusions about their practical predictive improvement.

---

## Conclusion

This project explored the environmental, weather and temporal factors associated with forest-fire burned area using exploratory data analysis, statistical modelling and machine learning.

The exploratory analysis showed that month strongly influences fire-weather conditions, with fuel-moisture indices, spread potential and temperature generally increasing during the dry season. However, the numerical predictors showed weak linear relationships with burned area.

The regression models explained very little variation in burned area, with all three OLS models achieving R² values below 0.06. Ridge and Lasso achieved slightly lower prediction errors than ordinary Linear Regression, but their performance remains difficult to assess without a naive regression baseline.

The logistic regression classifier achieved 54.4% accuracy compared with 51.5% for the majority-class baseline. Although it identified 68% of non-zero burned-area observations, it also produced a substantial number of false positives.

Overall, the available weather, fuel-moisture, location and calendar variables were insufficient to reliably explain or predict burned area. Improving predictive performance would likely require additional environmental, geographical and fire-management information, alongside modelling approaches better suited to highly skewed and zero-inflated data.

The project demonstrates the importance of data preparation, exploratory analysis, statistical diagnostics, model comparison and critical evaluation when working with real-world environmental datasets.

---

## Data Citation

Cortez, P., & Morais, A. (2007). _A Data Mining Approach to Predict Forest Fires using Meteorological Data._ In Proceedings of the 13th EPIA 2007, Portuguese Conference on Artificial Intelligence.

**Dataset:** [UCI Machine Learning Repository – Forest Fires](https://archive.ics.uci.edu/dataset/162/forest+fires)

---
