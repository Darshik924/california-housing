# End to End Machine Learning Project - California Housing Prices

An end-to-end regression project that predicts the **median house value** of California districts from 1990 census data, built with Scikit-Learn. It follows the classic workflow from _Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow_ (Aurélien Géron, chapter 2).

The model's predictions are meant to feed a downstream system that decides whether a district is worth investing in, so the goal is to make them as accurate as possible.

- **Task:** supervised, univariate regression
- **Learning:** batch (offline)
- **Metric:** Root Mean Squared Error (RMSE), in US dollars

## Project Structure

```
.
├── california_housing_prices.ipynb   # Main notebook: the whole project
├── datasets/
│   ├── housing.tgz                   # Original archive
│   └── housing/housing.csv           # Extracted dataset (20,640 districts)
├── environment.yml                   # Conda environment with pinned versions
└── README.md
```

## Dataset

Each row is one California district, with 10 attributes:

| Column                          | Description                                                            |
| ------------------------------- | ---------------------------------------------------------------------- |
| `longitude`, `latitude`         | Location of the district                                               |
| `housing_median_age`            | Median age of the houses                                               |
| `total_rooms`, `total_bedrooms` | Total rooms and bedrooms in the district                               |
| `population`, `households`      | Number of people and households                                        |
| `median_income`                 | Median income (in tens of thousands of dollars)                        |
| `ocean_proximity`               | Categorical: `<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND` |
| `median_house_value`            | **Target**: median house value in dollars                              |

The data is included in `datasets/`. If it is missing, the notebook downloads it automatically from [ageron/data](https://github.com/ageron/data).

## Workflow

1. **Explore and visualize the data.** Scatter plots of the districts on the map, colored by house value and sized by population.
2. **Create a test set.** Stratified split (80 / 20) on income categories, so that the test set has the same income distribution as the full dataset.
3. **Prepare the data.** A single `ColumnTransformer` pipeline that:
   - fills missing values with the median,
   - adds ratio features (bedrooms per room, rooms per household, people per household),
   - log-transforms heavy-tailed features,
   - adds geographic cluster similarity features (custom `ClusterSimilarity` transformer using KMeans + RBF kernel),
   - one-hot encodes `ocean_proximity`,
   - standardizes all numerical features.
4. **Select a model.** Compare a median baseline, Linear Regression, Decision Tree and Random Forest with 10-fold cross-validation.
5. **Fine-tune.** Hyperparameter search over the number of geographic clusters and the Random Forest's `max_features`, using `GridSearchCV` then `RandomizedSearchCV`.
6. **Analyze.** Feature importance of the best model.
7. **Evaluate.** Score the final model once on the held-out test set, with a 95% confidence interval.
8. **Save.** Save the full pipeline with `joblib`.

## Results

| Model                                    | RMSE ($)   |
| ---------------------------------------- | ---------- |
| Baseline (always predicts the median)    | 118,461    |
| Linear Regression                        | 70,003     |
| Decision Tree                            | 67,013     |
| Random Forest (default)                  | 47,125     |
| Random Forest after `GridSearchCV`       | 44,080     |
| Random Forest after `RandomizedSearchCV` | 42,414     |
| **Final model on the test set**          | **41,773** |

All rows except the last are cross-validation scores on the training set. The 95% confidence interval for the test RMSE is **$39,642 to $43,800**.

The most important feature by far is `median_income`, followed by being `INLAND` and the ratio features.

## Getting Started

### With Conda

```bash
git clone https://github.com/Darshik924/end-to-end-california-housing.git
cd end-to-end-california-housing
conda env create -f environment.yml
conda activate california-housing
```

### With venv and pip

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 scipy==1.18.1 \
            matplotlib==3.11.2 joblib==1.6.0 ipykernel==7.4.0
```

### Run the notebook

Open `california_housing_prices.ipynb` in VS Code or Jupyter, select the environment's kernel, and run all cells. The full run takes a few minutes, mostly for the hyperparameter searches.

The notebook saves the trained model as `my_california_housing_model.pkl` (about 200 MB).

## Using the Saved Model

```python
import joblib

# ClusterSimilarity, column_ratio and ratio_name must be defined (or imported)
# before loading, because the pipeline depends on them.
model = joblib.load("my_california_housing_model.pkl")
predictions = model.predict(new_districts_df)  # same columns as the dataset, without the target
```

## Tech Stack

Python 3.14 · NumPy · pandas · Scikit-Learn · SciPy · Matplotlib · joblib · Jupyter
