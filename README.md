# Selecting a Region for Oil Well Drilling

A machine learning project that helps the oil company GlavRosGosNeft decide where to drill new wells. Using linear regression and Bootstrap risk analysis, it compares three regions and picks the one with the highest expected profit and an acceptable risk of loss.

## Business Problem

The company needs to choose one of three regions for new oil wells. For each region, well characteristics (three anonymized features) and the actual reserve volume are already available. The goal is to:

1. Predict reserve volumes at new locations.
2. Estimate the profit from developing the 200 most promising wells in each region.
3. Assess the risk of losses and select the region with the highest expected profit, provided the **probability of loss is below 2.5%**.

## Project Parameters

| Parameter | Value |
|---|---|
| Total development budget | 10 billion rubles |
| Wells to develop per region | 200 |
| Revenue per 1,000 barrels | 450,000 rubles |
| Break-even reserve volume per well | ~111.1 thousand barrels |
| Maximum acceptable loss probability | 2.5% |
| Bootstrap iterations | 1,000 (500 wells sampled each) |

## Workflow

1. **Data loading and preprocessing:** inspect structure, remove duplicate well IDs, check for missing values.
2. **Exploratory analysis:** feature distributions (histograms and boxplots) and phik correlation matrices for each region.
3. **Model training:** a linear regression model per region, 75/25 train/validation split, RMSE as the quality metric.
4. **Profit calculation setup:** compute the break-even reserve volume and compare it with the predicted averages.
5. **Profit calculation:** select the top 200 wells by predicted reserves and compute profit from their actual reserves.
6. **Risk assessment:** Bootstrap with 1,000 iterations to get average profit, a 95% confidence interval, and the probability of loss.
7. **Conclusion:** choose a region based on profit and risk.

## Key Findings

- The data was in good shape: no missing values or exact duplicates. A small number of duplicate well IDs were removed.
- The average predicted reserve volume in all three regions is **below** the break-even level, so a random choice of region is not acceptable and risk analysis is essential.
- Region 1 has a nearly perfect correlation (0.98) between feature `f2` and the target `product`. This gives the best RMSE (0.89) but also suggests possible measurement artifacts or data distortions, so the model should be treated with caution.
- Bootstrap results show that **Region 1 is the only region with a loss probability under 2.5%**, and its 95% confidence interval lies entirely in positive territory. Its average expected profit is approximately **441.5 million rubles**.

**Recommendation:** develop Region 1, while keeping in mind the uncertainty caused by the strong `f2` / `product` dependence.

## Tech Stack

- Python 3
- pandas, NumPy, SciPy
- scikit-learn (`LinearRegression`, `train_test_split`, `StandardScaler`, `mean_squared_error`)
- matplotlib, seaborn
- phik (correlation analysis)
- Jupyter Notebook

## Repository Structure

```
.
├── 8a38c35b-48c6-42af-b7ab-00ca6786d6bb.ipynb   # Main analysis notebook
├── geo_data_0.csv                               # Region 0 data (add locally)
├── geo_data_1.csv                               # Region 1 data (add locally)
├── geo_data_2.csv                               # Region 2 data (add locally)
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install pandas numpy scipy scikit-learn matplotlib seaborn phik jupyter
   ```

4. **Add the data.** Place `geo_data_0.csv`, `geo_data_1.csv` and `geo_data_2.csv` in the project root. Each file has the columns `id`, `f0`, `f1`, `f2` and `product` (reserve volume in thousand barrels).

5. **Run the notebook**
   ```bash
   jupyter notebook
   ```
   Open the `.ipynb` file and run all cells.

## Data Description

| Column | Description |
|---|---|
| `id` | Unique well identifier |
| `f0`, `f1`, `f2` | Anonymized well features |
| `product` | Reserve volume in the well (thousand barrels), the target variable |

## Limitations

- The features are anonymized, so the model cannot be interpreted in physical terms.
- Outliers in `f2` were intentionally kept because their meaning is unknown.
- Region 1's results depend heavily on a single feature that almost determines the target, which may inflate the estimates.
