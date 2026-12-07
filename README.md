# Predicting NYC Yellow Taxi Trip Duration on Christmas Day

DS 4021 Machine Learning, final project (Group 7: Anh Phan, Emerson Brown, Braden Cruz).

**Research question:** Can we predict the average duration of NYC yellow taxi trips on Christmas Day from pickup time, pickup and dropoff zones, and trip distance, and which model predicts it best?

We trained and tuned five models on the same 80,000-trip training set with the same 5-fold cross-validation (CV). The best model by CV RMSE is an RBF-kernel Support Vector Regressor. On the held-out reporting set of 20,000 trips, it has RMSE = 4.98 min, MAE = 2.84 min and R² = 0.79. See `final_report.pdf` for the full results.

## Contents of the Repository

### Section 1: Software and Platform

* **Language and environment:** Python 3.12–3.14, Jupyter notebooks (JupyterLab or VS Code with the Jupyter extension).
* **Packages:** pandas, numpy, scikit-learn, matplotlib, seaborn and PyTorch. Install them with `pip install pandas numpy scikit-learn matplotlib seaborn torch jupyter`.
* **Operating systems:** macOS (Anh Phan, Braden Cruz) and Windows (Emerson Brown).

The notebooks were run on different machines. Each notebook prints or states the versions it used:

| Notebook | Python | Package versions | OS |
|---|---|---|---|
| `descriptive_analysis.ipynb` | 3.12 | numpy 1.26.4, pandas 2.2.2, matplotlib 3.8.4, seaborn 0.13.2 | macOS |
| `anh_phan_elasticnet_and_svr.ipynb` | 3.12 | numpy 1.26.4, pandas 2.2.2, scikit-learn 1.4.2, matplotlib 3.8.4, seaborn 0.13.2 | macOS |
| `emerson_brown_ensemble_methods.ipynb` | 3.13 | numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2 | Windows |
| `braden_cruz_pytorch_neural_network.ipynb` | 3.14 | PyTorch 2.14.1, numpy 2.5.2, pandas 3.0.6, scikit-learn 1.9.0, matplotlib 3.11.2 | macOS |
| `final_reporting_evaluation.ipynb` | 3.12 | numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2 | macOS |

Run the notebooks from the `NOTEBOOKS/` folder, so that the relative paths `../Data/` and `../OUTPUT/` work.

### Section 2: Map of Documentation

```
nyc-taxi-trip-duration/
├── README.md                                      # this file
├── final_report.pdf                               # 2-page final report
├── Data/
│   ├── taxi_trips_train.csv                       # training set: 80,000 trips (16,000 per year, 2021–2025)
│   └── taxi_trips_reporting.csv                   # held-out reporting set: 20,000 trips (used only in the final evaluation)
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb                 # group: data curation, summary statistics, exploratory plots
│   ├── anh_phan_elasticnet_and_svr.ipynb          # Student 1: ElasticNet and SVR (RBF kernel)
│   ├── emerson_brown_ensemble_methods.ipynb       # Student 2: Random Forest and Gradient Boosting
│   ├── braden_cruz_pytorch_neural_network.ipynb   # Student 3: PyTorch neural network
│   └── final_reporting_evaluation.ipynb           # group: CV model comparison, final fit, reporting-set evaluation
└── OUTPUT/
    ├── cv_comparison.csv                          # CV mean and SD of RMSE, MAE and R² for each best model
    ├── cv_comparison.png                          # bar chart of the CV comparison
    ├── reporting_set_results.csv                  # reporting-set metrics of the selected model vs. CV and baseline
    ├── reporting_set_predictions.png              # predicted vs. actual and residual plots on the reporting set
    └── reporting_error_by_duration.csv            # reporting-set error by actual trip length
```

### Section 3: Group Member Responsibilities

| Group member | Assignment | Modeling task | Notebook |
|---|---|---|---|
| Anh Phan | Student 1 | Penalized linear model (ElasticNet linear regression) and Support Vector Machine (Support Vector Regression, RBF kernel) | `NOTEBOOKS/anh_phan_elasticnet_and_svr.ipynb` |
| Emerson Brown | Student 2 | Bagging-type model (Random Forest) and Boosting-type model (Gradient Boosting) | `NOTEBOOKS/emerson_brown_ensemble_methods.ipynb` |
| Braden Cruz | Student 3 | Neural network implemented and trained in PyTorch | `NOTEBOOKS/braden_cruz_pytorch_neural_network.ipynb` |
