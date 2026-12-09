# Does InsightForge cover the traditional ML and data-analysis workflow?

An honest check, step by step. **Covered** means you can do it from the UI without writing code.
**Partial** means some of it. **Not covered** is listed plainly so you know where you would still need code.

| # | Step in the traditional workflow | Status | Where / how |
|---|---|---|---|
| 1 | **Get the data**: CSV, TSV, Excel upload | Covered | Home |
| | Sample data to learn with | Covered | Home: four generated datasets |
| | Combine tables: join by a key, append rows | Covered | Clean > Wrangle > Combine |
| | Databases / SQL, APIs, Google Sheets, streaming | **Not covered** | Export to CSV first |
| | Excel with several sheets | Partial | Only the first sheet is read |
| | JSON / Parquet upload | **Not covered** | |
| 2 | **Understand the data**: types, missing, duplicates, outliers, skew, collinearity, target suggestions | Covered | Understand |
| 3 | **Clean**: duplicates, whitespace, text to number/date, ID and constant columns, imputation (mean, median, mode, constant, **KNN**), outlier capping or removal, rename, retype, recode values | Covered | Understand (edit columns), Clean, Wrangle |
| | Human approval of every change, versioning, version comparison | Covered | Clean, Data |
| 4 | **Wrangle**: filter, sort, sample, find/replace, split column, group and summarise, drop columns | Covered | Clean > Wrangle |
| | Reshape wide/long (pivot, melt), rolling windows, lag features | **Not covered** | |
| | Text mining (tokenise, TF-IDF), images, audio | **Not covered** | Tabular data only |
| 5 | **Explore (EDA)**: distributions, counts, box/violin, scatter, line, pie, correlation heatmap, scatter matrix, target analysis, plain-English charts and questions | Covered | Explore |
| 6 | **Statistical analysis**: group comparison (t, Welch, Mann-Whitney, ANOVA, Kruskal, post-hoc), correlation (Pearson, Spearman), chi-square and Cramér's V, normality (Shapiro, Q-Q), linear and logistic regression with p-values, confidence intervals, VIF and residual diagnostics | Covered | Analyze > Statistics |
| | Power analysis, Bayesian methods, survival analysis, causal inference | **Not covered** | |
| 7 | **Feature engineering**: ratios, interactions, logs, squares, bins, custom ranges, yes/no flags, rare-category grouping, date parts and date differences, free formulas, plain-English requests | Covered | Clean > Feature ideas |
| | **Feature selection**: mutual information, F-test, random forest, Lasso, recursive elimination, duplicate and constant detection | Covered | Analyze > Feature selection |
| | **Dimensionality reduction**: PCA, Kernel PCA, Truncated SVD, ICA, Factor analysis, LDA, t-SNE, UMAP, Isomap; scree, 2D/3D maps, loadings, biplot, component matrix; add components as columns; PCA inside the model | Covered | Analyze > Dimensionality reduction, Build > Advanced |
| 8 | **Prepare for modelling**: encoding, scaling, imbalance (class weights, oversampling, SMOTE), leakage detection, train/test split, no leakage from preprocessing | Covered | Build (all inside the pipeline) |
| 9 | **Model**: classification (11 algorithms incl. SVM), regression (11), clustering (K-Means, hierarchical, Gaussian mixture, DBSCAN with automatic k), AutoML comparison | Covered | Build |
| | **Time series**: decomposition, stationarity test, autocorrelation, backtested forecasts (ETS, naive, drift, seasonal naive) with intervals | Covered | Analyze > Time series |
| | **Anomaly detection**: Isolation Forest, LOF, robust covariance, with reasons | Covered | Analyze > Anomalies |
| | Deep learning (beyond a small MLP), NLP, computer vision, recommenders, ARIMA/Prophet, stacking/blending, multi-output | **Not covered** | |
| 10 | **Validate**: hold-out test set, stratified k-fold cross-validation, learning curves | Covered | Build, Results |
| | Time-based splits, grouped folds, nested cross-validation | **Not covered** | |
| 11 | **Tune**: Optuna search on cross-validated score, with live trials | Covered | Build > Advanced |
| 12 | **Evaluate**: accuracy, precision, recall, F1, ROC-AUC, MCC, log loss, MAE, MSE, RMSE, R², MAPE, silhouette and more; confusion matrix, ROC, PR, residuals, actual vs predicted; **decision threshold tuning, calibration, lift and gains**; over/under-fitting diagnosis; model comparison | Covered | Results |
| | Fairness / bias audit, significance tests between models, custom cost metrics | **Not covered** | |
| 13 | **Interpret**: permutation importance, SHAP, partial dependence, what-if prediction | Covered | Results > Explain, Deeper checks, Try it |
| | LIME, individual (ICE) curves, counterfactuals | **Not covered** | |
| 14 | **Use the model**: download pipeline (.joblib/.pkl), score a new file and download predictions, prediction playground | Covered | Results |
| | Serve as an API for other apps, drift monitoring, scheduled retraining | **Not covered** | |
| 15 | **Reproduce and report**: seeds, dataset versions, experiment history, MLflow logging, one-click reproduction, full PDF report with your choice of sections and models | Covered | Results, Share |
| | Export the workflow as a Python script or notebook | **Not covered** | A natural next feature |
| 16 | **Accounts**: email sign-in (Brevo), private data per user, delete account | Covered | Sign-in screen |
| | Sharing a dataset between users, roles, audit log | **Not covered** | |

## Summary

Every stage of the classic tabular workflow (acquire, profile, clean, wrangle, explore, test, engineer, select, reduce, model, validate, tune, evaluate, interpret, deploy, report) can be done without code. The gaps are mostly *other kinds of data* (text, images, databases) and *production operations* (serving, monitoring, scheduled retraining).
