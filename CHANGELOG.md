# Changelog

This document records the methodological, computational and organizational changes introduced after the completion of the original MSc thesis, *Urban Bus Delay Prediction and Operational Optimization Using Explainable Machine Learning*, submitted to the University of Macedonia in November 2025.

The original academic thesis remains unchanged. This repository represents a subsequent refinement of its computational implementation.

## [1.0.0] — December 2026

### Overview

The first repository release consolidates the original research into a structured, documented and methodologically refined implementation.

The primary objectives of this revision were to improve data integrity, strengthen temporal leakage safeguards, standardize model evaluation, enhance interpretability and improve research transparency.

### 1. Raw Data Integration

- Reorganized the raw operational data merging pipeline.
- Introduced input schema and column-count validation.
- Improved timestamp parsing and chronological ordering.
- Added source-file tracking for operational records.
- Introduced duplicate-record diagnostics without automatically removing potentially valid operational events.
- Added merge summaries and input validation reports.
- Introduced safeguards against accidental overwriting of existing datasets.

### 2. Data Cleaning and Preprocessing

- Refactored the shared data cleaning and feature engineering module.
- Improved operational event filtering and data type consistency.
- Improved integration of AMT stop identifiers, GTFS information and route mappings.
- Strengthened missing-value handling.
- Preserved operational events with missing delay targets where they provide historical context.
- Removed inappropriate default values for missing weather observations.
- Introduced additional dataset integrity and coverage checks.
- Standardized preprocessing procedures across predictive models.

The revised processed dataset contains 5,968,781 operational events, compared with approximately 5.56 million events reported in the original thesis.

These figures correspond to different preprocessing implementations and should not be interpreted as directly equivalent dataset populations.

### 3. Weather Data Corrections

The historical weather acquisition and integration pipeline was revised to correct measurement-unit inconsistencies and improve meteorological feature construction.

#### Wind Speed

- Identified an inconsistency between the assumed wind speed units and the units returned by the original weather API requests.
- Explicitly requested wind speed measurements in metres per second.
- Introduced validation of the returned measurement units.
- Revised the windy-condition threshold to 5.5 m/s, corresponding to the lower boundary of Beaufort force 4 (moderate breeze).
- Reconstructed the `Is_Windy` feature using the corrected measurements and threshold.

The revised threshold was selected using a meteorological definition rather than predictive model performance.

#### Precipitation and Weather Conditions

- Improved the temporal alignment of hourly weather observations with the 30-minute weather dataset.
- Removed linear interpolation of categorical weather codes.
- Preserved precipitation measurements as preceding-hour weather context rather than treating interpolated values as independent precipitation measurements.
- Improved categorical weather condition mapping.
- Distinguished overcast conditions from other cloud-cover categories.
- Preserved missing weather values instead of assigning artificial default conditions.

#### Weather Integration

- Added many-to-one merge validation.
- Verified weather timestamp coverage across 7,677,380 raw AVL records.
- Retained retrospective nearest-interval weather matching.
- Regenerated weather-related exploratory analyses using the corrected meteorological dataset.

Weather-related statistics from the revised implementation may differ from those reported in the original thesis.

### 4. Trip Boundary Identification

Improved the identification of individual operational trips using multiple available indicators:

- Bus identifier.
- Block identifier.
- Calendar date.
- Terminal departure events.
- Trip sequence changes.
- Resets in elapsed time since departure.
- Extended inactivity gaps.

These improvements reduce the risk of combining unrelated operational events into the same historical sequence.

Trip boundaries remain inferred from operational records rather than independently verified against complete scheduled trip identifiers.

### 5. Feature Engineering and Leakage Prevention

Strengthened the temporal consistency of the feature engineering pipeline.

- Constructed historical delay features using preceding available observations.
- Preserved chronological event ordering within inferred trips.
- Prevented historical feature construction from crossing inferred trip boundaries.
- Excluded target-derived aggregate features that could introduce leakage.
- Introduced training-only estimation of route-dependent preprocessing parameters.
- Introduced training-only estimation of applicable missing-value imputation parameters.
- Improved consistency between development and hold-out feature construction.
- Added dedicated feature leakage diagnostics.

#### Final Predictive Feature Set

The revised common feature set consists of:

1. Time from departure.
2. Event_hour.
3. Is_Rush_Hour.
4. Is_Weekend.
5. Is_Windy.
6. Is_Raining.
7. Lag_1_Delay.
8. Lag_2_Delay.
9. Route_Progress.
10. Beeline_Dist_From_Prev_m.
11. LagMean_3.
12. LagStd_3.

The Historical Average baseline retains its separate historical aggregation methodology.

### 6. Target Definition and Evaluation Protocol

Standardized the supervised prediction task across the implemented models.

- Restricted supervised training and evaluation to eligible scheduled and unscheduled stop events with valid delay targets.
- Retained other operational events for historical feature construction.
- Applied a common chronological hold-out start date of 10 October 2023.
- Treated negative delays as zero for the predictive modelling task.
- Applied training-derived 99th-percentile target capping.
- Strengthened fold-specific target capping during applicable time-series cross-validation procedures.
- Improved consistency in the population used to estimate target caps.
- Standardized the reporting of MAE, MSE, RMSE and R².
- Added absolute error percentile reporting.
- Introduced evaluation coverage reporting.

The resulting evaluation metrics describe predictive performance on capped, nonnegative delay targets rather than unrestricted signed schedule deviations.

### 7. Historical Average Baseline

- Standardized chronological training and hold-out evaluation.
- Improved historical aggregation using stop, hour and weekend information.
- Introduced explicit fallback strategies for unavailable historical combinations.
- Applied consistent target eligibility and target transformation procedures.
- Added fallback usage diagnostics.
- Standardized baseline evaluation outputs.

### 8. Linear Regression

- Standardized the common predictive feature set.
- Improved training-only numerical feature scaling.
- Preserved binary feature indicators without unnecessary standardization.
- Improved missing-value handling.
- Added feature diagnostics and regression coefficient reporting.
- Standardized prediction error visualizations and evaluation summaries.

### 9. Random Forest

- Refined chronological hyperparameter selection.
- Strengthened fold-wise preprocessing and target capping.
- Improved missing-value handling and missingness indicators.
- Added cross-validation and hyperparameter search summaries.
- Improved learning curve diagnostics.
- Extended feature importance and SHAP-based interpretation.
- Standardized evaluation metrics and error distribution reporting.

### 10. XGBoost

- Refined chronological hyperparameter optimization.
- Strengthened fold-wise feature engineering and preprocessing.
- Revised target capping procedures to improve consistency with the common evaluation framework.
- Improved learning curve and cross-validation reporting.
- Standardized SHAP importance and summary visualizations.
- Updated the final route-level evaluation results following the December 2026 methodological corrections.

### 11. Sequential Model Coverage Diagnostics

Introduced a dedicated diagnostic pipeline to investigate the relationship between sequence length, trip structure and supervised sample availability.

The diagnostics examine:

- Trip lengths.
- Target positions within operational sequences.
- Training and hold-out sample coverage.
- Stop-level coverage.
- Trip boundary characteristics.
- Sensitivity to alternative sequence lengths.

The sequence length was revised from eight to six operational events.

| Coverage metric | Eight-event window | Six-event window |
|---|---:|---:|
| Eligible training samples retained | 9,245 | 9,800 |
| Eligible hold-out samples retained | 2,216 | 2,362 |
| Hold-out coverage | 93.66% | 99.83% |

The six-event configuration substantially improves sample coverage while preserving sequential operational context.

This decision was informed by coverage diagnostics that included the available hold-out data. Consequently, it represents a post-thesis methodological refinement rather than an independently confirmed sequence-length selection.

### 12. Long Short-Term Memory (LSTM)

- Adopted the revised six-event sequence configuration.
- Improved chronological sequence construction.
- Standardized the common predictive feature set.
- Strengthened training-only preprocessing and target transformation.
- Introduced separate chronological validation for model selection.
- Improved early stopping and learning-rate scheduling procedures.
- Introduced final model refitting using the selected training configuration.
- Added training history and sequence coverage reporting.
- Extended temporal SHAP analysis.
- Standardized model evaluation outputs.

### 13. Graph-Enhanced GRU

- Retained the Graph Convolutional Network and Gated Recurrent Unit architecture associated with the original research.
- Improved graph construction using observed consecutive stop transitions.
- Strengthened training-only graph construction and node representation learning.
- Improved handling of unavailable or unseen stop representations.
- Integrated learned graph embeddings with the revised common predictive features.
- Adopted the six-event sequential configuration.
- Refined quantile-based training and chronological validation.
- Introduced additional graph structure and training diagnostics.
- Extended graph embedding interpretation using PCA and SHAP.
- Improved GNNExplainer reporting and corridor visualizations.
- Standardized evaluation and sequence coverage reporting.

The graph-enhanced model is evaluated as a hybrid predictive architecture. No controlled graph-component ablation was conducted, and its performance should not be interpreted as isolated evidence of the contribution of graph embeddings.

GNNExplainer outputs describe the GCN pretraining component rather than the complete hybrid prediction model.

### 14. Exploratory Data Analysis

Reorganized and extended the exploratory analysis pipeline.

- Updated dataset size and scope reporting.
- Improved operational event type analysis.
- Refined temporal delay distributions.
- Updated route selection and route-level statistics.
- Distinguished recorded passenger movements from vehicle occupancy.
- Improved passenger movement and occupancy diagnostics.
- Regenerated weather-related analyses following meteorological corrections.
- Updated Pearson and Spearman feature correlation reporting.
- Standardized statistical tables and visualization outputs.

Correlation and weather-related analyses are interpreted as descriptive associations rather than causal effects.

### 15. Geospatial Analysis

- Improved stop-level geographical aggregation.
- Standardized the use of AMT stop identifiers.
- Improved geographical coordinate and stop-name consistency.
- Introduced minimum observation requirements for stop-level delay visualization.
- Applied percentile-based colour scale limits to improve visualization readability.
- Updated network-level delay maps.
- Updated passenger movement intensity maps.
- Improved route-specific geographical visualizations.
- Added supporting spatial statistics and stop-level summaries.

### 16. Model Comparison

Introduced a standardized comparison framework covering six predictive approaches across three selected route directions.

The comparison pipeline:

- Reads saved model evaluation summaries.
- Standardizes model and route identifiers.
- Validates the availability of required evaluation metrics.
- Calculates model rankings by route.
- Calculates improvement relative to the Historical Average baseline.
- Reports evaluation coverage.
- Produces cross-route descriptive performance summaries.
- Generates comparison figures and heatmaps without retraining the models.

#### Final Mean Absolute Error

| Model | Route 1 | Route 2 | Route 3 | Mean MAE (s) |
|---|---:|---:|---:|---:|
| Historical Average | 82.24 | 145.87 | 126.83 | 118.31 |
| Linear Regression | 46.05 | 36.15 | 72.22 | 51.47 |
| Random Forest | 31.07 | 34.00 | 52.06 | 39.05 |
| XGBoost | 24.49 | 21.43 | 37.28 | 27.73 |
| LSTM | 22.27 | 23.67 | 45.39 | 30.44 |
| Graph-Enhanced GRU | 29.25 | 36.05 | 53.31 | 39.54 |

Mean MAE represents an unweighted average of the three route-level scores.

The sequential models evaluate 2,362 hold-out observations, compared with 2,366 for the tabular models. Comparisons therefore use reported route-level metrics rather than a strictly identical observation-level evaluation set.

### 17. Repository Organization

- Standardized Python script filenames using lowercase snake_case conventions.
- Corrected local module import capitalization for cross-platform compatibility.
- Consolidated the retained research scripts into a structured repository.
- Organized diagnostic, exploratory and model evaluation outputs.
- Excluded legacy and exploratory implementations from the main repository.
- Introduced consistent result directory conventions.
- Added a project-specific `.gitignore`.
- Added `requirements.txt` containing the identified direct Python dependencies.
- Added comprehensive project documentation in `README.md`.
- Added a link to the original academic thesis.
- Added this changelog to document the post-thesis revisions.

### 18. Data Availability and Publication

The repository is designed to present the research implementation and selected experimental outputs without redistributing the original operational dataset.

The repository excludes:

- Raw operational data.
- Processed operational datasets.
- Restricted supporting input files.
- Individual hold-out prediction exports.
- Selected observation-level SHAP examples.
- Selected local explanation outputs.
- Trained model weights.
- Temporary files and local development artifacts.

Publication of research outputs remains subject to applicable data access and redistribution permissions.

### 19. Remaining Limitations

The revised implementation retains several methodological and practical limitations:

- Limited observation period and geographical scope.
- Restricted supervised sample availability due to missing delay measurements.
- Inferred trip boundaries and estimated route progress.
- Dependence on previously observed operational delays.
- Retrospective weather integration.
- Evaluation on transformed delay targets.
- Slight differences in evaluation coverage between model families.
- Post-hoc sequence-length refinement.
- Sparse graph node-level supervision.
- Absence of controlled graph-component ablation.
- Absence of independent real-time operational validation.
- Full reproducibility dependent on authorized access to the original input data.
- Clean-environment dependency installation not independently validated.

The revised implementation remains a research prototype and does not constitute a validated production deployment.

---

## Original Academic Version — November 2025

The original MSc thesis established the research framework for urban bus delay prediction using AMT Genoa operational data, exploratory analysis, machine learning, sequential deep learning, graph-based modelling and explainable artificial intelligence.

The original thesis remains the authoritative record of the academic work submitted in November 2025.

**Reference**

Kechagias, N. (2025). *Urban Bus Delay Prediction and Operational Optimization Using Explainable Machine Learning*. Master's thesis, University of Macedonia, Thessaloniki, Greece.

[Original MSc thesis — University of Macedonia Repository](http://dspace.lib.uom.gr/handle/2159/34004)

---

## Versioning Policy

Future repository revisions should be documented in this file, distinguishing methodological changes, bug fixes, new functionality and documentation updates.

Changes affecting experimental results should explicitly identify the affected models, datasets and evaluation procedures.