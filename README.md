# Urban Bus Delay Prediction and Operational Optimization Using Explainable Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-blue)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)

## Project Overview

This project develops an explainable, data-driven framework for predicting urban bus delays and supporting operational decision-making within the public transportation network of Genoa, Italy (AMT – Azienda Mobilità e Trasporti).

Originally developed as an MSc thesis at the University of Macedonia in November 2025, this repository presents a refined implementation completed in December 2026.

The project combines large-scale operational data processing, exploratory data analysis, geospatial analytics, machine learning, deep learning, graph-based learning and explainable artificial intelligence.

## Research Objectives

- Predict stop-level bus delays using operational, temporal, spatial and meteorological features.
- Compare traditional statistical baselines, tree-based ensembles, recurrent neural networks and graph-enhanced architectures.
- Minimize temporal and target leakage through chronological evaluation and training-only preprocessing.
- Identify important predictors of bus delays using explainable machine learning.
- Support evidence-based recommendations for public transportation reliability and operational planning.

## Dataset

The study integrates three primary data sources:

- **Automatic Vehicle Location (AVL):** Operational bus event records from AMT Genoa.
- **General Transit Feed Specification (GTFS):** Stop identifiers, geographical coordinates and transportation metadata.
- **Open-Meteo:** Historical meteorological observations.

### Dataset Overview

| Attribute | Revised dataset |
|---|---:|
| Study period | 15 September – 16 October 2023 |
| Raw AVL records | 7,677,380 |
| Processed operational events | 5,968,781 |
| Unique buses | 625 |
| Unique Path IDs | 606 |
| Unique AMT stop codes | 2,450 |
| Recorded passenger movements | 11,188,557 |
| Selected route directions | 3 |

Passenger movements represent recorded boardings and alightings rather than unique passengers.

The original operational dataset is not distributed with this repository.

## Selected Routes

Three route directions were selected to investigate different operational conditions, delay distributions and spatial characteristics.

| Route | Direction |
|---|---|
| Route 1 | DANTE → ROTONDA |
| Route 2 | S.EUSEBIO → THAON DI REVEL |
| Route 3 | S.F. DA PAOLA → VANNUCCI |

## Methodology

The analytical pipeline consists of:

1. Raw operational data merging and validation.
2. Data cleaning, event harmonization and GTFS integration.
3. Historical weather acquisition and integration.
4. Exploratory and geospatial data analysis.
5. Trip boundary identification and feature engineering.
6. Chronological model training and validation.
7. Hold-out evaluation and model comparison.
8. Explainability and operational interpretation.

### Feature Engineering

The main predictive feature set contains 12 variables.

| Category | Features |
|---|---|
| Operational | Time from departure |
| Temporal | Event_hour, Is_Rush_Hour, Is_Weekend |
| Historical delay | Lag_1_Delay, Lag_2_Delay, LagMean_3, LagStd_3 |
| Spatial | Route_Progress, Beeline_Dist_From_Prev_m |
| Meteorological | Is_Windy, Is_Raining |

The Historical Average baseline uses a separate historical aggregation approach.

High-cardinality identifiers and leakage-prone target aggregates are excluded from the common predictive feature set.

### Evaluation Protocol

- Chronological development and hold-out partitions.
- Common hold-out start date: 10 October 2023.
- Operational events retained for historical feature construction.
- Training and evaluation targets restricted to eligible scheduled and unscheduled stop events.
- Training-derived preprocessing parameters and target caps.
- Fold-wise preprocessing and target capping during time-series cross-validation where applicable.
- Six-event input windows for sequential models.
- Evaluation using MAE, MSE, RMSE and R².

Negative delays are clipped to zero, and extreme positive targets are capped using the training-derived 99th percentile. Reported predictive metrics therefore describe performance on the transformed delay target.

## Implemented Models

| Model | Approach |
|---|---|
| Historical Average (HA) | Statistical baseline |
| Linear Regression | Interpretable regression |
| Random Forest | Bagging-based ensemble |
| XGBoost | Gradient-boosted decision trees |
| LSTM | Sequential deep learning |
| Graph-Enhanced GRU | Graph convolution and recurrent learning |

### Graph-Enhanced GRU

The graph-enhanced architecture combines:

- A stop-level graph constructed from observed consecutive stop transitions.
- Graph Convolutional Networks (GCNs) for learning spatial node representations.
- Gated Recurrent Units (GRUs) for capturing temporal dependencies.
- Quantile-based regression for delay prediction.

This architecture investigates the integration of spatial representations and sequential operational information.

## Experimental Results

The following results correspond to the revised December 2026 implementation, rather than the original thesis experiments.

### Mean Absolute Error (MAE)

All values are expressed in seconds. Lower values indicate better predictive performance.

| Model | Route 1 | Route 2 | Route 3 | Mean MAE |
|---|---:|---:|---:|---:|
| Historical Average | 82.24 | 145.87 | 126.83 | 118.31 |
| Linear Regression | 46.05 | 36.15 | 72.22 | 51.47 |
| Random Forest | 31.07 | 34.00 | 52.06 | 39.05 |
| XGBoost | 24.49 | **21.43** | **37.28** | **27.73** |
| LSTM | **22.27** | 23.67 | 45.39 | 30.44 |
| Graph-Enhanced GRU | 29.25 | 36.05 | 53.31 | 39.54 |

Mean MAE represents the unweighted average of the three route-level MAE scores.

![MAE Comparison](results/models/comparison/06_mae_heatmap.png)

### Best-Performing Models by Route

| Route | Best model by MAE | MAE (s) | RMSE (s) | R² | MAE reduction vs. HA |
|---|---|---:|---:|---:|---:|
| Route 1 | LSTM | 22.27 | 33.88 | 0.8871 | 72.92% |
| Route 2 | XGBoost | 21.43 | 39.63 | 0.9598 | 85.31% |
| Route 3 | XGBoost | 37.28 | 59.13 | 0.8886 | 70.61% |

![MAE Improvement](results/models/comparison/05_mae_improvement.png)

### Key Findings

- XGBoost achieved the lowest mean route-level MAE of 27.73 seconds.
- LSTM achieved the lowest MAE on Route 1.
- The best-performing models reduced MAE by approximately 71–85% relative to the Historical Average baseline.
- All five learning-based models outperformed the Historical Average baseline across the three selected routes.
- Graph-Enhanced GRU demonstrated competitive performance, although it did not consistently outperform tree-based or standalone sequential architectures.

Sequential models evaluated 2,362 hold-out observations, compared with 2,366 for the tabular models, representing approximately 99.83% relative evaluation coverage. Consequently, comparisons are based on reported route-level metrics rather than a strictly identical observation-level evaluation set.

## Explainable Machine Learning

Model interpretation is an integral component of the project.

The implemented explainability techniques include:

- Linear regression coefficient analysis.
- Random Forest impurity-based feature importance.
- SHAP global feature importance.
- SHAP summary and local contribution visualizations.
- Temporal SHAP analysis for sequential models.
- Graph embedding importance analysis.
- GNNExplainer for the GCN pretraining component.

These techniques support the investigation of model behavior and predictive associations. Feature importance should not be interpreted as evidence of causal relationships.

### XGBoost SHAP Feature Importance

![XGBoost SHAP Feature Importance](results/models/XGBOOST/ROUTE_1/05_shap_importance.png)

Global SHAP feature importance for XGBoost on Route 1,
illustrating the relative contribution of predictive features.

## Exploratory Data Analysis

The project includes extensive exploratory analysis of:

- Dataset composition and data quality.
- Operational event distributions.
- Route selection and operational statistics.
- Delay distributions and temporal patterns.
- Passenger movements and occupancy.
- Weather-related delay patterns.
- Feature correlations.
- Geospatial stop and route characteristics.
- Sequential model coverage.

The corresponding figures and statistical summaries are organized within the `results/eda/` and `results/diagnostics/` directories.

### Geospatial Analysis of Bus Delays

![Network Average Delay](results/eda/maps/network/01_network_average_delay.png)

Spatial distribution of average bus delays across the AMT Genoa
transportation network, highlighting geographical patterns
and potential operational delay hotspots.

## Repository Structure

```text
urban-bus-delay-prediction/
│
├── build_weather_dataset.py
├── bus_data_cleaning_and_mapping.py
├── merge_raw_bus_data.py
│
├── data_size_scope_checks.py
├── delay_analysis.py
├── delay_feature_correlation.py
├── event_types_analysis.py
├── passenger_analysis.py
├── route_selection_and_analysis.py
├── weather_analysis.py
├── network_maps.py
├── route_maps.py
│
├── feature_leakage_audit.py
├── sequence_coverage_diagnostics.py
│
├── historical_average_baseline.py
├── linear_regression.py
├── random_forest.py
├── xgboost_delay_prediction.py
├── lstm_delay_prediction.py
├── graph_enhanced_gru.py
├── model_comparison.py
│
├── results/
│   ├── diagnostics/
│   ├── eda/
│   └── models/
│       ├── HA/
│       ├── LINEAR/
│       ├── RANDOM_FOREST/
│       ├── XGBOOST/
│       ├── LSTM/
│       ├── GRAPH_GRU/
│       └── comparison/
│
├── requirements.txt
├── CHANGELOG.md
├── README.md
├── .gitattributes
└── .gitignore
```

## Technologies and Libraries

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Graph learning | PyTorch Geometric, NetworkX |
| Explainability | SHAP, GNNExplainer |
| Visualization | Matplotlib, Seaborn |
| Geospatial analysis | GeoPandas, Contextily |
| External data integration | Requests, Open-Meteo API |
| Version control | Git, GitHub |

## Installation

Clone the repository:

```bash
git clone https://github.com/nikkunit01/urban-bus-delay-prediction.git
cd urban-bus-delay-prediction
```

Install the required dependencies in a dedicated Python environment:

```bash
pip install -r requirements.txt
```

The original deep learning experiments used a CUDA-enabled PyTorch environment. PyTorch installation may require platform-specific configuration depending on the available hardware and CUDA version.

## Reproducibility and Data Availability

The repository provides the research implementation, evaluation methodology, selected experimental outputs and supporting documentation.

The original AVL dataset and associated operational input files are not included due to data access and redistribution considerations.

Full reproduction of the preprocessing and model-training experiments requires access to the original input data or compatible datasets.

The preprocessing pipeline was specifically developed for the AMT Genoa dataset. Adaptation to other transportation networks may require modifications to input schemas, event definitions, stop mappings and trip identification logic.

The model comparison can be regenerated independently from the included evaluation summaries:

```bash
python model_comparison.py
```

## Post-Thesis Refinements

The December 2026 implementation introduces methodological and organizational improvements to the original November 2025 thesis project, including:

- Revised data preprocessing and validation.
- Corrected weather units and meteorological feature construction.
- Improved trip boundary identification.
- More consistent chronological evaluation.
- Refined training-only preprocessing and target capping.
- Sequential window coverage diagnostics.
- Updated model training and explainability outputs.
- Standardized evaluation metrics and result organization.
- Improved documentation and repository structure.

The original academic thesis remains unchanged. This repository represents a subsequent refinement of its computational implementation.

Detailed modifications are documented in [CHANGELOG.md](CHANGELOG.md).

## Limitations

- The study covers approximately one month of operational data from a single transportation network.
- Predictive experiments focus on three selected route directions.
- Missing delay observations restrict the available supervised learning samples.
- Trip boundaries are inferred from operational event information.
- Historical delay features require previously observed delay measurements.
- Retrospective weather observations do not constitute a validated real-time weather forecasting pipeline.
- Sequential window selection was informed by coverage diagnostics on the available dataset.
- Model performance is evaluated on capped, nonnegative delay targets.
- No controlled graph ablation experiment was conducted to isolate the contribution of graph embeddings.
- The implementation is a research prototype rather than a production-ready real-time prediction system.

## Academic Background

This project is based on the MSc thesis:

**Urban Bus Delay Prediction and Operational Optimization Using Explainable Machine Learning**

**Author:** Nikolaos Kechagias  
**Institution:** University of Macedonia, Thessaloniki, Greece  
**Programme:** MSc in Business Analytics and Data Science  
**Original thesis:** November 2025  
**Repository refinement:** December 2026

### Citation

Kechagias, N. (2025). *Urban Bus Delay Prediction and
Operational Optimization Using Explainable Machine Learning*.
Master's thesis, University of Macedonia, Thessaloniki, Greece.

[Read the original MSc thesis — University of Macedonia Repository](http://dspace.lib.uom.gr/handle/2159/34004)

## Acknowledgements

I would like to acknowledge Professor Konstantinos Tarampanis for supervising the original MSc thesis, Assistant Professor Evangelos Kalampokis and Dr. Petros Brimos for their research guidance and support.

Acknowledgement is also extended to the providers of the operational transportation data and the open-source tools and meteorological services used throughout the research.

## Author

**Nikolaos Kechagias**

MSc in Business Analytics and Data Science  
BSc in Economics  
University of Macedonia

Research interests: Data Analytics, Machine Learning, Explainable AI, Deep Learning and Intelligent Transportation Systems.