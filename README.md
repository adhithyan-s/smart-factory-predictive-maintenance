## Smart Factory Predictive Maintenance System

## Problem Statement

Unplanned machine failures in manufacturin plants cause:
- production downtime
- delivery delays
- expensive emergency repairs

Traditional maintenance is either:
- reactive (after breakdown)
- or scheduled (wastes usable machine life)

This project builds a data-driven predictive maintenance system that:
- monitors machine sensor data
- detects degradation patterns
- predicts failures up to 24 hours in advace

## Business Objective

Develop a machine learning system that:
- predicts upcoming machine failures
- prioritizes early detection (high recall)
- supports condition-based maintenance strategies

This enables factories to:
- reduce downtime
- plan maintenance proactively
- optimize spare part inventory

## Data Simulation

Since real factory sensor datasets are often confidential, realistic machine data was simulated.

Each machine contains:
- temperature
- vibration
- pressure
- power consumption
- degradation index

Simulation includes:
- gradual degradation over time
- increasing sensor variability
- failure events when degradation exceeds threshold

This simulates real-world wear-and-tear behaviour observed in industrial equipment.

## Machine Learning Pipeline

1. Data Simulation
2. Exploratory Data Analysis (EDA)
3. Label Engineering (failure within next 24 hours)
4. Feature Engineering
5. Machine-wise Train/Test Split
6. Model Training
7. Threshold Optimization
8. Model Interpretation

## Label Engineering

Raw faiure events only indicate when machines alreadt failed.

To enable early detection, a binary label was created:

Label = 1
- if machine will fail within next 24 hours
Label = 0
- otherwise

This converts the problem into an early-warning classification task, enabling proactive maintenance decisions.

## Models Trained

- Logistic Regression (baseline)
- Random Forest (main model)

Evaluation focused on:
- Recall (failure detection rate)
- ROC-AUC (overall classification quality)

Why recall matters:
Missing a failure leads to production loss, while false alarms only cause additional inspections.

## Threshold Optimization

Instead of using default probability threshold (0.5), precision-recall tradeoffs were analyzed.

Threshold was selected to achieve:
- Recall >= 85%

This ensures most failures are detected early, aligning with real-worl maintenance priorities.

## Model Interpretation

Random Forest feature importance was used to identify key failure indicators.

Top contributors:
- pressure
- temperature
- vibration

Sensor behaviour analysis confirmed:
- gradual increase in sensor readings prior to failure
- strong correlation with degradation patterns

This validates the feasibility of sensor-driven predictive maintenance systems.

## Key Visualizations

### Feature Correlation Matrix
![Correlation](reports/figures/correlation-matrix.png)

### Sensor Behavior Before Failure
![Sensor Trend](reports/figures/sensor-trend.png)

### Precision-Recall vs Threshold
![Threshold Curve](reports/figures/precision-recall-vs-threshold.png)

## Dashboard

Built using Streamlit, providing:
- interactive machine selection
- dynamic charts
- real-time risk scoring
- expandable data tables

## Screenshots

### Overview
![Overview](assets/screenshots/dashboard_overview.png)

### Maintenance Priority List
![Priority List](assets/screenshots/maintenance-priority-list.png)

### Model Explainability
![Risk Machines](assets/screenshots/model-explainability.png)

### Machine Sensor Trends & Risk
![Sensor Trend](assets/screenshots/sensor-trends-and-risk.png)

## Tech Stack

- Python 
- Pandas, Numpy
- Scikit-learn
- Matplotlib, Seaborn
- Joblib
- Jupyter Notebook
- Streamlit

## How to run locally

### 1. Clone Repository

```
git clone https://github.com/adhithyan-s/smart-factory-predictive-maintenance
cd smart-factory-predictive-maintenance
```

### 2. Install Dependencies

```
pip install -r requirements.txt
```

### 3. Run Dashboard

```
streamlit run app.py
```

### 4. Open browser at:

```
http://localhost:8501
```