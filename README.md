# Equipment Failure Prediction System

A machine learning system to predict industrial equipment failure probability.

## Model
- Algorithm: XGBoost
- Dataset: AI4I 2020 Predictive Maintenance
- Recall: 84%

## Features
- Air Temperature (K)
- Process Temperature (K)
- Rotational Speed (RPM)
- Torque (Nm)
- Tool Wear (min)

## Run
```
pip install -r requirements.txt
python -m streamlit run dashboard.py
```