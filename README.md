# HVAC Failure Prediction using Machine Learning

This project predicts **HVAC machine failures in the next 24 hours** using machine learning techniques. By providing input data such as **power, torque, run-time hours, and other sensor readings**, the system predicts whether the machine is likely to fail. If no failure is predicted, it indicates the machine is operating normally. The system also provides the **probability or chance of failure** to help with informed decision-making.

To handle data imbalance, **SMOTE (Synthetic Minority Oversampling Technique)** was applied during preprocessing. Multiple machine learning models were trained, including **Random Forest, AdaBoost, and XGBoost**, to improve prediction accuracy. The best-performing model achieved around **78% accuracy** in detecting both normal and failure conditions.

## Features
- Predicts potential HVAC machine failures within 24 hours  
- Accepts multiple input parameters: power, torque, run-time hours, etc.  
- Handles imbalanced data using SMOTE  
- Trained with multiple models for better accuracy (Random Forest, AdaBoost, XGBoost)  
- Displays machine status (normal or failure) along with failure probability  

## Goal
The main goal of this project is to enable **proactive maintenance** of HVAC systems, reduce downtime, and minimize maintenance costs by predicting failures in advance.
