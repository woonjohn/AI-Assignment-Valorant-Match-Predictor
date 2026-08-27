**🎮 Valorant Tactical Predictor & Match Forecasting System**

📌 Project Overview
The Valorant Tactical Predictor is a machine learning-powered decision support system designed to forecast match outcomes based on team compositions, map selection, and historical meta-statistics. Built using Streamlit, this application goes beyond standard classification by integrating an Explainable AI (XAI) module to visually deconstruct the mathematical reasoning behind each prediction.

This project bridges raw statistical machine learning with domain-specific tactical knowledge to provide actionable draft insights.

👥 Team Members

Goh Yi Jun - [25WMR08299]

Woon Ming Han - [25WMR08388]

✨ Key Features
🤖 Multi-Paradigm Match Forecasting: Predicts the winning team using four distinct machine learning models (XGBoost, Logistic Regression, etc.) trained on historical pick/win rates.

🧠 Explainable AI (XAI) Dashboard: Features a custom perturbation-based explainer (ablation study) that breaks down exactly what factors pushed the needle, isolating the statistical value of individual agents and meta score differentials.

🛡️ AI Draft Coach: Automatically evaluates drafts for structural integrity, alerting users to missing critical roles (Controllers, Sentinels) and identifying high-value pro-meta synergies.

✨ Intelligent Auto-Suggest: Recommends the optimal 5th pick for an incomplete draft by filtering for missing tactical roles and mathematically simulating which agent yields the highest win probability.

⚡ Rapid Draft UI: A highly responsive user interface featuring 1-click agent auto-accept, smart search filtering, and state-persistent draft clearing/undo controls.

📂 Repository Structure

Plaintext

├── app.py                   # Main Streamlit application script

├── requirements.txt         # Python dependencies

├── agents_pick_rates.csv    # Core dataset containing historical map and agent statistics

├── scaler.pkl               # Pre-fitted data scaler for model inputs

├── model_xgboost.pkl        # Serialized XGBoost model artifact

├── model_logreg.pkl         # Serialized Logistic Regression model artifact

├── assets/                  # Directory containing all UI assets

│   ├── agents/              # Transparent agent avatars

│   ├── roles/               # Role icons

│   ├── minimaps/            # Map layouts

│   └── banners/             # Map loading screen banners

└── README.md                # Project documentation

📊 Data Integration & Model Notes

Feature Engineering: The models rely heavily on one-hot encoding for agent presence and a dynamically calculated "Meta Score" derived from global pick rates per map.

XAI Perturbation Logic: The Explainer mathematically deducts an agent's individual pick rate from the team's total composition score before applying the scaler, protecting the model's boundary logic while accurately simulating feature loss.
