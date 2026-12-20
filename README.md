DAR_Project/
│
├── data/
│   └── adaptive_regression_sales_50000.csv
│
├── 01_dataset_analysis.ipynb
├── 02_eda.ipynb
├── 03_baseline_models.ipynb
├── 04_gnn_module.ipynb
├── 05_q_learning_controller.ipynb
├── 06_adaptive_regression.ipynb
├── 07_complete_dar_experiments.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── graph_builder.py
│   ├── gnn_model.py
│   ├── concept_drift.py
│   ├── pattern_memory.py
│   ├── q_learning_controller.py
│   ├── adaptive_regression.py
│   ├── online_learning.py
│   ├── evaluation.py
│   └── visualization.py
│
├── models/
│   ├── gnn/
│   ├── reinforcement_learning/
│   └── regression/
│
├── artifacts/
│   ├── graphs/
│   ├── embeddings/
│   ├── pattern_memory/
│   ├── scalers/
│   └── encoders/
│
├── results/
│   ├── metrics/
│   ├── predictions/
│   ├── plots/
│   └── experiments/
│
├── configs/
├── tests/
├── requirements.txt
└── README.md
