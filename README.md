# Student Performance Prediction & Scientific Computing Dashboard

An advanced B.Tech Scientific Computing project that demonstrates all five syllabus units and maps directly to the 11 lab experiments.

## Features
- Streamlit dashboard with dataset overview, EDA, prediction, model evaluation and scientific-computing lab demonstrations.
- Synthetic sample dataset (`data/student_performance.csv`) so the project runs without external data.
- Regression: predict final marks.
- Classification: predict pass/fail.
- Pandas cleaning, NumPy vectorization/linear algebra, SciPy roots/integration/interpolation/ODE/optimization, Matplotlib/Seaborn/Plotly visualizations.
- NetworkX student-support network, multiprocessing demo, profiling, pytest tests and reproducibility controls.

> Educational demo only. Predictions are estimates, not decisions about real students. Do not use this tool to label, punish, rank or deny opportunities to students.

## Setup (Windows)
1. Install Python 3.10+.
2. Open Command Prompt / PowerShell in this folder.
3. Create and activate an environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Launch:
   ```bash
   streamlit run app.py
   ```

## Run tests
```bash
pytest -q
```

## Project structure
```text
Student_Performance_Prediction/
├── app.py
├── requirements.txt
├── README.md
├── data/student_performance.csv
├── src/
│   ├── data_utils.py
│   ├── scientific_methods.py
│   └── modeling.py
├── tests/test_project.py
└── docs/
    ├── experiment_guide.md
    └── viva_questions.md
```

## Dataset
The included CSV is synthetic and generated with a fixed random seed. It contains 500 fictional student records and fields such as attendance, study hours, assignment score, previous marks, sleep hours, participation and final marks. Some missing values and duplicate rows are deliberately included for cleaning demonstrations.

## Model notes
- A train/test split is used to estimate generalization.
- Regression predicts `final_marks`.
- Classification predicts `pass_status` from the other input features.
- The target columns are excluded from model inputs to avoid target leakage.
- The dashboard displays MAE, RMSE, R² and classification accuracy, precision, recall and confusion matrix.
- Results depend on the synthetic dataset and chosen split; do not interpret them as validated educational assessments.

## Reproducibility
The random seed defaults to 42. Keep it fixed to reproduce the sample split and model results. The dataset generator is included in `src/data_utils.py`.
