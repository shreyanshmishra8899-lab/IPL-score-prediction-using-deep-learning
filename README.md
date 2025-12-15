# 🏏 Cricket Score Prediction and In-Game Analysis

This repository contains the code and analysis for predicting cricket match scores (specifically the total runs in an innings) and performing real-time, over-by-over analysis using machine learning and deep learning models. The entire project is documented in the `task4 (1).ipynb` Jupyter Notebook.

## 🚀 Project Overview

The core objective of this project is to develop robust models for predicting cricket scores based on ball-by-ball and over-by-over data.

1.  **Benchmarking:** Evaluate the performance of 10 traditional machine learning models (KNN, Random Forest, XGBoost, etc.) to predict the final innings score.
2.  **Deep Learning (LSTM):** Implement a Long Short-Term Memory (LSTM) network to model the sequential nature of a cricket innings, predicting the final score based on a sequence of the last 10 overs.
3.  **Optimization:** Use `KerasTuner` to perform hyperparameter optimization on the LSTM architecture.
4.  **In-Game Prediction:** Re-engineer the problem to predict the runs scored in the *next* over, providing a dynamic metric for live match analysis.

## 💾 Repository Structure
## 🛠️ Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
    cd your-repo-name
    ```
2.  **Install dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    # Create and activate environment
    python -m venv venv
    source venv/bin/activate
    
    # Install packages
    pip install -r requirements.txt
    ```
3.  **Run the Notebook:**
    Ensure your dataset is placed in the `data/` folder, then open `task4 (1).ipynb` and execute the cells.

## 📊 Key Results and Model Performance

### Final Score Prediction Benchmark

Ten models were trained for the final innings score prediction using Mean Absolute Error (MAE) and R-squared ($R^2$).

| Model | MAE (Mean Absolute Error) | $R^2$ (Coefficient of Determination) |
| :--- | :--- | :--- |
| **KNN** | **2.48** | **0.9239** |
| **Random Forest** | **4.44** | **0.9114** |
| XGBoost | 8.39 | 0.8233 |
| SVR | 9.85 | 0.7035 |
| LightGBM | 10.69 | 0.7476 |
| Linear Regression | 14.42 | 0.5541 |
| *... (Other models)* | *...* | *...* |

**Best Performance:** KNN and Random Forest models provided the lowest MAE for predicting the total score.

### Deep Learning (LSTM) Analysis

The LSTM model was implemented using sequences of the last 10 overs. Techniques used included:
* **Sequence Creation:** Reshaping data into (samples, 10 timesteps, features).
* **Oversampling:** Applying **SMOTE** to the training data to balance the number of innings.
* **Tuning:** KerasTuner was used, achieving an optimal validation MAE (loss) around **7.84**.

### Next-Over Run Prediction

The final task pivoted to predicting the runs scored in the *next* over. This regression task yielded an initial validation MAE of approximately **39.44**, indicating it is a more complex problem requiring additional granular feature engineering (e.g., specific batsman/bowler form).
