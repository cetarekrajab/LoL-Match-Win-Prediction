# League of Legends High-Diamond Match Win Prediction

## Overview
League of Legends Match Win Prediction is a machine learning binary classification pipeline and interactive web application that predicts match outcomes at the 10-minute mark for high-diamond ranked games (Diamond I to IV).

Using early-game match features—including gold differences, objective controls (Dragons and Rift Heralds), kill/assist spreads, vision scores, and experience differences—the system trains custom binary logistic regression and multi-layer neural network models to evaluate early-game momentum and estimate win probability.

---

## Features
- **Early-Game Predictive Modeling**: Evaluates match outcomes at minute 10 based on 9,879 high-diamond ranked matches.
- **Custom Model Architectures**: Built-in implementations of binary Logistic Regression (L2 regularized) and a Feedforward Neural Network (Single Hidden Layer with Early Stopping).
- **Comprehensive Feature Engineering**: Differential feature extraction capturing net advantage across 14 key match metrics.
- **Rigorous Evaluation Pipeline**: Stratified 5-fold cross-validation with fold-specific median imputation, feature scaling, ROC-AUC evaluation, and decision boundary complexity sweeps.
- **Interactive Flask Web Application**: Real-time win probability predictor web interface taking custom 10-minute game state inputs.
- **Exploratory Data Analysis (EDA)**: Automated script generating feature correlation heatmaps, win-rate distributions, ROC curves, confusion matrices, and loss curves.

---

## Technologies Used
- **Programming Language**: Python 3.12
- **Machine Learning & Math**: NumPy, SciPy, Scikit-learn
- **Data Analysis & Visualization**: Pandas, Matplotlib, Seaborn
- **Web Framework**: Flask
- **Evaluation & Metrics**: ROC-AUC, Log Loss, F1-Score, Confusion Matrices

---

## Project Structure
```text
LoL-Match-Win-Prediction/
│
├── README.md                                    # Project documentation
├── ML_Project_Report.pdf                       # Comprehensive academic ML project report
├── League_of_Legends_Match_Win_Prediction.pptx   # Executive presentation deck
│
├── data/
│   └── high_diamond_ranked_10min.csv           # High-diamond 10-min match dataset (9,879 rows)
│
├── figures/                                     # Generated EDA & evaluation charts
│   ├── 01_class_balance.png
│   ├── 02_histograms.png
│   ├── 03_boxplots_by_outcome.png
│   ├── 04_winrate_by_feature.png
│   ├── 05_correlation_heatmap.png
│   ├── 06_roc_curve.png
│   ├── 07_confusion_matrices.png
│   ├── 08_loss_curves.png
│   ├── 09_learning_curves.png
│   ├── 10_complexity_sweeps.png
│   ├── 11_feature_importance.png
│   └── summary_statistics.csv
│
├── model/
│   ├── scaler.npz                              # Standard scaler parameters (mean, std)
│   └── weights.npz                             # Trained model weights & bias
│
├── output/                                      # Web application & execution screenshots
│   ├── 1.png
│   ├── 2.png
│   ├── webapp1.png
│   └── webapp2.png
│
├── results/
│   ├── test_results.csv                        # Comparative test set metric results
│   └── training_summary.txt                    # Training run summary & hyperparameter logs
│
└── src/                                        # Modular Python source code
    ├── app.py                                  # Flask web application server
    ├── eda.py                                  # Exploratory Data Analysis script
    ├── metrics.py                              # Custom classification evaluation metrics
    ├── models.py                               # Logistic Regression & Neural Network implementations
    ├── preprocess.py                           # Imputer, Scaler, and Data Preprocessing pipeline
    └── train.py                                # Model training and cross-validation pipeline
```

---

## Main Functionalities

### Data Preprocessing & Differential Feature Mining
The raw dataset contains 9,879 matches with 19 raw features recorded at the 10-minute mark. To remove collinear redundancy and improve signal-to-noise ratio, features are converted into **Blue-minus-Red differential metrics**:
- **Gold & Experience**: `GoldDiff`, `AvgLevelDiff`, `TotalMinionsKilledDiff`
- **Combat Metrics**: `KillsDiff`, `AssistsDiff`, `FirstBloodDiff`
- **Objectives**: `DragonsDiff`, `HeraldsDiff`, `TowersDestroyedDiff`, `EliteMonstersDiff`
- **Vision Control**: `WardsPlacedDiff`, `WardsDestroyedDiff`

### Custom Model Architectures
1. **Regularized Logistic Regression**:
   - $P(Y=1\vert{}X) = \sigma(W^T X + b)$
   - Optimized using L2 penalty ($\lambda$) to constrain weight magnitude.
2. **Feedforward Neural Network**:
   - Single hidden layer ($H=4$ hidden units) with Sigmoid activation.
   - Trained via Gradient Descent with early stopping (31 epochs) and L2 weight decay ($0.001$).

---

## Model Evaluation & Results

### Experimental Setup
- **Dataset Size**: 9,879 rows (Class distribution: 50.1% Blue Wins / 49.9% Red Wins)
- **Train/Validation/Test Split**: 70% Train (6,915), 15% Validation (1,482), 15% Test (1,482)
- **Cross-Validation**: Stratified 5-Fold CV with fold-specific median imputation and standard scaling to prevent data leakage.

### Test Set Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Majority Class Baseline** | 50.13% | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.6931 |
| **Gold-Difference Rule** | 71.86% | 0.7158 | 0.7226 | 0.7192 | 0.8026 | N/A |
| **Logistic Regression (L2=0.0)** | 71.19% | 0.7074 | 0.7199 | 0.7136 | 0.8086 | 0.5278 |
| **Neural Network (Hidden=4, L2=0.001)** | **71.86%** | **0.7164** | **0.7212** | **0.7188** | **0.8103** | **0.5255** |

### Key Analytical Findings
- **Gold Difference Impact**: `GoldDiff` serves as the single strongest individual predictor of 10-minute win probability.
- **Neural Network Performance**: Achieves the highest ROC-AUC (**0.8103**) and lowest Log Loss (**0.5255**), demonstrating superior calibrated probability estimation.

---

## Web Application

The interactive Flask web application allows users to input 10-minute match differential statistics and receive instant win probability predictions.

| Home Interface | Prediction Output |
| :---: | :---: |
| ![Web App Input](output/webapp1.png) | ![Web App Results](output/webapp2.png) |

---

## How to Run the Project

### Option 1 — Local Development & Web Application

1. **Clone the Repository**:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/LoL-Match-Win-Prediction.git](https://github.com/YOUR_USERNAME/LoL-Match-Win-Prediction.git)
   cd LoL-Match-Win-Prediction
   ```

2. **Install Dependencies**:
   ```bash
   pip install numpy pandas scipy scikit-learn matplotlib seaborn flask
   ```

3. **Run Exploratory Data Analysis (EDA)**:
   ```bash
   python src/eda.py
   ```

4. **Train Models & Generate Evaluation Metrics**:
   ```bash
   python src/train.py
   ```

5. **Launch the Flask Web Predictor**:
   ```bash
   python src/app.py
   ```
   Open `http://127.0.0.1:5000` in your web browser.

---

## Challenges
- **Collinearity among Features**: Raw features like team gold, kills, and experience exhibited extreme multicollinearity; resolved by engineering net differential features.
- **Overfitting & Noise at 10 Minutes**: Early 10-minute game states contain significant variance; mitigated via Stratified 5-Fold CV and L2 regularization.
- **Data Leakage Prevention**: Enforced strict separation by performing median imputation and standard scaling inside cross-validation folds.

---

## Future Improvements
- **Late-Game Time-Series Features**: Extend modeling to 15-minute and 20-minute timeframes to capture comeback mechanics.
- **Advanced Ensemble Models**: Evaluate XGBoost, LightGBM, and CatBoost models.
- **Real-Time Riot API Integration**: Connect directly to live Riot Games Match API for automated match ingestion.

---

## Author
Tarek Rajab

---

## License
This project is licensed under the MIT License.
