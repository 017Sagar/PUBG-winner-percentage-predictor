# PUBG Machine Learning Regression Project

A comprehensive machine learning project for predicting PlayerUnknown's Battlegrounds (PUBG) match outcomes using regression models across different game modes.

## Project Overview

This project implements regression machine learning models to predict continuous match outcomes in PUBG using player statistics and game data. Unlike classification models that predict win/loss, this regression approach predicts numerical outcomes such as final placement, damage dealt, or survival time across three main game modes:

- **Solo** - Individual player matches
- **Duo** - 2-player team matches  
- **Squad** - 4-player team matches

## Project Structure

```
PUBG_ML_Project/
├── PUBG_duo/
│   ├── .ipynb_checkpoints/
│   ├── feature_names_duo.pkl
│   ├── model_info_duo.pkl
│   ├── pubg_duo.csv
│   ├── pubg_duo_scaler.pkl
│   ├── PUBG_DUO_WIN.ipynb
│   └── pubg_duo_xgboost_model.pkl
├── PUBG_segmentation/
├── PUBG_solo/
│   ├── .ipynb_checkpoints/
│   ├── feature_names_solo.pkl
│   ├── model_info_solo.pkl
│   ├── pubg_solo.csv
│   ├── pubg_solo_scaler.pkl
│   ├── PUBG_SOLO_WIN.ipynb
│   └── pubg_solo_xgboost_model.pkl
├── PUBG_squad/
│   ├── .ipynb_checkpoints/
│   ├── feature_names_squad.pkl
│   ├── model_info_squad.pkl
│   ├── pubg_squad.csv
│   ├── pubg_squad_scaler.pkl
│   ├── PUBG_SQUAD_WIN.ipynb
│   └── pubg_squad_xgboost_model.pkl
└── main.py
```

## Features

### Regression Modeling
- **Target Variables**: Continuous outcomes such as:
  - Final match placement/ranking
  - Total damage dealt
  - Survival time
  - Distance traveled
  - Kills achieved

### Data Processing
- Individual datasets optimized for each game mode
- Feature engineering specific to regression tasks
- Data preprocessing with StandardScaler for numerical stability
- Comprehensive exploratory data analysis (EDA)
- Outlier detection and handling

### Machine Learning Implementation
- **XGBoost Regressor** models for all game modes
- Model persistence using pickle serialization
- Feature importance analysis for interpretability
- Regression-specific performance metrics

### Game Mode Specific Analysis
- **Solo Mode**: Individual player performance regression
- **Duo Mode**: Team-based outcome prediction with 2-player dynamics
- **Squad Mode**: Complex team coordination impact on match outcomes

## File Descriptions

### Data Files
- `pubg_solo.csv` - Solo match dataset with player statistics
- `pubg_duo.csv` - Duo match dataset with team-based features  
- `pubg_squad.csv` - Squad match dataset with team coordination metrics

### Model Files
- `pubg_*_xgboost_model.pkl` - Trained XGBoost regression models
- `pubg_*_scaler.pkl` - StandardScaler objects for feature normalization
- `feature_names_*.pkl` - Feature column mappings for each model
- `model_info_*.pkl` - Model metadata, hyperparameters, and performance metrics

### Jupyter Notebooks
- `PUBG_SOLO_WIN.ipynb` - Solo mode regression analysis and training
- `PUBG_DUO_WIN.ipynb` - Duo mode regression analysis and training
- `PUBG_SQUAD_WIN.ipynb` - Squad mode regression analysis and training

### Main Application
- `main.py` - Command-line interface for model predictions and evaluation

## Installation

### Prerequisites
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter pickle5
```

### Required Libraries
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
```

## Usage

### Running Jupyter Notebooks
1. Start Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

2. Open the desired game mode notebook:
   - Solo analysis: `PUBG_solo/PUBG_SOLO_WIN.ipynb`
   - Duo analysis: `PUBG_duo/PUBG_DUO_WIN.ipynb`
   - Squad analysis: `PUBG_squad/PUBG_SQUAD_WIN.ipynb`

### Running the Main Application
```bash
python main.py
```

### Making Predictions
```python
import pickle
import pandas as pd

# Load the trained model and scaler
with open('PUBG_solo/pubg_solo_xgboost_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('PUBG_solo/pubg_solo_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Prepare your input data
# input_data = pd.DataFrame(your_player_stats)
# scaled_data = scaler.transform(input_data)
# prediction = model.predict(scaled_data)
```

## Model Performance Metrics

### Regression Evaluation Metrics
- **Mean Squared Error (MSE)**: Measures average squared differences
- **Root Mean Squared Error (RMSE)**: Square root of MSE for interpretability
- **Mean Absolute Error (MAE)**: Average absolute differences
- **R² Score**: Coefficient of determination (explained variance)
- **Mean Absolute Percentage Error (MAPE)**: Percentage-based error metric

### Cross-Validation
- K-fold cross-validation for robust performance estimation
- Hyperparameter optimization using grid search or random search
- Learning curves for bias-variance analysis

## Feature Engineering

### Player Performance Features
- **Combat Metrics**: Kills, damage dealt, headshot percentage
- **Survival Metrics**: Time survived, distance traveled, zones survived
- **Resource Management**: Items collected, healing items used, boost items consumed
- **Movement Patterns**: Walking distance, riding distance, swimming distance
- **Weapon Statistics**: Weapon acquisition, shots fired, accuracy

### Team-Specific Features (Duo/Squad)
- **Team Coordination**: Revives, team kills, shared resources
- **Positioning**: Team member proximity, formation analysis
- **Communication Proxy**: Similar movement patterns, coordinated actions

## Model Architecture

### XGBoost Regression Configuration
```python
xgb_params = {
    'objective': 'reg:squarederror',  # Regression objective
    'max_depth': 6,
    'learning_rate': 0.2,
    'n_estimators': 300,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42
}
```

### Feature Selection
- Correlation analysis to remove multicollinear features
- Feature importance ranking from XGBoost
- Recursive feature elimination (RFE)
- Domain knowledge-based feature selection

## Model Deployment

### Saved Model Components
- **Trained Model**: XGBoost regressor with optimized hyperparameters
- **Feature Scaler**: StandardScaler for input normalization
- **Feature Names**: Column order and naming convention
- **Model Metadata**: Training parameters, performance metrics, version info

### Prediction Pipeline
1. Data validation and preprocessing
2. Feature scaling using saved scaler
3. Model prediction with confidence intervals
4. Post-processing and result interpretation

## Data Sources and Features

### Match Data
- Match ID, game mode, map information
- Match duration, player count, circle information

### Player Statistics
- Pre-match rating, historical performance
- In-match actions and decisions
- Final match statistics and placement

### Derived Features
- Kill-to-death ratio, damage per minute
- Efficiency metrics, survival rate
- Positioning quality, zone management

## Performance Optimization

### Model Training
- Early stopping to prevent overfitting
- Hyperparameter tuning with Bayesian optimization
- Feature selection using recursive elimination
- Cross-validation for robust evaluation

### Inference Optimization
- Model serialization for fast loading
- Batch prediction capabilities
- Memory-efficient data processing

## Future Enhancements

### Model Improvements
- Ensemble methods (Random Forest, LightGBM, CatBoost)
- Deep learning approaches (Neural Networks, LSTM for sequential data)
- Multi-output regression for predicting multiple targets simultaneously

### Feature Engineering
- Time-series features for match progression
- Graph-based features for team relationships
- Advanced statistical features and interactions

### Deployment
- REST API for real-time predictions
- Model monitoring and drift detection
- A/B testing framework for model updates

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/regression-improvement`)
3. Implement your changes with proper testing
4. Update documentation and README
5. Submit a pull request with detailed description

## License

This project is licensed under the MIT License. See the LICENSE file for full details.



## Contact

For collaboration opportunities or technical discussions, please open an issue in the repository or contact the maintainers.

---

**Disclaimer**: This project is for educational and research purposes only. Ensure compliance with PUBG's Terms of Service when collecting and using game data. The models are not intended for competitive advantage or violation of fair play policies.