# 🏠 House Price Prediction System

An end-to-end Machine Learning project that predicts residential house prices  based on property attributes like total area, location, BHK configuration, and amenities. Built using regression models and deployed as a multi-page interactive web application with Streamlit.

---

## 📌 Project Overview

This project follows the complete Machine Learning lifecycle — from data preprocessing and exploratory data analysis to model training, evaluation, and deployment — to predict house prices accurately based on user input.

**Objective:** Predict house prices  based on factors such as total square footage, location, number of BHK, bathrooms, balconies, and area type.

---

## 📂 Dataset

**File:** `House_Price_Prediction_Dataset.csv`

| Feature | Description | Type |
|---------|-------------|------|
| area_type | Type of area listing (Super built-up, Plot, etc.) | Categorical |
| location | Locality/neighborhood in Bengaluru | Categorical |
| total_sqft | Total area of the property (sq. ft.) | Numerical |
| bath | Number of bathrooms | Numerical |
| balcony | Number of balconies | Numerical |
| bhk | Number of bedrooms (extracted from "size") | Numerical |
| **price** | Target variable (in ₹ Lakhs) | Numerical |

- **Total Records:** ~13,320 (before cleaning) → reduced after outlier removal
- **Locations Covered:** 100+ unique Bengaluru localities
- **Price Unit:** ₹ Lakhs

---

## 🧠 Machine Learning Concepts Used

- Data Cleaning (handling nulls, sqft ranges, size parsing)
- Outlier Removal (price-per-sqft & BHK-based)
- Feature Engineering
- Regression Models
- 5-Fold Cross-Validation
- Model Evaluation

---

## 🛠️ Project Development Methodology

| Phase | Description |
|-------|-------------|
| **Phase 1** | Problem Understanding — defining objectives and studying the dataset |
| **Phase 2** | Data Collection — loading `House_Price_Prediction_Dataset.csv` |
| **Phase 3** | Data Preprocessing — cleaning `total_sqft`, extracting BHK, encoding, outlier removal |
| **Phase 4** | Exploratory Data Analysis — histograms, boxplots, scatter plots, heatmaps, location-wise price |
| **Phase 5** | Feature Engineering — `sqft_per_bhk`, `bath_per_bhk`, `total_rooms` |
| **Phase 6** | Model Building — training Linear Regression, Random Forest, Gradient Boosting |
| **Phase 7** | Model Evaluation — MAE, MSE, RMSE, R² Score, 5-Fold Cross-Validation |
| **Phase 8** | Model Deployment — multi-page Streamlit web application |

---

## 🤖 Models Trained & Evaluation Approach

Three regression models were trained and compared:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

> ℹ️ **Note on Metrics:** This is a **regression** problem (predicting a continuous price value), not a classification problem. Therefore, metrics like **Accuracy, Precision, Recall, and F1 Score do not apply** — those are used for discrete class predictions. Instead, this project uses the correct regression metrics:
> - **R² Score** — variance in price explained by the model
> - **MAE** (Mean Absolute Error) — average prediction error in ₹ Lakhs
> - **RMSE** (Root Mean Squared Error) — penalizes larger errors more heavily
> - **5-Fold Cross-Validation R²** — real, validated accuracy across different data splits (not a hardcoded number)

The best-performing model (based on Cross-Validation R²) is automatically selected and saved for deployment.

---

## 📁 Project Structure

```
HOUSE-PRICE-PREDICTION/
│
├── notebooks/
│   └── house price prediction.ipynb   # Full training pipeline (Phases 1–7)
│
├── app.py                          # Streamlit web application (multi-page)
├── requirements.txt                # Python dependencies (Streamlit + ML only)
├── House_Price_Prediction_Dataset.csv        # Dataset
│
├── best_house_model.pkl            # Saved best-performing trained model
├── scaler.pkl                      # Saved StandardScaler
├── label_encoders.pkl              # Saved LabelEncoders (location, area_type)
├── feature_names.pkl               # Saved feature column order
├── location_list.pkl               # List of all locations (for dropdown)
├── area_type_list.pkl              # List of all area types (for dropdown)
├── model_comparison.pkl            # R², MAE, RMSE, CV scores for all 3 models
├── feature_importance.pkl          # Feature importance scores
├── best_model_name.pkl             # Name of the selected best model
├── price_stats.pkl                 # Min/Max/Mean price statistics
├── cv_scores.pkl                   # Raw 5-fold cross-validation scores
├── location_price_trend.pkl        # Avg price by location (top 10)
├── bhk_price_trend.pkl             # Avg price by BHK
├── sqft_bounds.pkl                 # Min/Max sqft bounds (for input validation)
│
└── README.md                       # Project documentation (this file)
```

---

## ⚙️ Installation & Setup

### 1. Clone or Download the Project
Place all project files in a single folder, keeping the structure above.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install streamlit pandas numpy scikit-learn joblib matplotlib seaborn
```

### 3. Train the Model (Optional — to regenerate `.pkl` files)
Open `notebooks/House_Price_Prediction_Training.ipynb` in Jupyter Notebook / VS Code and run all cells in order. This will:
- Clean and preprocess the dataset
- Train and compare 3 regression models
- Run 5-fold cross-validation
- Save all required `.pkl` files (with automatic verification)

### 4. Run the Web Application
```bash
python -m streamlit run app.py
```

The app will open automatically in your browser at:
```
http://localhost:8501
```

> ⚠️ If any required `.pkl` file is missing, the app will show a clear error message listing exactly which files are missing, instead of crashing.

---

## 🖥️ App Features & Pages

The app is organized into multiple pages, accessible from the sidebar:

| Page | Description |
|------|--------------|
| 🏠 **Home** | Project overview, key stats, and feature highlights |
| 🔍 **Predict Price** | Enter property details and get an instant price estimate with a confidence range |
| ⚖️ **Compare Properties** | Compare two properties side-by-side to see which offers better value |
| 📊 **Model Comparison** | Full comparison table & charts for Linear Regression, Random Forest, and Gradient Boosting |
| 📈 **Price Trends** | Visualize average price by location (top 10) and by BHK |
| 🕘 **History** | View and clear all predictions made during the current session |

### 🎨 Other Features
- **Dark / Light Mode toggle** in the sidebar
- **Input validation** — blocks unrealistic values (negative sqft, invalid BHK/bathroom ratios, etc.)
- **Robust error handling** — app fails gracefully with a clear message if model files are missing or corrupted
- **Session-based prediction history** (no database required)

---

## 📊 Key Visualizations

- Price distribution (histogram & boxplot)
- Feature correlation heatmap
- Scatter plots of features vs. price
- Top 10 locations by average price
- Average price trend by BHK
- Feature importance (Random Forest)
- Model comparison charts (MAE, RMSE, R², 5-Fold CV R²)

---

## 🔮 Future Scope

- Add geospatial features (distance to schools, hospitals, transit)
- Try advanced models (XGBoost, LightGBM, Neural Networks)
- Hyperparameter tuning via Grid Search / Bayesian Optimization
- SHAP-based explainability (why a specific price was predicted)
- Map-based location selection (Folium / interactive maps)
- Deploy to cloud (Streamlit Community Cloud / AWS / Render)
- Persistent prediction history using a database instead of session state

---

## 🧰 Tech Stack

- **Language:** Python 3
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib
- **Deployment:** Streamlit
- **Environment:** Jupyter Notebook / VS Code

---

## 📄 License

This project is created for academic and educational purposes.
