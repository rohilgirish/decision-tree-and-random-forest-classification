# Decision Tree and Random Forest Implementation for Heart Disease Classification

## Project Overview
This project implements supervised machine learning models to classify heart disease based on clinical data. Using Scikit-learn, the project explores the construction, visualization, and optimization of Decision Trees and Random Forest ensembles.

## Project Structure
- **/Data**
  - **heart.csv**: Dataset containing clinical features and target labels.
- **/Model**
  - **tree_models.py**: Primary Python script for model training and evaluation.
- **/Data Visualization**
  - **decision_tree_viz.png**: Visualization of the Decision Tree branching logic.
  - **overfitting_analysis.png**: Performance metrics across varying tree depths.
  - **feature_importances.png**: Ranking of features based on their impact on model predictions.
- **README.md**: Project documentation and analysis summary.

---

## Methodology and Findings

### 1. Decision Tree Classification
A Decision Tree Classifier was trained to establish a baseline for performance. The model's recursive partitioning logic was visualized to understand the hierarchy of clinical markers used in classification.
- **Visualization**: The resulting plot provides insight into split criteria (Gini impurity) and node distributions.

### 2. Overfitting Analysis
To address the inherent variance of Decision Trees, an analysis of tree depth was conducted. By iterating through depths from 1 to 20, the relationship between model complexity and generalization error was mapped.
- **Optimization**: Significant overfitting was observed as depth increased beyond the optimal threshold. The analysis determined an optimal max_depth of 10 for balancing bias and variance.

### 3. Random Forest Performance
A Random Forest ensemble (100 estimators) was implemented to enhance predictive robustness.
- **Ensemble Advantage**: The Random Forest demonstrated high consistency across testing sets, achieving an accuracy of approximately 98.5%. The ensemble approach effectively mitigated the sensitivity issues noted in single Decision Trees.

### 4. Feature Importance Interpretation
Feature importance scores were extracted from the Random Forest model to identify primary clinical indicators of heart disease.
- **Primary Features**: The analysis identified chest pain type (cp), number of major vessels (ca), and maximum heart rate achieved (thalach) as the most statistically significant predictors.

### 5. Validation and Reliability
The models were subjected to 5-fold cross-validation to ensure statistical significance of the results.
- **Outcome**: The mean accuracy score across all folds remained above 99%, indicating a highly stable and reliable predictive model.

---

## Execution Instructions

1. **Prerequisites**:
   The following Python libraries are required:
   - pandas
   - numpy
   - matplotlib
   - seaborn
   - scikit-learn

2. **Run Analysis**:
   Navigate to the `Model` directory and execute the script:
   ```bash
   cd Model
   python tree_models.py
   ```
   The script is configured to automatically locate data in the `../Data` directory and save results to `../Data Visualization`.

## Model Evaluation Summary
The project successfully demonstrates the utility of tree-based models in medical classification tasks. While the Decision Tree offers interpretability, the Random Forest ensemble provides a more robust performance suitable for higher-stakes predictive analysis.
