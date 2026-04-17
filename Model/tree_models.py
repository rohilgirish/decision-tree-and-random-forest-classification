import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_graphviz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Setting aesthetic parameters
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

def load_data():
    print("Loading heart dataset...")
    # Updated path to Data folder
    data_path = os.path.join('..', 'Data', 'heart.csv')
    if not os.path.exists(data_path):
        # Fallback for running from root
        data_path = os.path.join('Data', 'heart.csv')
    
    df = pd.read_csv(data_path)
    X = df.drop('target', axis=1)
    y = df['target']
    return X, y, df

def task_1_decision_tree(X, y):
    print("\n--- Task 1: Decision Tree Classifier ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train a basic Decision Tree
    dt_clf = DecisionTreeClassifier(random_state=42)
    dt_clf.fit(X_train, y_train)
    
    y_pred = dt_clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Decision Tree Accuracy: {acc:.4f}")
    
    # Visualize the tree (first few levels to keep it readable)
    plt.figure(figsize=(20,10))
    plot_tree(dt_clf, feature_names=X.columns, class_names=['No Disease', 'Disease'], filled=True, rounded=True, max_depth=3)
    plt.title("Decision Tree Visualization (Truncated to Depth 3)")
    
    # Updated path to Data Visualization folder
    viz_path = os.path.join('..', 'Data Visualization', 'decision_tree_viz.png')
    plt.savefig(viz_path)
    print(f"Tree visualization saved as '{viz_path}'")
    
    return dt_clf, X_train, X_test, y_train, y_test

def task_2_overfitting_analysis(X_train, X_test, y_train, y_test):
    print("\n--- Task 2: Analyzing Overfitting & Controlling Tree Depth ---")
    depths = range(1, 21)
    train_accs = []
    test_accs = []
    
    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=42)
        clf.fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, clf.predict(X_train)))
        test_accs.append(accuracy_score(y_test, clf.predict(X_test)))
        
    plt.figure(figsize=(10, 6))
    plt.plot(depths, train_accs, '-o', label='Training Accuracy', color='#2ecc71')
    plt.plot(depths, test_accs, '-o', label='Testing Accuracy', color='#e74c3c')
    plt.xlabel('Tree Depth')
    plt.ylabel('Accuracy')
    plt.title('Overfitting Analysis: Accuracy vs. Tree Depth')
    plt.legend()
    
    # Updated path to Data Visualization folder
    viz_path = os.path.join('..', 'Data Visualization', 'overfitting_analysis.png')
    plt.savefig(viz_path)
    print(f"Overfitting analysis plot saved as '{viz_path}'")
    
    # Identify optimal depth
    best_depth = depths[np.argmax(test_accs)]
    print(f"Optimal Depth found: {best_depth} with Test Accuracy: {max(test_accs):.4f}")
    return best_depth

def task_3_random_forest(X_train, X_test, y_train, y_test, dt_acc):
    print("\n--- Task 3: Random Forest and Comparison ---")
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_train, y_train)
    
    y_pred_rf = rf_clf.predict(X_test)
    rf_acc = accuracy_score(y_test, y_pred_rf)
    
    print(f"Random Forest Accuracy: {rf_acc:.4f}")
    print(f"Improvement over Decision Tree: {rf_acc - dt_acc:.4f}")
    
    return rf_clf

def task_4_feature_importance(rf_clf, feature_names):
    print("\n--- Task 4: Interpret Feature Importances ---")
    importances = rf_clf.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=feat_imp.values, y=feat_imp.index, hue=feat_imp.index, palette='viridis', legend=False)
    plt.title('Feature Importances (Random Forest)')
    plt.xlabel('Relative Importance')
    
    # Updated path to Data Visualization folder
    viz_path = os.path.join('..', 'Data Visualization', 'feature_importances.png')
    plt.savefig(viz_path)
    print(f"Feature importances plot saved as '{viz_path}'")
    
    print("Top 5 important features:")
    print(feat_imp.head(5))

def task_5_cross_validation(X, y):
    print("\n--- Task 5: Cross-Validation Evaluation ---")
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    cv_scores = cross_val_score(rf_clf, X, y, cv=5)
    
    print(f"Cross-Validation Scores: {cv_scores}")
    print(f"Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

def main():
    X, y, df = load_data()
    
    # Task 1
    dt_clf, X_train, X_test, y_train, y_test = task_1_decision_tree(X, y)
    dt_acc = accuracy_score(y_test, dt_clf.predict(X_test))
    
    # Task 2
    best_depth = task_2_overfitting_analysis(X_train, X_test, y_train, y_test)
    
    # Task 3
    rf_clf = task_3_random_forest(X_train, X_test, y_train, y_test, dt_acc)
    
    # Task 4
    task_4_feature_importance(rf_clf, X.columns)
    
    # Task 5
    task_5_cross_validation(X, y)
    
    print("\nAll tasks completed successfully.")

if __name__ == "__main__":
    main()
