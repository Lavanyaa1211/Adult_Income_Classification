# Adult Income Classification Using Machine Learning

## 1. Problem Statement

The objective of this project is to predict whether an
individual's annual income is above $50,000 or at most
$50,000 based on demographic and employment-related
attributes.

Five machine learning classification models are implemented
and compared using six evaluation metrics to identify the
best-performing model.

## 2. Dataset Description

The Adult Income dataset was obtained from the UCI
Machine Learning Repository.

- Dataset: Adult Census Income
- Total records: 48,842
- Number of input features: 14
- Numerical features: 6
- Categorical features: 8
- Target variable: income
- Classification type: Binary classification
- Records after duplicate removal: 48,790
- Training records: 39,032
- Testing records: 9,758

Dataset source:
https://archive.ics.uci.edu/dataset/2/adult

### Reason for Dataset Selection

The Adult Income dataset was selected because it contains both numerical and categorical features, along with missing values and an imbalanced class distribution. These characteristics provide an opportunity to apply different data preprocessing techniques and understand their importance in classification. The dataset also has sufficient records to train, evaluate and compare the performance of the five classification models.

## 3. Data Preprocessing

The following preprocessing steps were carried out:

- Identified missing values and inconsistent category labels.
- Removed unnecessary spaces and trailing periods from
  income labels.
- Identified and removed 52 duplicate records.
- Examined the class distribution to identify class imbalance.
- Split the dataset into training and testing sets using
  an 80:20 ratio.
- Used stratified sampling to maintain class proportions.
- Used median imputation for numerical features and
  most-frequent imputation for categorical features.
- Applied one-hot encoding to categorical features.
- Applied standard scaling to numerical features.
- Fitted the preprocessing pipeline only on training data
  to prevent data leakage.

After preprocessing, the dataset contained 105 input
features with no remaining missing values.

The income distribution was approximately 76% for the
lower-income category and 24% for the higher-income category.

## 4. Classification Models and Evaluation Results

### Model Configurations

The following configurations were used to train the five classification models.

| Classification Model | Configuration |
|---|---|
| Logistic Regression | max_iter=1000 |
| Decision Tree | random_state=42 |
| K-Nearest Neighbors | n_neighbors=5 |
| Gaussian Naive Bayes | Default parameters |
| Random Forest | n_estimators=100, random_state=42, n_jobs=-1 |

All five models were trained using the same preprocessed training dataset and evaluated using the same testing dataset.

The five classification models were evaluated using
Accuracy, AUC, Precision, Recall, F1 Score and MCC.

| ML Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8520 | 0.9081 | 0.7304 | 0.6053 | 0.6620 | 0.5724 |
| Decision Tree | 0.8214 | 0.7587 | 0.6242 | 0.6378 | 0.6310 | 0.5132 |
| K-Nearest Neighbors | 0.8389 | 0.8667 | 0.6835 | 0.6092 | 0.6442 | 0.5420 |
| Gaussian Naive Bayes | 0.5990 | 0.8174 | 0.3672 | 0.9336 | 0.5271 | 0.3736 |
| Random Forest | 0.8558 | 0.9050 | 0.7289 | 0.6331 | 0.6777 | 0.5878 |

## 5. Performance Visualizations

### 5.1 Model Performance Comparison

![Model Performance Comparison](model_performance_comparison.png)

### 5.2 Confusion Matrices

![Confusion Matrices](confusion_matrices.png)

### 5.3 ROC Curves

![ROC Curves](roc_curves.png)

## 6. Observations for Each Classification Model

### 6.1 Logistic Regression

Logistic Regression achieved an accuracy of 85.20%
and the highest AUC of 0.9081 among all five models.
It also recorded the highest precision of 0.7304.
However, its recall of 0.6053 indicates that some
high-income individuals were incorrectly classified.

### 6.2 Decision Tree

Decision Tree achieved an accuracy of 82.14% and
an F1 score of 0.6310. Although it performed
reasonably well, its AUC of 0.7587 was the lowest
among the five models. Its overall performance
was weaker than Random Forest.

### 6.3 K-Nearest Neighbors

KNN achieved an accuracy of 83.89% and an AUC
of 0.8667. The model provided reasonably balanced
precision and recall. However, its overall
performance was slightly lower than Logistic
Regression and Random Forest.

### 6.4 Gaussian Naive Bayes

Gaussian Naive Bayes achieved the highest recall
of 0.9336, correctly identifying 2,181 out of
2,336 high-income records. However, its low
precision of 0.3672 indicates a large number
of false-positive predictions. As a result,
it recorded the lowest accuracy of 59.90%.

### 6.5 Random Forest

Random Forest achieved the highest accuracy
of 85.58%, F1 score of 0.6777 and MCC of 0.5878.
It also maintained a high AUC of 0.9050.
These results indicate that Random Forest
provides a better overall balance between
classification accuracy and minority-class
prediction.

## 7. Overall Conclusion

Based on the evaluation results, Random Forest
was identified as the best overall classification
model for the Adult Income dataset.

Although Logistic Regression achieved a slightly
higher AUC and Gaussian Naive Bayes achieved the
highest recall, Random Forest provided better
overall performance in terms of Accuracy,
F1 Score and MCC.

Since the dataset contains an imbalanced class
distribution, the model was selected by considering
multiple evaluation metrics rather than accuracy alone.

The conclusion is limited to the current train-test
split and model configurations. Hyperparameter tuning
and cross-validation could be considered for future
improvements.

## 8. GitHub Repository Link

https://github.com/Lavanyaa1211/Adult_Income_Classification

## 9. Repository Structure

```text
Adult_Income_Classification/
|
|-- Adult_Income_Classification.ipynb
|-- README.md
|-- requirements.txt
|-- test_data.csv
|-- model_performance_comparison.png
|-- confusion_matrices.png
|-- roc_curves.png
|
|-- model/
    |-- logistic_regression.pkl
    |-- decision_tree.pkl
    |-- k_nearest_neighbors.pkl
    |-- gaussian_naive_bayes.pkl
    |-- random_forest.pkl
    |-- preprocessor.pkl
```

## 10. Execution Instructions

1. Download or clone the GitHub repository.
2. Install the required Python libraries using:

   ```bash
   pip install -r requirements.txt
   ```

3. Open Adult_Income_Classification.ipynb
   using Google Colab or Jupyter Notebook.
4. Execute the notebook cells sequentially.
5. Review the model evaluation results and visualizations.
6. The saved models and preprocessing pipeline are
   available in the model directory.

The notebook uses a fixed random seed of 42
to maintain reproducibility.

The saved preprocessing pipeline and all five
classification models were reloaded and verified
against the original predictions.

The notebook was successfully executed using
Google Colab accessed through the BITS Virtual Lab.
