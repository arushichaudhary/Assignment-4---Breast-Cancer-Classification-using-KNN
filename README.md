# Breast Cancer Classification using K-Nearest Neighbors (KNN)

## Objective
To classify breast tumors as Malignant (M) or Benign (B) based on diagnostic measurements using a K-Nearest Neighbors classifier.

## Dataset Link
[Breast Cancer Wisconsin Diagnostic Dataset - Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)

(Dataset is not included in this repo, as per instructions. Please download it from the Kaggle link above.)

## Libraries Used
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn (LabelEncoder, StandardScaler, train_test_split, KNeighborsClassifier, metrics)

## Methodology
1. Loaded the dataset and checked its structure (first 5 rows, info, describe).
2. Identified the 30 numerical diagnostic features as input and `diagnosis` as the target variable.
3. Checked for missing values and dropped the `id` column and the empty `Unnamed: 32` column.
4. Encoded the target variable (`diagnosis`) using Label Encoding (M = 1, B = 0).
5. Split the data into 80% training and 20% testing sets.
6. Standardized the feature values using `StandardScaler`, since KNN is distance-based.
7. Trained a KNN classifier with K = 5 and predicted labels on the test set.
8. Evaluated the model using Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix.

## Results
| Metric | Value |
|--------|-------|
| Accuracy | ~0.956 |
| Precision | ~1.0 |
| Recall | ~0.894 |
| F1-Score | ~0.944 |

The confusion matrix showed only a small number of misclassifications, mostly malignant cases predicted as benign, which is reflected in the slightly lower recall compared to precision.

## Conclusion
This assignment applied a K-Nearest Neighbors classifier to predict whether a breast tumor is malignant or benign using the Breast Cancer Wisconsin Diagnostic dataset. After removing unnecessary columns and encoding the target variable, the numerical features were standardized before training the model with K = 5. The model achieved high accuracy along with strong precision, recall and F1-score, showing that KNN is a suitable algorithm for this classification problem. Feature scaling turned out to be very important here, since KNN relies on distance calculations between data points, and features like area or perimeter have much larger ranges than others like smoothness, which would otherwise dominate the distance metric unfairly. One limitation of KNN is that it becomes slow on larger datasets, since it calculates the distance to every training point for each new prediction instead of learning fixed parameters like other models do.
