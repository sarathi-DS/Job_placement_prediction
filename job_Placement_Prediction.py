import pandas as pd
from nltk import accuracy
from sklearn.preprocessing import OneHotEncoder,LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

job = pd.read_csv ("Job Placement Dataset.csv")
print(job)
print(job.shape)

x = job.drop('status',axis=1)
y = job['status']
label = LabelEncoder()
y = label.fit_transform(y)
print(y)

numeric_features =['ssc_percentage', 'hsc_percentage','degree_percentage','emp_test_percentage','mba_percent']
categorical_features = ['gender','ssc_board','hsc_board','hsc_subject','undergrad_degree','work_experience','specialisation']

pre = ColumnTransformer(transformers=[('cat',OneHotEncoder(),categorical_features),
('num',StandardScaler(),numeric_features)
])


print('Svm mehtod')

# pipe = Pipeline([('preo',pre),
#                  ('class',RandomForestClassifier())])


pipe = Pipeline(steps=[
    ('preprocess', pre),
    ('svm', SVC(
        kernel='rbf',              # handles non-linear data
        C=1.0,                     # controls overfitting
        gamma='scale',             # kernel influence
        class_weight='balanced'    # handles class imbalance
    ))
])

x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.3,random_state=42)
pipe.fit(x_train,y_train)
y_pred = pipe.predict(x_test)
print(y_pred)
accuray = accuracy_score(y_pred,y_test)
print(accuray)
from sklearn.metrics import classification_report, confusion_matrix

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))


import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='status', data=job)
plt.title('Placement Status Distribution')
plt.show()
from sklearn.metrics import RocCurveDisplay

RocCurveDisplay.from_estimator(pipe, x_test, y_test)
plt.title('ROC Curve - SVM')
plt.show()

for col in numeric_features:
    plt.figure()
    sns.boxplot(x='status', y=col, data=job)
    plt.title(f'{col} vs Status')
    plt.show()
from sklearn.metrics import classification_report
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='status', data=job)
plt.title('Placement Status Distribution')
plt.show()
plt.figure(figsize=(10,6))
sns.boxplot(data=job[numeric_features])
plt.xticks(rotation=45)
plt.title('Outlier Detection')
plt.show()


print(classification_report(y_test, y_pred))











import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# # Load dataset
# job = pd.read_csv("Job Placement Dataset.csv")
#
# # -----------------------------
# # 1. Separate X (features) and y (target)
# # -----------------------------
# X = job.drop('status', axis=1)   # all features except target
# y = job['status']                # target column
#
# # -----------------------------
# # 2. Encode y (since it's object/text)
# # -----------------------------
# label_encoder = LabelEncoder()
# y_encoded = label_encoder.fit_transform(y)
#
# # -----------------------------
# # 3. Define feature groups
# # -----------------------------
# numeric_features = ['ssc_percentage', 'hsc_percentage','degree_percentage','emp_test_percentage','mba_percent']
# categorical_features = ['gender','ssc_board','hsc_board','hsc_subject','undergrad_degree','work_experience','specialisation']
#
# # -----------------------------
# # 4. Build ColumnTransformer
# # -----------------------------
# preprocess = ColumnTransformer(transformers=[
#     ('cat', OneHotEncoder(), categorical_features),
#     ('num', StandardScaler(), numeric_features)
# ])
#
# # -----------------------------
# # 5. Build pipeline with classifier
# # -----------------------------
# pipeline = Pipeline([
#     ('preprocess', preprocess),
#     ('classifier', LogisticRegression(max_iter=1000))
# ])
#
# # -----------------------------
# # 6. Train/test split
# # -----------------------------
# X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
#
# # -----------------------------
# # 7. Fit and evaluate
# # -----------------------------
# pipeline.fit(X_train, y_train)
# y_pred = pipeline.predict(X_test)
#
# print("Accuracy:", accuracy_score(y_test, y_pred))
# print("Classes:", label_encoder.classes_)
