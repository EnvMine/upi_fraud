import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,recall_score

data=pd.read_csv("upi_transactions.csv")
x=data.drop(columns="is_fraud")
y=data["is_fraud"]

x_train, x_test, y_train, y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
tree=DecisionTreeClassifier(max_depth=3,random_state=42)
tree.fit(x_train,y_train)
pred=tree.predict(x_test)

print("accuracy score:",round(accuracy_score(y_test,pred),3))
print("recall:",round(recall_score(y_test,pred),2))

joblib.dump(tree,"model.joblib")
print("saved model.joblib")
