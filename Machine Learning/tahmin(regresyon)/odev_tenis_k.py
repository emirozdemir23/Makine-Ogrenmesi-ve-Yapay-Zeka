import pandas as pd
import numpy as np

veriler = pd.read_csv("odev_tenis.csv")

from sklearn import preprocessing
veriler2=veriler.apply(preprocessing.LabelEncoder().fit_transform)

c=veriler2.iloc[:,0:1]

ohe=preprocessing.OneHotEncoder()
c=ohe.fit_transform(c).toarray()

havadurumu=  pd.DataFrame(data=c,index=range(len(veriler)),columns=['o','r','s'])
sonveriler = pd.concat([havadurumu,veriler.iloc[:,1:3]],axis=1)
sonveriler = pd.concat([veriler2.iloc[:,-2:],sonveriler],axis=1)

from sklearn.model_selection import train_test_split

#x bağımsız y bağımlı (hedef ) değişken

x_train, x_test,y_train ,y_test = train_test_split(sonveriler.iloc[:,:-1],sonveriler.iloc[:,-1:],test_size=0.33,random_state=0)

#verilerin ölçeklendirilmesi (standartlaştırılması)
from sklearn.preprocessing import StandardScaler

sc=StandardScaler()

X_train=sc.fit_transform(x_train)
X_test = sc.transform(x_test)

from sklearn.linear_model import LinearRegression

regressor=LinearRegression()

regressor.fit(x_train, y_train)
y_pred = regressor.predict(x_test)

import statsmodels.api as sm

X=np.append(arr=np.ones((len(sonveriler),1)).astype(int),values=sonveriler.iloc[:,:-1],axis=1)

X_l = sonveriler.iloc[:,[0,1,2,3,4,5]].values
X_l = np.array(X_l,dtype=float)
model = sm.OLS(sonveriler.iloc[:,-1:],X_l).fit()
print(model.summary())

x_train = x_train.iloc[:,1:]
x_test = x_test.iloc[:,1:]

regressor.fit(x_train, y_train)
y_pred = regressor.predict(x_test)


