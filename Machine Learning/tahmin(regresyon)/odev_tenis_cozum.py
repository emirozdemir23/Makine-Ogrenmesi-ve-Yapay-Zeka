import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

veriler = pd.read_csv("odev_tenis.csv")

outlook=veriler.iloc[:,0:1].values


from sklearn import preprocessing

le=preprocessing.LabelEncoder()

outlook[:,0]=le.fit_transform(veriler.iloc[:,0])


ohe = preprocessing.OneHotEncoder()
ol=ohe.fit_transform(outlook).toarray()

le1 = preprocessing.LabelEncoder()
windy=veriler.iloc[:,3:4].values.astype(int)
windy[:,0]=le1.fit_transform(veriler.iloc[:,3])


play=veriler.iloc[:,-1:].values
temp=veriler.iloc[:,1:2].values

le2=preprocessing.LabelEncoder()
play[:,-1]=le2.fit_transform(veriler.iloc[:,-1])

humudity=veriler.iloc[:,2:3].values

sonuc=pd.DataFrame(data=ol,index=range(len(veriler)),columns=["overcast","rainy","sunny" ])
sonuc2=pd.DataFrame(data=temp,index=range(len(veriler)),columns=["temp"])
sonuc3=pd.DataFrame(data=windy,index=range(len(veriler)),columns=["windy"])
sonuc4=pd.DataFrame(data=play,index=range(len(veriler)),columns=["play"])

s=pd.concat([sonuc,sonuc2],axis=1)

ss=pd.concat([sonuc3,sonuc4],axis=1)

sss=pd.concat([s,ss],axis=1)

print(sss)

from sklearn.model_selection import train_test_split

#x bağımsız y bağımlı (hedef ) değişken

x_train, x_test,y_train ,y_test = train_test_split(sss,humudity,test_size=0.33,random_state=0)

#verilerin ölçeklendirilmesi (standartlaştırılması)
from sklearn.preprocessing import StandardScaler

sc=StandardScaler()

X_train=sc.fit_transform(x_train)
X_test = sc.transform(x_test)

from sklearn.linear_model import LinearRegression

regressor=LinearRegression()

regressor.fit(X_train, y_train)
y_pred = regressor.predict(X_test)


import statsmodels.api as sm

X=np.append(arr=np.ones((len(veriler),1)).astype(int),values=sss,axis=1)

X_l=veriler.iloc[:,[0,1,2,3,4]].values
X_l=sss.values.astype(float)
model=sm.OLS(humudity,X_l).fit()
print(model.summary())