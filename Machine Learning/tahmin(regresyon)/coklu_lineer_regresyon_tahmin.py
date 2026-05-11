import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#veri yükleme
veriler = pd.read_csv("veriler.csv")

print(veriler)

#eksik verileri ortlama yöntemiyle dolduurma

yas = veriler.iloc[:,1:4].values

print(yas)


#encoder [nominal verileri sayısal verilere dönüştürme işlemi]
ulke=veriler.iloc[:,0:1].values
print(ulke)

from sklearn import preprocessing

le=preprocessing.LabelEncoder()

ulke[:,0]=le.fit_transform(veriler.iloc[:,0])
print(ulke)


ohe = preprocessing.OneHotEncoder()
ulke=ohe.fit_transform(ulke).toarray()

print(ulke)


c=veriler.iloc[:,-1:].values
print(c)

from sklearn import preprocessing

le=preprocessing.LabelEncoder()

c[:,-1]=le.fit_transform(veriler.iloc[:,-1])
print(ulke)


ohe = preprocessing.OneHotEncoder()
c=ohe.fit_transform(c).toarray()

print(c)


#numpy dizileri dataframe donusumu
sonuc=pd.DataFrame(data=ulke,index=range(22),columns=["fr","tr","us" ])
print(sonuc)

sonuc2=pd.DataFrame(data=yas,index=range(22),columns=["boy","kilo","yas"])
print(sonuc2)


sonuc3=pd.DataFrame(data=c[:,0:1],index=range(22),columns=["cinsiyet"])
print(sonuc3)

#dataframe birleştirme
s=pd.concat([sonuc,sonuc2],axis=1)
print(s)

ss=pd.concat([s,sonuc3],axis=1)
print(ss)

#verilerin eğitim ve test için bölünmesi
from sklearn.model_selection import train_test_split

#x bağımsız y bağımlı (hedef ) değişken

x_train, x_test,y_train ,y_test = train_test_split(s,sonuc3,test_size=0.33,random_state=0)

#verilerin ölçeklendirilmesi (standartlaştırılması)
from sklearn.preprocessing import StandardScaler

sc=StandardScaler()

X_train=sc.fit_transform(x_train)
X_test=sc.fit_transform(x_test)


from sklearn.linear_model import LinearRegression

regressor=LinearRegression()
regressor.fit(x_train,y_train)

y_pred = regressor.predict(x_test)


boy=ss.iloc[:,3:4].values
sol=ss.iloc[:,:3]
sag=ss.iloc[:,4:]

veri=pd.concat([sol,sag],axis=1)

x_train, x_test,y_train ,y_test = train_test_split(veri,boy,test_size=0.33,random_state=0)


r2=LinearRegression()
r2.fit(x_train,y_train)

y_pred = r2.predict(x_test)

import statsmodels.api as sm

X=np.append(arr=np.ones((22,1)).astype(int),values=veri,axis=1)

X_l=veri.iloc[:,[0,1,2,3,4,5]].values
X_l=np.array(X_l,dtype=float)
model=sm.OLS(boy,X_l).fit()
print(model.summary())

X_l=veri.iloc[:,[0,1,2,3,5]].values
X_l=np.array(X_l,dtype=float)
model=sm.OLS(boy,X_l).fit()
print(model.summary())

X_l=veri.iloc[:,[0,1,2,4]].values
X_l=np.array(X_l,dtype=float)
model=sm.OLS(boy,X_l).fit()
print(model.summary())















