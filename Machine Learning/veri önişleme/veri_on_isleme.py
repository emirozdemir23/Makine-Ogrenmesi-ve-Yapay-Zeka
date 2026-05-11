import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#veri yükleme
veriler = pd.read_csv("eksikveriler.csv")

print(veriler)

#eksik verileri ortlama yöntemiyle dolduurma
from sklearn.impute import SimpleImputer

imputer=SimpleImputer(missing_values=np.nan,strategy="mean")

yas = veriler.iloc[:,1:4].values

print(yas)

imputer = imputer.fit(yas[:,1:4])
yas[:,1:4]=imputer.transform(yas[:,1:4])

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

#numpy dizileri dataframe donusumu
sonuc=pd.DataFrame(data=ulke,index=range(22),columns=["fr","tr","us" ])
print(sonuc)

sonuc2=pd.DataFrame(data=yas,index=range(22),columns=["boy","kilo","yas"])
print(sonuc2)

cinsiyet=veriler.iloc[:,-1].values
sonuc3=pd.DataFrame(data=cinsiyet,index=range(22),columns=["cinsiyet"])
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






























