import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

#veri yükleme
veriler = pd.read_csv("maaslar.csv")

x = veriler.iloc[:,1:2]
y = veriler.iloc[:,2:]
X = x.values
Y = y.values

#lineer regression
from sklearn.linear_model import LinearRegression

lin_reg=LinearRegression()
lin_reg.fit(X,Y)

#polynomial regression
from sklearn.preprocessing import PolynomialFeatures

poly_reg = PolynomialFeatures(degree=2)
x_poly = poly_reg.fit_transform(x)

lin_reg2=LinearRegression()
lin_reg2.fit(x_poly,y)


poly_reg3 = PolynomialFeatures(degree=4)
x_poly3 = poly_reg3.fit_transform(x)

lin_reg3 = LinearRegression()
lin_reg3.fit(x_poly3,y)


plt.scatter(X, Y)
plt.plot(x,lin_reg.predict(x),color='red')
plt.show()


plt.scatter(X, Y)
plt.plot(X,lin_reg2.predict(poly_reg.fit_transform(X)),color='red')
plt.show()

plt.scatter(X, Y)
plt.plot(X,lin_reg3.predict(poly_reg3.fit_transform(X)),color='red')
plt.show()

print('Polynomial R2 Değeri')
print(r2_score(Y,lin_reg2.predict(X)))

from sklearn.preprocessing import StandardScaler

sc1=StandardScaler()
x_olcekli=sc1.fit_transform(X)
sc2 = StandardScaler()
y_olcekli=sc2.fit_transform(Y)

from sklearn.svm import SVR

svr_reg = SVR(kernel = 'rbf')
svr_reg.fit(x_olcekli,y_olcekli)

plt.scatter(x_olcekli, y_olcekli)
plt.plot(x_olcekli,svr_reg.predict((x_olcekli)),color='red')
plt.show()

print('SVR R2 Değeri')
print(r2_score(y_olcekli,svr_reg.predict(x_olcekli)))



#Decision Tree Regression
from sklearn.tree import DecisionTreeRegressor
r_dt = DecisionTreeRegressor(random_state=0)
r_dt.fit(X,Y)

plt.scatter(X, Y)
plt.plot(X,r_dt.predict(X),color='red')
plt.show()

print('Decision Tree R2 Değeri')
print(r2_score(Y,r_dt.predict(X)))


#Random Forest Regression
from sklearn.ensemble import RandomForestRegressor
rf_reg = RandomForestRegressor(n_estimators=10,random_state=0,)
rf_reg.fit(X,Y.ravel())

print(rf_reg.predict([[6.6]]))

plt.scatter(X, Y)
plt.plot(X,rf_reg.predict(X),color='red')


print('Random Forest R2 Değeri')
print(r2_score(Y,rf_reg.predict(X)))


