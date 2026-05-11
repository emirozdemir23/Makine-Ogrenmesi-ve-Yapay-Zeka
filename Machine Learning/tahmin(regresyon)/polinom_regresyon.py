import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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










