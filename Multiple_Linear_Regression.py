import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')
iris_data = pd.read_csv(r"/content/IRIS.csv")
iris_data
iris_data.shape
iris_data.isnull().sum()
iris_data.dtypes
iris_data.describe()
sns.distplot(a=iris_data['sepal_length'],hist=False)
plt.title('Normality Test - sepal_length')
plt.show()
#good range for skewness = -1 to +1
iris_data['sepal_length'].skew()
#A skewness value of 0.3149 indicates a mildly positive skewness, meaning the distribution has a slight asymmetry with a longer tail on the right side, but it's still relatively close to a symmetrical distribution
#good range for kurtosis = -2 to +2
iris_data['sepal_length'].kurtosis()
#Less Extreme Outliers: The data has fewer extreme values than a normal distribution.

#Flatter Peak: The center of the distribution is more spread out rather than sharply peaked.

#Broad Dispersion: The values are more evenly distributed across the range.
sns.distplot(a=iris_data['sepal_width'],hist=False)
plt.title('Normality Test - sepal_width')
plt.show()
iris_data['sepal_width'].skew()
iris_data['sepal_width'].kurtosis()
sns.distplot(a=iris_data['petal_length'],hist=False)
plt.title('Normality Test - petal_length')
plt.show()
iris_data['petal_length'].skew()
iris_data['petal_length'].kurtosis()
sns.distplot(a=iris_data['petal_width'],hist=False)
plt.title('Normality Test - petal_width')
plt.show()
iris_data['petal_width'].skew()
iris_data['petal_width'].kurtosis()
from scipy import stats
stats.probplot(x = iris_data['sepal_length'],dist='norm',plot=plt)
plt.show()
stats.probplot(x = iris_data['sepal_width'],dist='norm',plot=plt)
plt.show()
stats.probplot(x = iris_data['petal_length'],dist='norm',plot=plt)
plt.show()
stats.probplot(x = iris_data['petal_width'],dist='norm',plot=plt)
plt.show()
import seaborn as sns
sns.set_style(style='darkgrid')
sns.pairplot(iris_data)
iris_new_data= iris_data.drop(columns=['species'])
iris_new_data
#correlation matrix
iris_new_corr_matrix = iris_new_data.corr()
iris_new_corr_matrix
sns.heatmap(iris_new_data_matrix,annot=True)
#Build model
import statsmodels.formula.api as smf
model = smf.ols('petal_length~sepal_length+sepal_width+petal_width',data=iris_new_data).fit()
model.rsquared
model.summary()
#Coefficients
model.params
#t and p-Values
print(model.tvalues, '\n', model.pvalues)
#R squared values
(model.rsquared,model.rsquared_adj)
rsq_sepal_length = smf.ols('sepal_length~sepal_width+petal_length+petal_width',data=iris_new_data).fit().rsquared
vif_speal_length = 1/(1-rsq_sepal_length)
rsq_sepal_width = smf.ols('sepal_width~sepal_length+petal_length+petal_width',data=iris_new_data).fit().rsquared
vif_sepal_width = 1/(1-rsq_sepal_width)
rsq_petal_length = smf.ols('petal_length~sepal_length+sepal_width+petal_width',data=iris_new_data).fit().rsquared
vif_petal_length = 1/(1-rsq_petal_length)
rsq_petal_width = smf.ols('petal_width~sepal_length+sepal_width+petal_length',data=iris_new_data).fit().rsquared
vif_petal_width = 1/(1-rsq_petal_width)

# Storing vif values in a data frame
d1 = {'Variables':['SL','SW','PL','PW'],'VIF':[vif_speal_length,vif_sepal_width,vif_petal_length,vif_petal_width]}
Vif_frame = pd.DataFrame(d1)
Vif_frame
