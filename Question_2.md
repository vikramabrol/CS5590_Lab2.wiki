**I. Introduction**

In this question, it has presented logistic regression method on heart disease dataset. We are using Keras model to build the regression model. This regression model has show the loss and accuracy on tensorboard. At the same time, we compare model by changing 3 hyperparameters and the result will present in the result part. 

**II. Objectives**

We have apply the same dataset on question 1 as well. However, applying logistic regression in this dataset will achieve a better accuracy. In this model, there is a column "target", which is our responding variable for this dataset. It is present predict about the presence of heart disease. There are another 13 columns of variables used as control variables. 

**III. Approaches/Methods**

The method we used in this dataset is logistic regression model. We have target as Y variable, which is belongs to categorical variable. Hence, we need to normalize the categorical data. After that, we will split the data into train and test data. Next we will create network for the model. This is the *

**IV. Workflow**

In this question, we import the data set into data frame and assign 'Target' as Y variable and the rest as X variable. After that, we check if there is null. Moreover, we normalize the Y variable to conduct a logistic regression. 

Split train and test data with 20% of test data. 

Then created few layers for the model with activation 'sigmoid' and 'softmax'. At the same time, we also create later with 'relu'. The result is compare between difference hyperparameter. 

**V. Datasets (if applicable)**

Same as question 1.

**VI. Parameters**
In creating the network, there are few layers in the model creation. The learning rate = 0.001, batch size = 10 and optimizer = Adam. We run this with epochs=200

For the different hyperparameter, which activation= relu, batch size= 5 and optimizer= ?. This has show the accuracy with ??

**VII. Evaluation & Discussion**

The result has show in tensorboard for the loss and accuracy value. At the same time, the result show that this model has 86% of accuracy. 

**VIII. Conclusion**
In conclusion, the sigmoid show a better accuracy compare to 