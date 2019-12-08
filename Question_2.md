**I. Introduction**

In this question, it has presented logistic regression method on heart disease dataset. We are using Keras model to build the regression model. This regression model has show the loss and accuracy on tensorboard. At the same time, we compare model by changing 3 hyperparameters and the result will present in the result part. 

**II. Objectives**

We have apply the same dataset on question 1 as well. However, applying logistic regression in this dataset will achieve a better accuracy. In this model, there is a column "target", which is our responding variable for this dataset. It is present predict about the presence of heart disease. There are another 13 columns of variables used as control variables. 

**III. Approaches/Methods**

The method we used in this dataset is logistic regression model. We have target as Y variable, which is belongs to categorical variable. Hence, we need to normalize the categorical data. After that, we will split the data into train and test data. Next we will create network for the model. This is the *

**IV. Workflow**

In this question, we import the data set into data frame and assign 'Target' as Y variable and the rest as X variable. After that, we check if there is null. Moreover, we normalize the Y variable to conduct a logistic regression. 

Split train and test data with 20% of test data. 
```
data = pd.read_csv('heart.csv')
print(data.describe)

#Clean data
nulls = pd.DataFrame(data.isnull().sum().sort_values(ascending=False)[:25])
nulls.columns  = ['Null Count']
nulls.index.name  = 'Feature'
print(nulls)

data = data.dropna(axis=0)
data.hist(figsize = (12, 12))
plt.show(block=False)

#train data
x = np.array(data.drop(['target'], 1))
y = np.array(data['target'])

x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x, y, test_size = 0.2)
```
Then created few layers for the model with activation 'sigmoid' and 'softmax'. At the same time, we also create later with 'relu'. The result is compare between difference hyperparameter. 
```
#creating network
model = Sequential()
model.add(Dense(13, input_dim=13, activation='sigmoid', kernel_initializer='normal'))
model.add(Dense(13, kernel_initializer='normal', activation='sigmoid'))
model.add(Dense(2, activation='softmax'))

#compile model
epochs = 200
lrate = 0.001
adam = Adam(lr= lrate)
model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['accuracy'])
print(model.summary())

#tensor board
tb = keras.callbacks.TensorBoard(log_dir=f".\logs\Tensors", histogram_freq=0,write_graph=True, write_images=True)

history=model.fit(x_train, Ytrain, validation_data=(x_test, Ytest),epochs=200, batch_size=10, verbose = 10, callbacks=[tb])
```

Changing 3 hyperparameter
```#creating network
model = Sequential()
model.add(Dense(13, input_dim=13, activation='relu', kernel_initializer='normal'))
model.add(Dense(13, kernel_initializer='normal', activation='relu'))
model.add(Dense(2, activation='softmax'))

#compile model
epochs = 200
lrate = 0.001
model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])
print(model.summary())

#tensor board
tb = keras.callbacks.TensorBoard(log_dir=f".\logs\Tensors", histogram_freq=0,write_graph=True, write_images=True)

history=model.fit(x_train, Ytrain, validation_data=(x_test, Ytest),epochs=100, batch_size=5, verbose = 10, callbacks=[tb])
```

**V. Datasets (if applicable)**

Same as question 1.

**VI. Parameters**

In creating the network, there are few layers in the model creation. The learning rate = 0.001, batch size = 10 and optimizer = Adam. We run this with epochs=200

For the different hyperparameter, which activation= relu, batch size= 5 and optimizer= SGD. The accuracy will show in the result.

**VII. Evaluation & Discussion**

The result has show in tensorboard for the loss and accuracy value. At the same time, the result show that with:
Model:
```
Accuracy: 90.16%
Test  loss: 34.42661322531153
```
Model 2:
```
Accuracy: 52.46%
Test  loss: 69.27749465723507
```
Tensorboard
![TensorBoard](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_2/Q2_loss.png)
![TensorBoard](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_2/Q2_accuracy.png)


**VIII. Conclusion**

In conclusion, model 1 has show a better accuracy compare to model 2. Logistic model is better use sigmoid for the network layer. 

**Reference**

Class note