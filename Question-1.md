# Lab Assignment 2

## Question 1

#### I. Introduction

This program builds a linear regression model on a Kaggle [dataset](https://www.kaggle.com/ronitf/heart-disease-uci) using Keras. We tried multiple datasets but this seemed to work better with the heart rate dataset from question 2. Epoch loss and accuracy are plotted on TensorBoard. The learning rate, batch size, optimizer and activation functions are changed and resulting loss and accuracy are observed.

#### II. Objectives

This program implements regression analysis on heart disease uci dataset. The analysis is done on a subset (14) columns of this database. A sequential model is applied, multiple hidden dense layers are applied with varying arguments and a final dense layer with one output is observed. We try to train the model and predict target ([y]) values. Loss and accuracy are observed, arguments are changed and their effect on the regression model is to be observed.

#### III. Approaches/Methods

We'll use the Keras tensorflow libraries to model this method. We import the heart disease uci dataset into test and train data sets. Target column is characterized as y and everything else is separated into X data set. Test and train split is applied on the x and y. We apply keras sequential model library, dense network layers with multiple hidden layers is applied to the training data Model is run for 100 epochs which seem to attain a validation loss of about 12% is achieved.

#### IV. Workflow

In this program, 
* We import the heart disease UCI dataset. X and Y are selected and data is split into test and training data.

```
df = pd.read_csv('heart.csv', encoding='latin-1')

# df = df.select_dtypes(include=[np.number]).interpolate().dropna()
print(df.head())
y = df.target.values
x = df.drop(['target'], axis = 1)

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)
```
* Data is scaled for a better fit
```
scaler = preprocessing.StandardScaler()
scaler.fit(X_train)
x_train_scale = scaler.transform(X_train)
x_test_scale = scaler.transform(X_test)
```
* We implement the sequential model with multiple hidden layers and a final connected output.
```
model = Sequential()
DROPOUT = 0.2
#correct input_dim
model.add(layers.Dense(16,input_dim=13, kernel_initializer='normal', activation='relu'))
model.add(layers.Dense(32,input_dim=13, kernel_initializer='normal', activation='relu'))
# model.add(layers.Dense(64,input_dim=13, kernel_regularizer=regularizers.l2(0.01)))
model.add(Dropout(DROPOUT))
#change the output to softmax
model.add(layers.Dense(1))
```
* Model is compiled and fit. Loss and accuracy are plotted on tensorboard
```
sgd = SGD(lr=0.001, momentum=0.9, nesterov=False)
adam = Nadam(lr=0.002, beta_1=0.9, beta_2=0.999, epsilon=1e-08, schedule_decay=0.004)
model.compile(loss='mean_squared_error',optimizer=sgd,metrics=['acc'])

tensorboard = TensorBoard(log_dir=f".\logs\Tensors")
history = model.fit(x_train_scale, y_train, epochs=100, verbose=True, validation_data=(x_test_scale, y_test), batch_size=8, callbacks=[tensorboard])

[test_loss, test_acc] = model.evaluate(x_test_scale, y_test)
print("Evaluation result on Test Data : Loss = {}, accuracy = {}".format(test_loss, test_acc))
```
#### V. Datasets (if applicable)
[dataset](https://www.kaggle.com/ronitf/heart-disease-uci)

#### VI. Parameters

Learning Rate = 0.001
batch_size = 8
optimizer = sgd
activation function = relu

Validation loss of about 11% is achieved and validation accuracy of about 86%. Here are the screenshots
![TensorBoard1](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Tensor1.PNG)
![Loss_Comparison](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Loss_Comparison.png)
![Accuracy_Comparison](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Accuracy_Comparison.png)

Learning Rate = 0.002
batch_size = 16
optimizer = adam
activation function = relu

Validation loss of about 15% is achieved and validation accuracy of about 80%. Here are the screenshots
![TensorBoard1](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Tensor2.PNG)
![Loss_Comparison](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Loss_Comparison_2.png)
![Accuracy_Comparison](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Accuracy_Comparison_2.png)

Learning Rate = 0.002
batch_size = 8
optimizer = rmsprop
activation function = sigmoid

Validation loss of about 12% is achieved and validation accuracy of about 82%. Here are the screenshots
![TensorBoard1](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Tensor3.PNG)
![Loss_Comparison](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Loss_Comparison_3.png)
![Accuracy_Comparison](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Accuracy_Comparison_3.png)

#### VII. Evaluation & Discussion
Model is evaluated and a model validation loss of about 11% is achieved with sgd optimizer and learning rate of 0.001. We tried different number of layers, different learning rates and different optimizers which achieve varying level of accuracy. However, we achieved the lower validation loss with batch size of 8, sgd optimizer, relu activation function and 100 epochs. We tried multiple datasets but this one seemed to be a good fit for regression analysis.

#### VIII. Conclusion

A regression analysis using Keras libraries is performed on heart rate uci dataset. A validation accuracy of 86% is achieved. Here are the screenshots of the code.

![Ques1](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Question_1exe1.PNG)
![Ques1_a](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Question_1exe2.PNG)
![Ques1_b](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_1/Question_1exe3.PNG)

#### IX. References

Class Notes


