# Lab Assignment 2

## Question 3

#### I. Introduction

In this program we implement text classification on the movie review dataset from [Kaggle](https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews/data) using Keras libraries and convolution neural network (CNN). Google colab was used to run the program faster.

#### II. Objectives

The objective of this program is to perform text classification on the movie review dataset using convolution neural network (CNN) and achieve high validation accuracy and low validation loss. The dataset is composed of two tab separated files, train.tsv for training data that includes phrases that we need to classify and sentiment labels that we need to predict. The second file is tab separated test.tsv that includes phrases that we can use to predict the sentiment.

#### III. Approaches/Methods

We'll use the Keras tensorflow libraries to model this method. We import the training and test data files, we'll take the training data and split it into training and validation sets. We tokenize and sequence pad the data. A sequential model of neural network is implemented on this dataset, word embedding is done up to the maximum length of the phrase. Since data is one-dimensional, multiple layers of 1D convolution neural networks are added to the network. A final connected layer of 5 outputs is added (0, 1, 2, 3, 4 for sentiment labels). Model is compiled and fit, validation loss and accuracy are observed. We were able to achieve about 62% of accuracy.

#### IV. Workflow

In this program, 

* We import the training and test data files, we'll take the training data and split it into training and validation sets. X is the phrases column and y is the sentiment column. One hot encoding is performed on y. The X and y are used to split the dataset into training and validation datasets.

```
# from google.colab import files
# uploaded = files.upload()

df_train = pd.read_csv(io.BytesIO(uploaded['train.tsv']), encoding='latin-1', sep='\t')
df_test = pd.read_csv(io.BytesIO(uploaded['test.tsv']), encoding='latin-1', sep='\t')

# df = df.select_dtypes(include=[np.number]).interpolate().dropna()
print(df_train.head())
print(df_test.head())

sentences_train = df_train.Phrase
y_train = df_train.Sentiment
y_train = keras.utils.to_categorical(y_train.values)
# test data tsv
sentences_test = df_test.Phrase

# Splitting data into train and validation
X_train, X_val, y_train, y_val = train_test_split(sentences_train, y_train, test_size=0.2, random_state=1000)
```

#### V. Datasets (if applicable)
[dataset](https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews/data)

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
https://www.kaggle.com/chiranjeevbit/movie-review-prediction