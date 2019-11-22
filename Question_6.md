# Lab Assignment 2

## Question 6

#### I. Introduction

Here we compare the results from Question 4 and 5. We apply CNN and LSTM modeling for text classification of a movie review dataset from [Kaggle](https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews/data) and compare the analysis of the two methods. Google colab was used to run both programs to leverage GPU runtimes.

#### II. Objectives

The objective of this question is to analyze the comparison of text classification using LSTM and CNN models. The dataset is composed of two tab separated files, train.tsv for training data that includes phrases that we need to classify and sentiment labels that we need to predict. The second file is tab separated test.tsv that includes phrases that we can use to predict the sentiment. We train both the models with the same split data and test their performance.

#### III. Approaches/Methods

We'll compare the training accuracy, loss as well as validation accuracy and loss for the two methods and make a judgement on which method is better for text classification.

#### IV. Workflow

Here we compare the results of applying the two methods, 

* We are going to run both models for the following parameters 
Learning Rate = 0.001
batch_size = 256
optimizer = adam
activation function = relu
epochs = 25

##### CNN results

Training loss of about 0.8 and accuracy of about 0.68 is achieved. Validation loss of about 96% is observed with a gain of about 10% after training. Validation accuracy of about 63% is achieved. Here are the screenshots
![4_Validation](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_4/4_validation.PNG)

##### LSTM results
Training loss of about 0.85 and accuracy of about 0.85 and accuracy of 0.66 is achieved. Validation loss of about 96% is observed with a gain of about 10% after training. Validation accuracy of about 62% is achieved. Here are the screenshots
![5_Validation](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_5/5_validation.PNG)

#### V. Datasets (if applicable)
[dataset](https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews/data)

#### VI. Parameters

Learning Rate = 0.001
batch_size = 256
optimizer = adam
activation function = relu
epochs = 25

#### VII. Evaluation & Discussion
A text classification model is evaluated using CNN and LSTM on a movie review dataset. We tried different number of layers, different learning rates and different optimizers which achieve varying level of accuracy. However, we achieved the lower validation loss with batch size of 256, adam optimizer, relu activation function and 25 epochs on both methods. We tried multiple variables and struggled quite a bit in coming up with validation losses that trended lower. The LSTM method seems to run a lot slower compared to CNN method which also achieves marginally better accuracy. We tried running the model for 50 or a 100 epochs at which point the validation accuracy starts to suffer which points to overfitting problem. 

Here are results based off of 50 epochs, SGD optimizer and a batch size of 512.

##### CNN

Training loss of about 1.04 and accuracy of about 0.59 is achieved. Validation loss of about 1.05 is observed with a gain of about 15% after training. Validation accuracy of about 58% is achieved. Here are the screenshots
![4_Validation](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_4/4_validation_50.PNG)

##### LSTM

Training loss of about 1.10 and accuracy of about 0.57 is achieved. Validation loss of about 1.10 is observed with a gain of about 15% after training. Validation accuracy of about 57% is achieved. Here are the screenshots
![5_Validation](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_5/5_validation_50.PNG)

#### VIII. Conclusion

CNN method seems to perform slightly better than LSTM model for text classification. Even though the validation accuracy of the two methods is similar, it takes a lot more time to run the LSTM model and it has lower training accuracy. If time resources were a concern and training accuracy was of higher priority, CNN model should be picked.

#### IX. References

Class Notes
https://www.kaggle.com/chiranjeevbit/movie-review-prediction