# Lab Assignment 2

## Question 5

#### I. Introduction

In this program we implement text classification on the movie review dataset from [Kaggle](https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews/data) using Keras libraries and Long Short Term memory (LSTM) model. Google colab was used to run the program faster.

#### II. Objectives

The objective of this program is to perform text classification on the movie review dataset using LSTM model and achieve high validation accuracy and low validation loss. The dataset is composed of two tab separated files, train.tsv for training data that includes phrases that we need to classify and sentiment labels that we need to predict. The second file is tab separated test.tsv that includes phrases that we can use to predict the sentiment.

#### III. Approaches/Methods

We'll use the Keras tensorflow libraries to model this method. We import the training and test data files, we'll take the training data and split it into training and validation sets. We tokenize and sequence pad the data. A sequential model of neural network is implemented on this dataset, word embedding is done up to the maximum length of the phrase. LSTM layer is added which in turn consists of 4 interacting layers (3 sigmoid and 1 tanh). A dense hidden layer of neural network is added on top of this along with a dropout rate of 30%. A final connected layer of 5 outputs is added (0, 1, 2, 3, 4 for sentiment labels). Model is compiled and fit, validation loss and accuracy are observed. We were able to achieve about 62% of accuracy.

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
* We tokenize the phrases, find maximum length of the words and pad our X and Y train sequences up to the maximum length.
```

# tokenizing data
tokenizer = Tokenizer(num_words=1000)
tokenizer.fit_on_texts(X_train.values)
vocab_size = len(tokenizer.word_index) + 1

# Embedding
max_review_len = max([len(s.split()) for s in X_train.values])
print(max_review_len)
vocab_size = len(tokenizer.word_index) + 1
X_train = tokenizer.texts_to_sequences(X_train)
X_val = tokenizer.texts_to_sequences(X_val)
X_test = tokenizer.texts_to_sequences(sentences_test)

X_train = sequence.pad_sequences(X_train, maxlen=max_review_len)
X_val = sequence.pad_sequences(X_val, maxlen=max_review_len)
X_test = sequence.pad_sequences(X_test, maxlen=max_review_len)
```

* A sequential model is implemented along with word embedding and LSTM layer and a dense layer, also a drop out layer with 30%.
```
# Number of features
# print(input_dim)
model = Sequential()
# Add Embedding
model.add(Embedding(vocab_size, 100, input_length=max_review_len))
model.add(LSTM(units=128, dropout=0.2, recurrent_dropout=0.2))
model.add(Dropout(0.3))
model.add(Dense(100, activation='relu', kernel_constraint=maxnorm(1)))
model.add(Dropout(0.3))

```
* A final connected layer of 5 outputs is added (0, 1, 2, 3, 4 for sentiment labels). Model is compiled and fit, validation loss and accuracy are observed.
```
# Output
model.add(Dense(5, activation='softmax'))
lrate = 0.01
epochs = 25
decay = lrate/epochs
sgd = SGD(lr=lrate, momentum=0.9, decay=decay, nesterov=False)
adam = keras.optimizers.Nadam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-08, schedule_decay=0.004)
model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=epochs, verbose=True, validation_data=(X_val, y_val), batch_size=256)
```
* Here is the compiled model summary
![Model](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_5/Model_Summary.PNG)

#### V. Datasets (if applicable)
[dataset](https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews/data)

#### VI. Parameters

Learning Rate = 0.001
batch_size = 256
optimizer = adam
activation function = relu
epochs = 25
Validation loss of about 96% is observed with a gain of about 10% after training. Validation accuracy of about 62% is achieved. Here are the screenshots
![5_Validation](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_5/5_validation.PNG)

#### VII. Evaluation & Discussion
A text classification model is evaluated using LSTM on a movie review dataset. We tried different number of layers, different learning rates and different optimizers which achieve varying level of accuracy. However, we achieved the lower validation loss with batch size of 256, adam optimizer, relu activation function and 25 epochs. The performance is very similar to the model implementation using CNN but the loss is a little more using LSTM. Also, it seems to run for a much longer time than CNN.

#### VIII. Conclusion

A LSTM text classification using Keras libraries is performed on a movie review dataset. A validation accuracy of about 62% is achieved. Here are the screenshots of the code.

![Ques5](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_5/Question5_exe1.PNG)
![Ques5_a](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_5/Question5_exe2.PNG)
![Ques5_b](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_5/Question5_exe3.PNG)

#### IX. References

Class Notes
https://www.kaggle.com/chiranjeevbit/movie-review-prediction