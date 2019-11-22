# Lab Assignment 2

## Question 4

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

* A sequential model is implemented along with word embedding and multiple 1D convolution neural network layers.
```
# Number of features
# print(input_dim)
model = Sequential()
# Add Embedding
model.add(Embedding(vocab_size, 32, input_length=max_review_len))
model.add(Conv1D(filters=128, kernel_size=3, padding='same', activation='relu'))
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.2))
model.add(Conv1D(filters=64, kernel_size=3, padding='same', activation='relu'))
model.add(MaxPooling1D(pool_size=2))
model.add(Conv1D(filters=32, kernel_size=3, padding='same', activation='relu'))
model.add(MaxPooling1D(pool_size=2))
model.add(Flatten())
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
![Model](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_4/Model_Summary.PNG)

#### V. Datasets (if applicable)
[dataset](https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews/data)

#### VI. Parameters

Learning Rate = 0.001
batch_size = 256
optimizer = adam
activation function = relu
epochs = 25
Validation loss of about 96% is observed with a gain of about 10% after training. Validation accuracy of about 63% is achieved. Here are the screenshots
![4_Validation](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_4/4_validation.PNG)

#### VII. Evaluation & Discussion
A text classification model is evaluated using CNN on a movie review dataset. We tried different number of layers, different learning rates and different optimizers which achieve varying level of accuracy. However, we achieved the lower validation loss with batch size of 256, adam optimizer, relu activation function and 25 epochs. We tried multiple variables for this method and struggled quite a bit in coming up with validation losses that trended lower. There seems to be more of a trial and error when it comes to try to achieve higher accuracy on validation dataset and we didn't observe a sure shot way of achieving this but a rather more vague idea of how to approach this.

#### VIII. Conclusion

A convolution neural network text classification using Keras libraries is performed on a movie review dataset. A validation accuracy of 63% is achieved. Here are the screenshots of the code.

![Ques4](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_4/Question4_exe1.PNG)
![Ques4_a](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_4/Question4_exe2.PNG)
![Ques4_b](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_4/Question4_exe3.PNG)

#### IX. References

Class Notes
https://www.kaggle.com/chiranjeevbit/movie-review-prediction