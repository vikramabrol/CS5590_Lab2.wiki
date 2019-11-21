# Lab Assignment 2

## Question 1

#### I. Introduction

This program builds a linear regression model on a Kaggle dataset using Keras. We tried multiple datasets but this seemed to work better with the heart rate dataset from question 2. Epoch loss and accuracy are plotted on TensorBoard. The learning rate, batch size, optimizer and activation functions are changed and resulting loss and accuracy are observed.

#### II. Objectives

This program implements auto-encoding on MNIST dataset of gray scale images of numbers which are 28 x 28 in size and we encode a particular image to a lower dimension size and then we implement decoding on this image back to it's original size of 28 x 28. We picked 64 as the size of lower dimension though the popular choice seems to be 32. We expect to see the same number as output. We use Keras library of models and layers to implement this.

#### III. Approaches/Methods

We'll use the Keras tensorflow libraries to model this method. We import the MNIST dataset into test and train data sets, normalize the data between 0 and 1 numbers which is a common practice for normalizing images. We apply keras model library to encode and decode the input images, hidden layers for auto encoding are applied to train data. Model is run for 60 epochs which seem to attain a validation loss of about 11% is achieved.

#### IV. Workflow

In this program, 
* We import the MNIST dataset and split it into test and training data.
* Convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
```
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()
# process the data
# 1. convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
dimData = np.prod(train_images.shape[1:])
train_data = train_images.reshape(train_images.shape[0], dimData)
test_data = test_images.reshape(test_images.shape[0], dimData)
```
* Images are normalized on a scale of 0 to 1.
```
# convert data to float and scale values between 0 and 1
train_data = train_data.astype('float')
test_data = test_data.astype('float')
# scale data
train_data /= 255.0
test_data /= 255.0
```
* We compress the image down to a lower dimension space.
* We apply encoding on this lower dimensional image (64).
```
# Autoencoding - encoding and decoding an image
# For autoencoder model, we need to define an input image, encoding and then decoding an output image
input_image = layers.Input(shape=(dimData,))
encoded_dimension = 64
# Encoding the image to a smaller dimension
encoded_image = layers.Input(shape=(encoded_dimension,))
```
* Keras models are applied

```
# adding multiple hidden layers
encoded_layer = Dense(encoded_dimension, activation='relu', input_shape=(dimData,))(input_image)
decoded_layer = Dense(dimData, activation='relu', input_shape=(dimData,))(encoded_layer)

# Encode model
model_encode = models.Model(input_image, encoded_layer)
print("Summary of Encoding model \n")
model_encode.summary()

# Autoencode model
model_autoencode = models.Model(input_image, decoded_layer)
print("Summary of Auto-encoding model \n")
model_autoencode.summary()
# Applying autoencoding layer to the input image
model_decode = models.Model(encoded_image, model_autoencode.layers[-1](encoded_image))
print("Summary of Decoding model \n")
model_decode.summary()

adadelta = keras.optimizers.Adadelta(lr=1.0, rho=0.95)

model_autoencode.compile(optimizer=adadelta, loss='binary_crossentropy', metrics=['accuracy'])
history = model_autoencode.fit(train_data, train_data, batch_size=256, epochs=60, verbose=1,
                   validation_data=(test_data, test_data))
```

#### V. Datasets (if applicable)
MNIST dataset of 28 by 28 images.

#### VI. Parameters
MNIST dataset of 28 x 28 images. Here are the data models summary

![Question_7](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Model_Summary.PNG)
![Question_7](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Model_Decode_Summary.PNG)

#### VII. Evaluation & Discussion
Model is evaluated and a model validation loss of about 11% is achieved. We tried different number of layers, different learning rates and different optimizers which achieve varying level of accuracy. However, we achieved the lower validation loss with current set of parameters.

#### VIII. Conclusion
Auto-encoding is applied to MNIST image dataset, a particular image is encoded and then decoded. Here are the screenshots.

Here's the screenshot of the test image and the decoded image.
![Question_7](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_7_Test_Image.PNG)
![Question_7](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_7_decoded_image.PNG)

Here's the link to code
[Question_7](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Python%20Code/Question_7.py)

#### IX. References

Class Notes
https://towardsdatascience.com/how-to-generate-new-data-in-machine-learning-with-vae-variational-autoencoder-applied-to-mnist-ca68591acdcf

