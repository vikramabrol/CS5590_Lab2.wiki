**I. Introduction**

In this question, it is about a image classification. We will run a Convolutional Neural Network (CNN) on a image dataset. We have used 10 species monkey from Kaggle as our dataset for this question. 

**II. Objectives**

The objective for this question is to identify the image belongs to it specific label. It could not use tradition neural network because it is not feasible for image dataset. Convolution play a big role to identify the image in computer vision.

**III. Approaches/Methods**

We used Keras to process the image and identify the image from the dataset. In this dataset, there are 10 different species of data. The data will be pre-process with data generator. Next, will split data into train and test data. We will create few layers in the model and compile it. Then we will look at the accuracy and loss value in tensorboard. 

**IV. Workflow**

This is a big dataset. It use a long time to process the image and running the epochs. Even reduce the revolution of the image, it still take a long time to train the model. For this model, it needs to be done with data pre-processing for the image. 

Then, we use image generator to set the size of the image. 

```
cols = ['Label','Latin Name', 'Common Name','Train Images', 'Validation Images']
df = pd.read_csv("monkey_labels.txt", names=cols, skiprows=1)
print(df)

df = df['Common Name']
print(df)

height=150
width=150
channels=3
batch_size=128
seed=1337

train_dir = Path('training/training')
test_dir = Path('validation/validation')

# Training generator
train_datagen = ImageDataGenerator(rotation_range = 30
                                   ,rescale=1. / 255,
                                   shear_range=0.2,
                                   zoom_range=0.2,
                                   horizontal_flip=True)
train_generator = train_datagen.flow_from_directory(train_dir,
                                                    target_size=(height,width),
                                                    batch_size=batch_size,
                                                    seed=seed,
                                                    class_mode='categorical')

# Test generator
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(test_dir,
                                                  target_size=(height,width),
                                                  batch_size=batch_size,
                                                  seed=seed,
                                                  class_mode='categorical')

train_num = train_generator.samples
validation_num = test_generator.samples
```
Creating layer for the model.
```
model = Sequential()
model.add(Conv2D(32, kernel_size=(3, 3),activation='relu',input_shape=(150,150,3)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(512,activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(256,activation='relu'))
model.add(Dense(10, activation='softmax'))

model.compile(Adam(lr=0.0001),loss="categorical_crossentropy", metrics=["accuracy"])

```

**V. Datasets (if applicable)**

Dataset is from Kaggle and there is close 1400 images in the dataset. 
[dataset](https://www.kaggle.com/slothkong/10-monkey-species)

**VI. Parameters**

We run 20 epochs, learning rate=0.0001, batch size=128, activation= relu and 2 dense layers with different number of parameter.

```#tensor board
tb = keras.callbacks.TensorBoard(log_dir=f".\logs\Tensors", histogram_freq=0,write_graph=True, write_images=True)

history = model.fit_generator(train_generator,
        steps_per_epoch=train_num/batch_size,
          epochs=20,
          verbose=1,
          validation_data=test_generator,
          validation_steps=validation_num/batch_size,
        callbacks=[tb])

model.summary()
``` 


**VII. Evaluation & Discussion**

In this question, it is a huge image sets to process. It took long time to process and has many pre-processing for the image in order to capture the image clearer. The accuracy level of this classification is show as follow.

![Accuracy_Comparison](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_3/Figure_1.png)

![Loss_Comparison](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_3/Figure_2.png)

Confusion matrix also created to show the accuracy in different species.

![Confusion Matrix](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_3/confusion%20matrix.png)

Tensorboard

![Tensorflow](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_3/tb_accuracy.png)

![Tensorflow](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_3/tb_loss.png)

**VIII. Conclusion**

This question is a big project, it takes a long time to process and with the alternative method to run it, which is Google Colab, the program could not process for the dataset, even reduce the size of the image. After searching on web for a week, it still could not find a good way, unless we only using 3 species to do the classification, reduce the number of images in order to do it. However, after running in the local machine, the result has showed the accuracy. 

![Precision](https://github.com/vikramabrol/CS5590_Lab2/blob/master/Screenshots/Question_3/precision%20figure.png)

**Reference**

Class notes

Image data pre-processing- https://keras.io/preprocessing/image/