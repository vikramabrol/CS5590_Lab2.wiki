**I. Introduction**

In this question, it is about a image classification. We will run a Convolutional Neural Network (CNN) on a image dataset. We have used 10 species monkey from Kaggle as our dataset for this question. 

**II. Objectives**

The objective for this question is to identify the image belongs to it specific label. It could not use tradition neural network because it is not feasible for image dataset. Convolution play a big role to identify the image in computer vision.

**III. Approaches/Methods**

We used Keras to process the image and identify the image from the dataset. In this dataset, there are 10 different species of data. The data will be pre-process with data generator. Next, will split data into train and test data. We will create few layers in the model and compile it. Then we will look at the accuracy and loss value in tensorboard. 

**IV. Workflow**

This is a big dataset. It use a long time to process the image and running the epochs. Even reduce the revolution of the image, it still take a long time to train the model. For this model, it needs to be done with data pre-processing for the image. 

Then, we use image generator to set the size of the image. 

Creating layer for the model.

**V. Datasets (if applicable)**

Dataset is from Kaggle and there is close 1400 images in the dataset. 

**VI. Parameters**

We run 20 epochs, learning rate=0.0001, batch size=128, activation= relu and 2 dense layers with different number of parameter. 

**VII. Evaluation & Discussion**

In this question, it is a huge image sets to process. It took long time to process and has many pre-processing for the image in order to capture the image clearer. The accuracy level of this classification is **

Confusion matrix also created to show the accuracy in different species.

**VIII. Conclusion**

This question is a big project, it takes a long time to process and with the alternative method to run it, which is Google Colab, the program could not process for the dataset, even reduce the size of the image. After searching on web for a week, it still could not find a good way, unless we only using 3 species to do the classification, reduce the number of images in order to do it. However, after running in the local machine, the result has showed the accuracy. **