import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import datasets, layers, models

# The dataset inside of keras , we need to call a load f'n and store the data in training and testing tuples
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

# Normalize the data because pixels are classified from 0 to 255 and we scale it from 0 to 1

train_images, test_images = train_images / 255.0, test_images / 255.0

#The above steps are for preparing the data for model to train 

#Define class names , which we are going to classify the images into 

class_names=['Plane','Car','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']

# Now we are going to visualize the data to understand it better

for i in range(16):
    plt.subplot(4,4,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(train_images[i],cmap=plt.cm.binary)
    plt.xlabel(class_names[train_labels[i][0]])

plt.show()

# It is not taht easy to visualize the images because of teh low iumage quality and the small size of the images but we can see that there are some patterns in the images which we can use to classify them

# Reducing the number of images into neural network , it saves a lot of time but the accuracy is not that good

train_images = train_images[:20000]
train_labels = train_labels[:20000]
test_images = test_images[:4000]
test_labels = test_labels[:4000]

#Building a neural network

model = models.Sequential()
model.add(layers.Conv2D(32,(3,3),activation='relu',input_shape=(32,32,3)))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64,(3,3),activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64,(3,3),activation='relu'))
#We flatten whatever we get from the convolutional layers and max pooling layers and feed it into a dense layer which is a fully connected layer
model.add(layers.Flatten())
model.add(layers.Dense(64,activation='relu'))
model.add(layers.Dense(10,activation='softmax'))

# We have to compile the model before we can train it
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])

# Now we are going to train the model using the fit method and we will pass the training data and the number of epochs we want to train for

model.fit(train_images,train_labels,epochs=10,validation_data=(test_images,test_labels))

#Before training we test and evaluate the model on the test data to see how well it performs on unseen data and also save the model for future use

loss,accuracy = model.evaluate(test_images,test_labels)
print(f"Test loss: {loss}")
print(f"Test accuracy: {accuracy}")

model.save('image_classifier.keras')
