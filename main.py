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


# After training the model from model_trainer file , we are going to load the model and do the further proceedings

model=models.load_model('image_classifier.keras')


# No we take images and classify them using this model

img = cv.imread('deer.png')

if img is None:
    print("Image not found. Check file path.")
    exit()
img=cv.cvtColor(img,cv.COLOR_BGR2RGB)
#  Force correct size
img = cv.resize(img, (32, 32), interpolation=cv.INTER_AREA)

print("Shape after resize:", img.shape)

plt.imshow(img, cmap=plt.cm.binary)

prediction=model.predict(np.array([img])/255.0)
index=np.argmax(prediction)
print(" The Prediction is : ",class_names[index])