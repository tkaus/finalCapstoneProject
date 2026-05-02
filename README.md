# finalCapstoneProject
Includes all the code for the app and all the training and testing scripts used for training and verifying the model.

## finalModels folder contains the model 
This directory contains the original .keras model and its labels and performance statistics. The iosModel contains the 
coreML model used in the IOS app as well as an unused TFlite model that was created as a backup in case the coreML model 
could not be created or used. 

### Plant Disease Detector and Plant Disease Detector.xcodeproj 
Contains the code used to build the app and run the model.

#### Sources 
PlantVillage Dataset: https://github.com/spMohanty/PlantVillage-Dataset 
PlantDoc Dataset: https://github.com/pratikkayal/PlantDoc-Dataset 
