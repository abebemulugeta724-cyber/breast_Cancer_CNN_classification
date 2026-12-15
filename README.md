# Breast Cancer Classification on BreastMNIST with a CNN

A convolutional neural network (CNN), built with TensorFlow/Keras, that classifies 28×28 breast ultrasound images as **Normal** (normal + benign) or **Malignant**, using the [BreastMNIST](https://medmnist.com/) dataset from MedMNIST v2.

## Results

Test set: 156 images, never seen during training.

| Metric | Score |
|---|---|
| Accuracy | 0.840 |
| Sensitivity (malignant found) | 0.595 |
| Specificity (normal correct) | 0.930 |
| ROC-AUC | 0.891 |
| MCC | 0.570 |

![Loss curve, confusion matrix and ROC curve](results.png)

## Dataset

BreastMNIST contains 780 grayscale breast ultrasound images, resized to 28×28 and already split by the dataset authors:

| Split | Images |
|---|---|
| Train | 546 |
| Validation | 78 |
| Test | 156 |

The original labels are `0 = malignant` and `1 = normal + benign`. The script flips them (`FLIP_LABELS = True`) so that **1 = Malignant** is the positive class for every metric.

## How it works

1. **Load data:** reads every PNG as grayscale, scales pixels to 0–1, and sorts each image into train, validation or test from its file name.
2. **Class weights:** malignant images are rarer (about 27%), so they get a larger weight in the loss.
3. **Model:** data augmentation (flip, rotation, zoom), three Conv2D + MaxPooling + Dropout blocks (32, 64, 128 filters), then Dense(128) and a 2-class softmax output. About 240,000 parameters.
4. **Training:** Adam optimizer, batch size 8, up to 100 epochs. Early stopping (patience 15) restores the weights from the epoch with the lowest validation loss.
5. **Evaluation:** confusion matrix, classification report, sensitivity, specificity, ROC-AUC and MCC on the test set.
6. **Plots:** loss curve, confusion matrix and ROC curve, saved to `results.png`.

## Author

Mulugeta Kebede
