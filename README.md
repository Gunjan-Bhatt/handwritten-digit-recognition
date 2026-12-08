# Handwritten Digit Recognition

A Convolutional Neural Network (CNN) that classifies handwritten digit images into classes 0–9 using the MNIST dataset.

## Pipeline
MNIST images → normalization → CNN training → test evaluation → saved model → single-image prediction.

## Setup
```bash
pip install -r requirements.txt
```

## Train and evaluate
```bash
python src/train.py
```
The first run downloads MNIST using TensorFlow/Keras. The script prints test loss and test accuracy and saves the model to `models/mnist_cnn.keras`.

## Predict a custom image
```bash
python src/predict.py --image path/to/digit.png
```
Use a clear image containing one digit. The script converts it to grayscale, resizes it to 28×28, and predicts a class. Custom handwriting may need preprocessing to match the MNIST style.

## Model
Two convolution/max-pooling blocks followed by dropout and dense layers with a 10-class softmax output.

## Notes
No accuracy value is claimed until the training script is executed. The saved model is generated locally and is excluded from Git.

## License
MIT
