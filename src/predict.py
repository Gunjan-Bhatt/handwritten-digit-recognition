import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

def main():
 parser=argparse.ArgumentParser(description='Predict a handwritten digit')
 parser.add_argument('--image',required=True,help='Path to a digit image')
 args=parser.parse_args()
 model_path=Path(__file__).resolve().parents[1]/'models'/'mnist_cnn.keras'
 if not model_path.exists(): raise FileNotFoundError('Train first: python src/train.py')
 image=Image.open(args.image).convert('L').resize((28,28))
 array=np.asarray(image,dtype='float32')/255.0
 if array.mean()>.5: array=1.0-array
 probs=tf.keras.models.load_model(model_path).predict(array[None,...,None],verbose=0)[0]
 print(f'Predicted digit: {int(np.argmax(probs))}')
 print(f'Confidence: {float(np.max(probs)):.2%}')
if __name__=='__main__': main()
