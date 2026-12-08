from pathlib import Path
import tensorflow as tf
from model import build_model
ROOT=Path(__file__).resolve().parents[1]
def main():
 (x_train,y_train),(x_test,y_test)=tf.keras.datasets.mnist.load_data()
 x_train=x_train.astype('float32')/255.0; x_test=x_test.astype('float32')/255.0
 x_train=x_train[...,None]; x_test=x_test[...,None]
 model=build_model(); model.summary()
 model.fit(x_train,y_train,epochs=5,batch_size=64,validation_split=.1)
 loss,acc=model.evaluate(x_test,y_test,verbose=0); print(f'Test loss: {loss:.4f}'); print(f'Test accuracy: {acc:.4f}')
 out=ROOT/'models'/'mnist_cnn.keras'; out.parent.mkdir(parents=True,exist_ok=True); model.save(out); print('Saved',out)
if __name__=='__main__': main()
