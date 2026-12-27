import os
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "12000000")
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","5")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras as k

codes = ['akiec','bcc','bkl','df','mel','nv','vasc']
names = ['Actinic keratosis / intraepithelial carcinoma','Basal cell carcinoma',
         'Benign keratosis-like lesion','Dermatofibroma','Melanoma','Melanocytic nevus','Vascular lesion']
views = ['Original','Flipped','Brighter','Darker','Rotated']
size = 160

def decode(data):
    image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Unreadable image')
    return cv2.cvtColor(cv2.resize(image,(size,size),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)

def variations(x):
    rotation = cv2.getRotationMatrix2D((80,80),7,1)
    return np.stack([x,cv2.flip(x,1),cv2.add(x,(12,12,12,0)),cv2.subtract(x,(12,12,12,0)),
                     cv2.warpAffine(x,rotation,(size,size),borderMode=cv2.BORDER_REFLECT)])

def backbone(weights=None):
    base=k.applications.MobileNetV2(weights=weights,include_top=False,input_shape=(size,size,3))
    base.trainable=False
    return base

def normalize(x):
    return x.astype('float32') / 127.5 - 1

def head(units,dropout):
    return k.Sequential([k.Input((1280,)),k.layers.Dense(units,activation='relu'),
                         k.layers.Dropout(dropout),k.layers.Dense(7)])

def infer(base,model,x,temp):
    maps=base(normalize(variations(x)),training=False)
    with tf.GradientTape() as tape:
        tape.watch(maps)
        logits=model(tf.reduce_mean(maps,axis=(1,2)),training=False)
        target=tf.reduce_max(logits[0])
    grad=tape.gradient(target,maps)[0]
    heat=tf.nn.relu(tf.reduce_sum(maps[0]*tf.reduce_mean(grad,axis=(0,1)),axis=-1)).numpy()
    heat=cv2.resize(heat/(heat.max()+1e-8),(size,size))
    color=cv2.applyColorMap(np.uint8(255*heat),cv2.COLORMAP_INFERNO)[:,:,::-1]
    return tf.nn.softmax(logits/temp).numpy(),cv2.addWeighted(x,.65,color,.35,0)
