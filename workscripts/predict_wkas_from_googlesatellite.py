# -*- coding: utf-8 -*-
"""
Created on Tue Jul 13 09:24:10 2021

@author: mkleebauer
"""
# =============================================================================
# predicting wkas from google satellite images, clipped using qgis atlas
# image resolution 1000x1000px (due to ResNet101 architecture) 
# RetinaNet - CNN - ResNet101
# =============================================================================

## zum verwenden retina_stored env auf dem appik 156 !

import keras
from keras_retinanet import models
from keras_retinanet.utils.image import read_image_bgr, preprocess_image, resize_image
from keras_retinanet.utils.visualization import draw_box, draw_caption
from keras_retinanet.utils.colors import label_color
from keras_retinanet.utils.gpu import setup_gpu

import tensorflow as tf

import matplotlib.pyplot as plt
import shapely
from shapely import wkb, ops as so, geometry as sg
from shapely.geometry import mapping, Polygon
import rasterio

from glob import glob
import pandas as pd
import numpy as np
import time
import cv2
import os
import re

# initialize serveral parameters
class_name = 'wind'
pattern = '*.tif'

compose = 'rgb'
storage_path_pictures = []

storage_path = '/share/data1/mkleebauer/check_wkas/'

validation_files = []
gsat_images= '/share/data1/mkleebauer/check_wkas/googlesat/'

# all images from folder gsat_images as list

for dir,_,_ in os.walk(gsat_images):
    validation_files.extend(glob(os.path.join(dir,'*.png')))     

len(validation_files)
print (validation_files)

validation = validation_files[0:10]

# =============================================================================
# load the trained model
# =============================================================================
model_path = os.path.join('/share/data1/mkleebauer/retinanet/wind/',
                          'wka_filterted_samples.h5')

model = models.load_model(model_path, backbone_name='resnet101')
labels_to_names = {0: 'wind'}

# =============================================================================
# predict and plot images as well as predicted bounding boxes - 
# testing predictign 10 images with graphical support
# =============================================================================

for file in validation:
    
    image = read_image_bgr(file) 
    # copy to draw on
    draw = image.copy()
    draw = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
    
    # preprocess image for network
    image = preprocess_image(image)
    image, scale = resize_image(image)
    
    # process image
    start = time.time()
    boxes, scores, labels = model.predict_on_batch(np.expand_dims(image, 
                                                                  axis=0))
    print("processing time: ", time.time() - start)
    
    # correct for image scale
    boxes /= scale
    # pv /= scale
    
    # add non max suppression to get rid of multiple boundingboxes at one location
    selected_indices = tf.image.non_max_suppression(boxes[0], 
                                                    scores[0], 
                                                    max_output_size = 1,  
                                                    iou_threshold=0.2, 
                                                    score_threshold=float('-inf'), 
                                                    name=None)
    
    selected_boxes = tf.gather(boxes[0], selected_indices)

    boxes_new = selected_boxes.numpy()
    
    # visualize detections
    for box, score, label in zip(boxes_new, scores[0], labels[0]):
        # scores are sorted so we can break
        if score < 0.3:
            break
    
        color = label_color(label)
        
        b = box.astype(int)
        draw_box(draw, b, color=color)
        
        caption = "{} {:.3f}".format(labels_to_names[label], score)
        draw_caption(draw, b, caption)
        
    plt.figure(figsize=(15, 15))
    plt.axis('off')
    plt.imshow(draw)
    plt.title('wka detection in single cutted dop : ' + file)
    plt.show()

# =============================================================================
# create a dateframe, in which all detected objects are writen
# =============================================================================
check_file = os.path.isfile(storage_path
                            + 'detected_wkas'
                            + '.csv')
if check_file:
    print ('check')
    
else: 
    f = open(storage_path + "detected_wkas" + ".csv", "w+")
    f.write("state_file,class_name,score,east,north\r")
    f.close()
    
df = pd.read_csv(storage_path + 'detected_wkas' 
                 + '.csv', sep=',')

# =============================================================================
# predict objects and write coordinates as well as score to dataframe
# =============================================================================

for file in validation_files:
    
    start = time.time()    
    image = read_image_bgr(file) 
    # preprocess image for network
    image = preprocess_image(image)
    image, scale = resize_image(image)
    # process image
    boxes, scores, labels = model.predict_on_batch(np.expand_dims(image, 
                                                                  axis=0))
    # correct for image scale
    boxes /= scale
    # filter overlapping boxes 
    selected_ind = tf.image.non_max_suppression(boxes[0], 
                                                scores[0], 
                                                max_output_size = 1,  
                                                iou_threshold=0.2, 
                                                score_threshold=float('-inf'), 
                                                name=None)
    
    selected_boxes = tf.gather(boxes[0], selected_ind)

    boxes_new = selected_boxes.numpy()

    for box, score, label in zip(boxes_new, scores[0], labels[0]):
        # scores are sorted so we can break
        if score < 0.3:
            break
                 
        x1 = int(box[0])
        y1 = int(box[1])
        x2 = int(box[2])
        y2 = int(box[3])
        
        mittelpunkt_x = x1 + ((x2 - x1)/2)
                
        mittelpunkt_y = y1 + ((y2 - y1)/2)
        
        rel_east = format(float(int(file[-15:-12])-100+ (mittelpunkt_x / 5)),'.1f')
        rel_east = rel_east.zfill(5)
        
        rel_north = format(float(str(int(file[-7:-4])+100- mittelpunkt_y / 5)),'.1f')
        rel_north = rel_north.zfill(5)
                
        east = str(file[-18:-15]) + str(rel_east)
        north = str(file[-11:-7]) + str(rel_north)
   
        print_geokoordinate_score = east + ' ' +  north
        print(print_geokoordinate_score)
        
        df = df.append(pd.DataFrame({'state_file': [file], 
                                     'class_name': [class_name], 
                                     'score' : [score], 
                                     'east': [east],
                                     'north': [north]}), 
                       ignore_index = True )
        
    print("processing time for" + file + " : ", time.time() - start)

df.to_csv(storage_path + "detected_wkas_germany_gsat_corrected"  + '.csv',  
                  sep=',',
                  index = True,
                  header= True)

# =============================================================================
# # bei der rechnung wurden korrdinaten mit 000. falsch formatiert 
# # sodass -0. zurückgegeben wird.. daher manuell umformatiert..
# 
# df['east'] = df.east.str.replace('-', '0')
# df['north'] = df.north.str.replace('-', '0')
# 
# # fehler im punkt 4021001.4 5945182.2
# # 4021001.4 müsste 403001.4 sein
# # diese übertragfehler wurden anschließend händisch bereinigt
# =============================================================================
