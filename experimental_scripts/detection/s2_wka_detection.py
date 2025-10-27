# -*- coding: utf-8 -*-
"""
Created on Thu Feb 10 09:24:08 2022

@author: mkleebauer
"""

import keras
# import keras_retinanet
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
import psycopg2

from glob import glob
import pandas as pd
import numpy as np
import time
import cv2
import os
import re


# =============================================================================
# load the trained model
# =============================================================================
model_path = os.path.join('/share/data1/mkleebauer/retinanet/interference/',
                          'wka_s2_second_41.h5')

model = models.load_model(model_path, backbone_name='resnet101')
labels_to_names = {0: 'wka'}


# =============================================================================
# # all images from folder containing images as list
# =============================================================================
class_name = 'wka'
pattern = '*.png'

image_path = '/share/data1/mkleebauer/trainingsamples/s2_wka/'
image_list = []


for dir,_,_ in os.walk(image_path):
    image_list.extend(glob(os.path.join(dir, pattern)))     

files = image_list[1000:1005]


val_images =pd.read_csv('/share/data1/mkleebauer/trainingsamples/annotations/german_s2_wka_val_intern.csv', sep = ',', header = None)

val_paths = pd.unique(val_images[0].tolist())

# =============================================================================
# get annotable 
# =============================================================================

import pandas as pd
import numpy as np
import psycopg2

# login applik
user_applik82 = "mkleebauer"
pw_applik82 = "***"

con_workdb = psycopg2.connect(database="work_db",
                              user=user_applik82,
                              password=pw_applik82,
                              host="applik-82.iee.fraunhofer.de")

trainingsamples = (f" SELECT full_filename_2 as state_file, x1_rel, y1_rel, x2_rel, y2_rel, class_name FROM "
                  f" res_detect.s2_german_wka_samples_bigboxes order by filename")

annotationstable = pd.read_sql_query(trainingsamples, con_workdb)

len(val_paths)

for file in val_paths[10:20]:

    pvs_in_tif = annotationstable[annotationstable['state_file'].str.contains(file)]
    pvs = pvs_in_tif.drop(columns=['state_file', 'class_name'])
    pv = pvs.to_numpy(dtype='float32')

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

    # add non max suppression to get rid of multiple
    # boundingboxes at one location
    selected_indices = tf.image.non_max_suppression(boxes[0],
                                                    scores[0],
                                                    max_output_size=100,
                                                    iou_threshold=0.1,
                                                    score_threshold=float('-inf'),
                                                    name=None)

    selected_boxes = tf.gather(boxes[0], selected_indices)

    boxes_new = selected_boxes.numpy()

    # visualize trainingsamples
    for box, score, label in zip(pv, scores[0], labels[0]):
        # scores are sorted so we can break

        color = label_color(3)

        b = box.astype(int)
        draw_box(draw, b, color=color)

        caption = "{}".format('')
        draw_caption(draw, b, caption)

    # visualize detections
    for box, score, label in zip(boxes_new, scores[0], labels[0]):
        # scores are sorted so we can break
        if score < 0.5:
            break

        color = label_color(label)

        b = box.astype(int)
        draw_box(draw, b, color=color)

#        caption = "{} {:.3f}".format(labels_to_names[label], score)
        caption = "{:.3f}".format(score)
        draw_caption(draw, b, caption)

    plt.figure(figsize=(25, 25))
    plt.axis('off')
    plt.imshow(draw)
    plt.title('pv detection in single cutted dop : ' + file)
    plt.show()