# -*- coding: utf-8 -*-
"""
Created on Tue Feb  8 13:34:55 2022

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

import psycopg2
from glob import glob
import pandas as pd
import numpy as np
import os

# login applik
user_applik82 = "mkleebauer"
pw_applik82 = "***"

con_workdb = psycopg2.connect(database="work_db",
                              user=user_applik82,
                              password=pw_applik82,
                              host="applik-82.iee.fraunhofer.de")

trainingsamples = (f" SELECT filename, x1_rel, y1_rel, x2_rel, y2_rel, class_name FROM "
                  f" res_detect.s2_german_wka_samples_gan_nn_bigboxes order by filename")

trainingsamples = pd.read_sql_query(trainingsamples, con_workdb)

files = list(trainingsamples['filename'].unique())
files.sort()


# ## hüsches beispielbild
# file = 's2_bkg_2020_327075_58775.png'
input_folder = '/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/'


storage_path = '/share/data1/mkleebauer/trainingsamples/annotations/'

trainingsamples = pd.read_csv('/share/data1/mkleebauer/trainingsamples/annotations/german_s2_wka_gan_val_intern2.csv', sep = ',')

trainingsamples['class_name']

files = list(trainingsamples['filename'].unique())

file = files[0]

# das gesamte Bild 
# file = 's2_bkg_2020_32700_5870.png'

file = 's2_bkg_2020_327075_58775.png'

pvs_in_tif['class_name']
# =============================================================================
# # predict and plot including #trainingsamples - # must have annotationstable 
# =============================================================================
for file in files[-20:-10]:
    pvs_in_tif = trainingsamples[trainingsamples['filename'].str.contains(file)]
    pvs = pvs_in_tif.drop(columns=['filename', 'class_name'])
    pv = pvs.to_numpy(dtype='float32')

    image = read_image_bgr(input_folder + file)
    # copy to draw on
    draw = image.copy()
    draw = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)

    # preprocess image for network
    image = preprocess_image(image)
    image, scale = resize_image(image)

    # process image
    start = time.time()

    print("processing time: ", time.time() - start)

    # visualize trainingsamples
    for box in pv:

        color = label_color(3)
        print(box)
        b = box.astype(int)
        print(b)
        draw_box(draw, b, color=color)

        caption = "{}".format('wka')
        draw_caption(draw, b, caption)

    plt.figure(figsize=(25, 25))
    plt.axis('off')
    plt.imshow(draw)
    plt.title('wka samples in single cutted dop : ' + file)
    plt.show()

