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
import configparser
from pathlib import Path

config = configparser.ConfigParser()
config.read(Path(Path.home(), "iee.ini"))
pgsql_info = dict(config["work_db"])
 
con_workdb = (f"postgresql://{pgsql_info['user']}:{pgsql_info['password']}"
          f"@{pgsql_info['host']}/{pgsql_info['database']}")

# con_workdb = psycopg2.connect(database="work_db",
#                               user=user_applik82,
#                               password=pw_applik82,
#                               host="applik-82.iee.fraunhofer.de")

query = (f" SELECT picture_path, minx_rel as x1_rel, miny_rel as y1_rel, maxx_rel as x2_rel, maxy_rel as y2_rel FROM "
                  f" res_detect.germany_wka where object_completely_in_pic = 'True' and object_choosen_as_trainingsample = 'False' Limit 200")

trainingsamples = pd.read_sql_query(query, con_workdb)

files = list(trainingsamples['picture_path'].unique())
files.sort()


# ## hüsches beispielbild
# file = 's2_bkg_2020_327075_58775.png'
input_folder = '/share/data1/mkleebauer/wind/wind_rgb/'

# =============================================================================
# # predict and plot including #trainingsamples - # must have annotationstable 
# =============================================================================
for file in files[50:100]:
    pvs_in_tif = trainingsamples[trainingsamples['picture_path'].str.contains(file)]
    pvs = pvs_in_tif.drop(columns=['picture_path'])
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

    print("processing time: ", time.time() - start)

    # visualize training samples
    for box in pv:
        # label_color(6) - green
        # label_color(3) - red
        # label_color(8) - yellow
        # label_color(0) - blue
        
        color = label_color(3)
        print(box)
        b = box.astype(int)
        print(b)
        draw_box(draw, b, color=color)

        caption = "{}".format('')
        draw_caption(draw, b, caption)

    plt.figure(figsize=(25, 25))
    plt.axis('off')
    plt.imshow(draw)
    plt.title('wka samples in single cutted dop : ' + file)
    plt.show()

