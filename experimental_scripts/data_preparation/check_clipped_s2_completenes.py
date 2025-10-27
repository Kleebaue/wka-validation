# -*- coding: utf-8 -*-
"""
Created on Tue Feb 22 12:33:51 2022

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
                  f" res_detect.s2_german_wka_samples_gan4 order by filename")

trainingsamples = pd.read_sql_query(trainingsamples, con_workdb)

samples = list(trainingsamples['filename'].unique())



import rasterio
import psycopg2
from glob import glob
import pandas as pd
import numpy as np
import os
from pathlib import Path, PurePath

s2 = next(os.walk("/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/"))[2]
files = [ fi for fi in s2 if fi.endswith(".png")]


not_clipped = [x for x in samples if x not in files]

len(not_clipped)


i = not_clipped[13]
storage_path = '/share/data1/mkleebauer/trainingsamples/s2_wka_gan/'
storage_path_clipped_dop = '/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/'

for i in not_clipped:
    file = storage_path + str(i[0:16]) + '0_' + i[19:22] + '0_1_gan.png'
    
    with rasterio.open(file) as dop:
            ras_data = dop.read()
            ras_meta = dop.profile
            counter_x = 1
    
    for i in range(3, -1, -1):
        x = str("{:02d}".format((counter_x - 1)*25))
        print(x)        
      
        counter_y = 1
        for j in range(0, 4):
    
            y = str("{:02d}".format((counter_y - 1)*25))
    
            name = storage_path_clipped_dop + str(file[-32:-16]) + str(y) + '_' + str(file[-14:-11]) + str(x) + '.png'
    
            cliped_array = ras_data[0:4,
                                    i*1000:i*1000+1000,
                                    j*1000:j*1000+1000]
            ras_meta['width'] = 1000
            ras_meta['height'] = 1000
            ras_meta['driver'] = 'PNG'
            with rasterio.open(name, 'w', **ras_meta) as dst:
                dst.write(cliped_array)
    
            print(name)
    
            counter_y = counter_y + 1
    
        counter_x = counter_x + 1


s2_bkg_2020_32600_5940_1_gan.png
s2_bkg_2020_32600_5950_1_gan.png
s2_bkg_2020_32600_5960_1_gan.png
s2_bkg_2020_32600_5970_1_gan.png
s2_bkg_2020_32600_5980_1_gan.png
s2_bkg_2020_32600_6000_1_gan.png
    
s2_bkg_2020_32610_5260_1_gan.png
s2_bkg_2020_32610_5820

s2_bkg_2020_32620_5430    
    
    
# s2_bkg_2020_32610_5300_1_gan.png   
# s2_bkg_2020_32600_5990_1_gan.png 
# s2_bkg_2020_32600_5960_1_ga
# s2_bkg_2020_32600_5950_1_gan.png
    
    
    
    
    
    
    
    
