# -*- coding: utf-8 -*-
"""
Created on Wed Jun 23 11:09:29 2021

@author: mkleebauer
"""

# =============================================================================
# Preparation - loading df containing location, selecting DOP images, cut to
# resolution 1000x1000px (due to ResNet101 architecture) and detecting wkas 
# in prepared images using a pretrained object detector 
# RetinaNet - CNN - ResNet101
# =============================================================================

import keras
from keras_retinanet import models
from keras_retinanet.utils.image import read_image_bgr, preprocess_image, resize_image
from keras_retinanet.utils.visualization import draw_box, draw_caption
from keras_retinanet.utils.colors import label_color
from keras_retinanet.utils.gpu import setup_gpu

import tensorflow as tf
import matplotlib.pyplot as plt
import rasterio
import psycopg2

from multiprocessing import Pool

from glob import glob
import pandas as pd
import numpy as np
import time
import cv2
import os

from pathlib import Path
import configparser

import cx_Oracle as cx

import pandas as pd
import xml.etree.ElementTree as ET

from shapely.geometry import Point, box
from rasterio.features import geometry_mask
import geopandas as gpd
from rasterio.mask import mask
from rasterio.merge import merge

from affine import Affine


if __name__ == '__main__':

    # =============================================================================
    # load the trained model
    # =============================================================================
    model_path = os.path.join('/share/data1/mkleebauer/retinanet/wind/',
                              'wka_filterted_samples.h5')
    model = models.load_model(model_path, backbone_name='resnet101')
    labels_to_names = {0: 'wind'}
  
# =============================================================================
#     plot all negatives from workdb  
# =============================================================================
    config = configparser.ConfigParser()
    config.read(Path(Path.home(), "iee.ini"))
    pgsql_info = dict(config["work_db"])
        
    con = psycopg2.connect(database=pgsql_info['database'],
                           user=pgsql_info['user'],
                           password=pgsql_info['password'],
                           host=pgsql_info['host'])
      
    sql = f""" SELECT unit_mastr_nr,  clipped_dop_path 
                FROM public.wka_oracle_mastr_with_flags_onshore_with_dops 
                where dop_zu_alt like 'false' and fehler_erkannt like 'true'
           """
    
    dataset = pd.read_sql_query(sql, con)       
    
    val_paths = pd.unique(dataset['clipped_dop_path'].tolist())

    for file in val_paths[210:]:
        try:
            image = read_image_bgr(file) 
            # copy to draw on
            draw = image.copy()
            draw = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
        
            # preprocess image for network
            image = preprocess_image(image)
            image, scale = resize_image(image)
        
            # process image
            start = time.time()
            boxes, scores, labels = model.predict_on_batch(np.expand_dims(image, axis=0))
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
                    storage_path = '/share/data1/mkleebauer/wind/mastr_detection/negative/'
                    break
                    
                storage_path = '/share/data1/mkleebauer/wind/mastr_detection/positive/'
                
                color = label_color(label)
        
                b = box.astype(int)
                draw_box(draw, b, color=color)
        
                caption = "{} {:.3f}".format(labels_to_names[label], score)
                draw_caption(draw, b, caption)
        
            plt.figure(figsize=(25, 25))
            plt.axis('off')
            plt.imshow(draw)
            #plt.title('wka detection in single cutted dop : ' + file)
           # plt.show()
            plt.savefig(storage_path + file[-19:-4] + '_detect.png')  # Change 'output_image.png' to your desired file name
            plt.close()
        except:
            print('neue Anlage')
