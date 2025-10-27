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
import shapely
from shapely import wkb, ops as so, geometry as sg
from shapely.geometry import mapping, Polygon
import rasterio
import psycopg2

from multiprocessing import Pool

from glob import glob
import pandas as pd
import numpy as np
import time
import cv2
import os
import re

# =============================================================================
# 
# =============================================================================

user_applik114 = ***
pw_applik114 = ***

from pathlib import Path
import configparser

config = configparser.ConfigParser()
config.read(Path(Path.home(), "iee.ini"))
pgsql_info = dict(config["roh_db"])

class_name = 'wind'
pattern = '*.tif'

# path for clipped dops
# os.mkdir('/share/data1/mkleebauer/check_wkas/')
storage_path = '/share/data1/mkleebauer/check_wkas/'

all_rgb_files = []
start_dir = '/share/data2/dop20_rgb_utm32/'

def select_wka(user_applik114, pw_applik114):
    ''' 
    Loading dataframe from postgres containing germany wind turbines incl. 
    location (utm32N), netnomina, height and other details. 

    Parameters
    ----------
    state_file : TYPE
        DESCRIPTION.
    user_applik114 : TYPE
        DESCRIPTION.
    pw_applik114 : TYPE
        DESCRIPTION.

    Returns
    -------
    get_points : TYPE
        DESCRIPTION.

    '''
    get_points = []
    
    con_rohdb = psycopg2.connect(database="work_db", 
                                 user=user_applik114, 
                                 password= pw_applik114, 
                                 host="applik-114.iee.fraunhofer.de")

    sql_points =  (f" SELECT ser_id, geom, net_nomina, hub_height, rotor_diam," 
                   f" installati, vg250_ags, id, geom_from, wind_besta," 
                   f" ST_X(geom) as coordinate_x, ST_Y(geom) as coordinate_y"
                   f" FROM public.wind_bestandsanlagen_korr4")

    get_points = pd.read_sql_query(sql_points, con_rohdb)
    
    con_rohdb.close()
    return (get_points)

get_points = select_wka(user_applik114,pw_applik114)

get_points['coordinate_x'] = get_points['coordinate_x'].astype(str)
get_points['coordinate_y'] = get_points['coordinate_y'].astype(str)

coordinates_df = get_points

def get_picture_dop(coordinate_x,
                    coordinate_y,
                    compose,
                    storage_path_pictures):
    '''
    The function creating a  picturepath, including picture name for each DOP
    according to the specification of picture names.

    Parameters
    ----------
    coordinate_x : TYPE
        DESCRIPTION.
    coordinate_y : TYPE
        DESCRIPTION.
    compose : rgb oder cir oder ir as stinrg
    storage_path_pictures: path to folder containing pictures as sting

    Returns
    -------
    picture_path as sting

    '''

    x = str(coordinate_x[0:3])
    
    y = str(coordinate_y[0:4])
    
    storage_path_pictures = str('/share/data2/dop20_rgb_utm32/32' 
                                + x 
                                + '/dop20_' 
                                + str(compose) 
                                + '_32' 
                                + x 
                                + '_' 
                                + y 
                                + '_1.tif')  

    return storage_path_pictures

compose = 'rgb'
storage_path_pictures = []

coordinates_df['picture_path'] = coordinates_df.apply(lambda row: get_picture_dop(row['coordinate_x'],row['coordinate_y'],
                                                  compose, storage_path_pictures),
                                            axis=1)

def clip_dop(parameter_list):
    '''
    function crops images using coordinates from existing wkas, buffering 500
    px width and length. 

    Parameters
    ----------
    parameter_list : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    '''
    state_file = str(parameter_list[0])
    storage_path = str(parameter_list[1])
    coordinate_x = str(parameter_list[2])
    coordinate_y = str(parameter_list[3])

    try: 
        with rasterio.open(state_file) as dop:
            ras_data = dop.read()
            ras_meta = dop.profile
            
        i = int(coordinate_x[3:6])
        j = int(coordinate_y[4:7])
    
        if i < 100:
            i = 100
        if i > 900:
            i = 900 
        if j < 100:
            j = 100
        if j > 900:
            j = 900
                
        name = storage_path + str(state_file[-26:-11]) + (str(i)) + '_' + str(state_file[-10:-6]) + (str(j)) + '.tif'
    
        clipped_array = ras_data[0:3,((1000-j)*5)-500:((1000-j)*5)+500,(i*5)-500:(i*5)+500]
        ras_meta['width'] = 1000
        ras_meta['height'] = 1000
        
        with rasterio.open(name, 'w', **ras_meta) as dst:
            dst.write(clipped_array)
       
        print(name)
        
    except Exception:
        pass

# Preparation of the transfer of the parameters location of the originalsand clipped
# DOPs to the function clip_dop
storage_path_clipped_dop = '/share/data1/mkleebauer/check_wkas/clipped_dop/'
state_files = coordinates_df['picture_path']
coordinates_x = coordinates_df['coordinate_x']
coordinates_y = coordinates_df['coordinate_y']

parameter_listoflists = []
parameter_listoflists  = [[i] for i in state_files]
for i in range(len(parameter_listoflists)):
       parameter_listoflists[i].append(storage_path_clipped_dop)
       parameter_listoflists[i].append(coordinates_x[i])
       parameter_listoflists[i].append(coordinates_y[i])
       
# number of cpu cores to perform the function clip_dop
p = Pool(10)

# Execute the function clip_dop
tabel = list(p.map(clip_dop, parameter_listoflists))

# ending the parallel processes after the execution of the function
p.close()
p.terminate()

validation_files = []
# all clipped images in folder as list
for dir,_,_ in os.walk(storage_path_clipped_dop):
    validation_files.extend(glob(os.path.join(dir,pattern))) 
    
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
# predict objects and write coordinates and score to dataframe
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
# cleaning up things
# =============================================================================
# import os
# # deleting all files from folder storage_path_clipped_dop
# del_path = '/share/data1/mkleebauer/check_wkas/clipped_dop'

# for f in os.listdir(del_path):
#     os.remove(os.path.join(del_path,f))
