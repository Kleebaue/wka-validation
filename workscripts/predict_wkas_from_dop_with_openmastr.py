# -*- coding: utf-8 -*-
"""
Created on Wed Jun 23 11:09:29 2021

@author: mkleebauer
"""

# =============================================================================
# vor wiederausrollen überlegen 

#  - skalierbarkeit einbauen,
    # - anwendung dynamisch,gechunkt oder statisch geschnitten, oder auf kacheldynamik
    # - altes problem mit schnittkanten!!
    # - timestamp 

    # - performance cluster, parallele onnx


# =============================================================================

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


def get_picture_dop(coordinate_x, coordinate_y, compose, storage_path_pictures):
    x = str(coordinate_x[0:3])
    y = str(coordinate_y[0:4])
    return f"/share/data3/bkg/hdd3/300002195_DOP20_RGB/adv_dop20_rgb_utm32/32{x}/dop20_{compose}_32{x}_{y}_1.tif"

# Function to extract timestamps from XML files
def extract_timestamp_from_file(file_path):
    if os.path.exists(file_path):
        with open(file_path, 'r') as file:
            xml_content = file.read()
            root = ET.fromstring(xml_content)
            befliegung_element = root.find(".//befliegung")
            if befliegung_element is not None:
                return befliegung_element.get("datum")
    return None

def modify_path(original_path, increment, coords):
    # Remove any leading slash and split the path into parts using '/'
    path_parts = original_path.lstrip('/').split('/')

    # Extract the part that needs modification (in this case, at index 6)
    target_part = path_parts[6]

    target_number = int(target_part)

    # Modify the number based on the increment parameter and coordinates (x or y)
    modified_number = target_number + increment

    if coords == 'x':
        # Modify the 'x' coordinate
        path_parts[6] = str(modified_number)
        path_parts[7] = path_parts[7][:-16] + str(modified_number) + path_parts[7][-11:]
    elif coords == 'y':
        # Modify the 'y' coordinate
        path_parts[6] = str(modified_number)
        path_parts[7] = path_parts[7][:-10] + str(modified_number) + path_parts[7][-4:]

    # Join the modified parts back into a single path and re-add the leading slash if it was present
    modified_path = '/' + '/'.join(path_parts)

    return modified_path


def mask_dop(picture_path, name, buffered_geometry):

    with rasterio.open(picture_path) as src:
        ras_meta = src.profile
    
        # Crop des TIF mit dem Polygon
        out_image, out_transform = mask(src, [buffered_geometry], crop=True)     
        
        ras_meta['width'] = out_image.shape[2]
        ras_meta['height'] = out_image.shape[1]
    
        new_transform = Affine(out_transform[0], out_transform[1], out_transform[2], out_transform[3], out_transform[4], out_transform[5])
        
        # Update the transform in the metadata
        ras_meta['transform'] = new_transform  
        
        with rasterio.open(name, 'w', **ras_meta) as dst:
            dst.write(out_image)
            
        print(name, f" processed! ")


def mask_dops(parameter_list):

    picture_path = parameter_list[0]
    storage_path = parameter_list[1]
    
    try:        
        coordinate_x = float(parameter_list[2])
        coordinate_y = float(parameter_list[3])
        unit_mastr_nr = parameter_list[4]

        point = Point(coordinate_x,coordinate_y)
        
        buffer_width = 200  # Width of the rectangle in meters
        buffer_height = 200  # Height of the rectangle in meters
        
        name = storage_path + str(picture_path[-26:-11]) + '_' + str(picture_path[-10:-6]) + '_1_' + (str(unit_mastr_nr)) + '.tif'
                  
    # Create a rectangular buffer around the point
        buffered_geometry = box(
            point.x - buffer_width / 2,
            point.y - buffer_height / 2,
            point.x + buffer_width / 2,
            point.y + buffer_height / 2)
        
# check merge needed?
        i = int(str(coordinate_x)[3:6])
        j =  int(str(coordinate_y)[4:7])

        if i < 100:
            picture_path2 = modify_path(picture_path, -1, 'x')
            picture_path = [picture_path, picture_path2]    

        if i > 900:
            picture_path2 = modify_path(picture_path, +1, 'x')    
            picture_path = [picture_path, picture_path2]    
          
        if j < 100:
            picture_path3 = modify_path(picture_path, -1, 'y')    
            picture_path = [picture_path, picture_path3]    
        if j > 900:
            picture_path3 = modify_path(picture_path, -1, 'y')
            picture_path = [picture_path, picture_path3]           
    
     ## wenn mehr als 1 dann mergen
        if len(picture_path) != 94: 
            src_files_to_mosaic = []
            
            for fp in picture_path:
                src = rasterio.open(fp)
                src_files_to_mosaic.append(src)
                
            mosaic, out_transform = merge(src_files_to_mosaic)
            
            out_meta = src.meta.copy()    
            
            new_transform = Affine(out_transform[0], out_transform[1], out_transform[2], out_transform[3], out_transform[4], out_transform[5])
            
            # Update the transform in the metadata
            
            out_meta.update({"height": mosaic.shape[1],
                             "width": mosaic.shape[2],
                             "transform": new_transform})
            
            temp = storage_path + str(int(out_transform[2])) + '_' + str(int(out_transform[5])) + '.tiff'
    
            with rasterio.open(temp, "w", **out_meta) as dest:
                dest.write(mosaic)
            
            picture_path = temp
            
            mask_dop(picture_path, name, buffered_geometry)
            
            os.remove(temp)
            
            print("merged  " + str())
            
        else:
            mask_dop(picture_path, name, buffered_geometry) 
            
    except Exception as e:
        print(picture_path, f"Error: {str(e)}")
 

if __name__ == '__main__':

    config = configparser.ConfigParser()
    config.read(Path(Path.home(), "iee.ini"))
    pgsql_info = dict(config["oracle_bnetza"])
    
    energysource = 'win'

    dsn = cx.makedsn(pgsql_info['host'], pgsql_info['port'], sid=pgsql_info['sid'])
    
    con_mastr = cx.connect(user=pgsql_info['user'],
                           password=pgsql_info['password'],
                           dsn=dsn, encoding="UTF-8")
        
    # info_mastr = f""" 
    #              Select unit_mastr_nr, lon, lat From bnetza_anlregister.mastr_pgenunit_{energysource}_org_view FETCH FIRST 5000 ROWS ONLY
    #              """
    
    info_mastr = f""" 
                SELECT unit_mastr_nr, 
                SDO_CS.TRANSFORM(SDO_GEOMETRY(2001, 8307, SDO_POINT_TYPE(lon, lat, NULL), NULL, NULL),32632).SDO_POINT.X AS utm_east,
                SDO_CS.TRANSFORM(SDO_GEOMETRY(2001, 8307, SDO_POINT_TYPE(lon, lat, NULL), NULL, NULL),32632).SDO_POINT.Y AS utm_north
                FROM bnetza_anlregister.mastr_pgenunit_{energysource}_org_view
                """
    
    get_points = pd.read_sql_query(info_mastr, con_mastr)
    
    con_mastr.close()
      
    get_points.columns = [col.lower() for col in get_points.columns]
    
    
    # import pyproj
    
    # # Define the UTM Zone 32N projection
    # utm_zone = pyproj.Proj(proj='utm', zone=32, ellps='WGS84')
    
    # # Define the WGS84 projection for latitude and longitude
    # wgs84 = pyproj.Proj(init='epsg:4326')
    
    # # Sample DataFrame with 'lon' and 'lat' columns
    # # Replace this with your actual DataFrame
    
    # # Function to transform coordinates
    # def transform_coordinates(row):
    #     if pd.notna(row['lon']) and pd.notna(row['lat']):
    #         utm_east, utm_north = pyproj.transform(wgs84, utm_zone, row['lon'], row['lat'])
    #         return pd.Series({'utm_east': utm_east, 'utm_north': utm_north})
    #     else:
    #         return pd.Series({'utm_east': None, 'utm_north': None})
    
    # # Apply the function to the DataFrame and assign the results to new columns
    # utm_coords = get_points.apply(transform_coordinates, axis=1)
    # get_points[['utm_east', 'utm_north']] = utm_coords
    
    # # Print the updated DataFrame
    # print(get_points)
    

    # import pyproj
    
    # # Define the UTM Zone 32N projection
    # utm_zone = pyproj.Proj(proj='utm', zone=32, ellps='WGS84')
    
    # # Define the WGS84 projection for latitude and longitude
    # wgs84 = pyproj.Proj(init='epsg:4326')
    
    # # Function to transform coordinates
    # def transform_coordinates(lon, lat):
    #     utm_east, utm_north = pyproj.transform(wgs84, utm_zone, lon, lat)
    #     return utm_east, utm_north
    
    # # Apply the function to the DataFrame
    # get_points[['utm_east', 'utm_north']] = get_points.apply(lambda row: transform_coordinates(row['lon'], row['lat']), axis=1)
    
    # Print the updated DataFrame
    print(get_points)

    get_points['coordinate_x'] = get_points['utm_east'].astype(str)
    get_points['coordinate_y'] = get_points['utm_north'].astype(str)
    
    compose = 'rgb'
    storage_path_pictures = []
    
    get_points['picture_path'] = get_points.apply(lambda row: get_picture_dop(row['coordinate_x'], 
                                                                             row['coordinate_y'], 
                                                                             compose, 
                                                                             storage_path_pictures), 
                                                  axis=1)
    
    # =============================================================================
    # get timestamps
    # =============================================================================
    get_points["meta_path"] = get_points["picture_path"].replace(".tif",".meta",regex=True)
    
    # Apply the function to the "meta_path" column and create a new "timestamp" column
    get_points['timestamp'] = get_points['meta_path'].apply(extract_timestamp_from_file)
    
    # Function to clip a rectangle around a given point

    ## clipcorner '/share/data3/bkg/hdd3/300002195_DOP20_RGB/adv_dop20_rgb_utm32/32306/dop20_rgb_32306_5650_1.tif
    #parameter_list = parameter_listoflists[1]
    
    # Preparation of the transfer of the parameters location of the originalsand clipped
    # DOPs to the function clip_dop
    
    storage_path = '/share/data1/mkleebauer/check_wkas/'
    storage_path_clipped_dop = storage_path + 'clip_dop/'
    
    picture_paths = get_points['picture_path']
    coordinates_x = get_points['coordinate_x']
    coordinates_y = get_points['coordinate_y']
    unit_mastr_nr = get_points['unit_mastr_nr']
    
    parameter_listoflists = []
    parameter_listoflists  = [[i] for i in picture_paths]
    for i in range(len(parameter_listoflists)):
           parameter_listoflists[i].append(storage_path_clipped_dop)
           parameter_listoflists[i].append(coordinates_x[i])
           parameter_listoflists[i].append(coordinates_y[i])
           parameter_listoflists[i].append(unit_mastr_nr[i])
           
    # number of cpu cores to perform the function clip_dop
    p = Pool(20)
    
    # Execute the function clip_dop
    tabel = list(p.map(mask_dops, parameter_listoflists))
    
    # ending the parallel processes after the execution of the function
    p.close()
    p.terminate()
    
    # =============================================================================
    # loop over files
    # =============================================================================
    pattern = '*.tif'
    
    validation_files = []
    # all clipped images in folder as list
    for dir,_,_ in os.walk(storage_path_clipped_dop):
        validation_files.extend(glob(os.path.join(dir,pattern))) 
        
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
    # for file in validation_files:
    
    #     image = read_image_bgr(file) 
    #     # copy to draw on
    #     draw = image.copy()
    #     draw = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
    
    #     # preprocess image for network
    #     image = preprocess_image(image)
    #     image, scale = resize_image(image)
    
    #     # process image
    #     start = time.time()
    #     boxes, scores, labels = model.predict_on_batch(np.expand_dims(image, axis=0))
    #     print("processing time: ", time.time() - start)
    
    #     # correct for image scale
    #     boxes /= scale
    #     # pv /= scale
    
    #     # add non max suppression to get rid of multiple boundingboxes at one location
    #     selected_indices = tf.image.non_max_suppression(boxes[0], 
    #                                                     scores[0], 
    #                                                     max_output_size = 1,  
    #                                                     iou_threshold=0.2, 
    #                                                     score_threshold=float('-inf'), 
    #                                                     name=None)
    
    #     selected_boxes = tf.gather(boxes[0], selected_indices)
    
    #     boxes_new = selected_boxes.numpy()
    
    #     # visualize detections
    #     for box, score, label in zip(boxes_new, scores[0], labels[0]):
    #         # scores are sorted so we can break
    #         if score < 0.3:
    #             break
    
    #         color = label_color(label)
    
    #         b = box.astype(int)
    #         draw_box(draw, b, color=color)
    
    #         caption = "{} {:.3f}".format(labels_to_names[label], score)
    #         draw_caption(draw, b, caption)
    
    #     plt.figure(figsize=(15, 15))
    #     plt.axis('off')
    #     plt.imshow(draw)
    #     plt.title('wka detection in single cutted dop : ' + file)
    #     plt.show()

    # =============================================================================
    # create a dateframe, in which all detected objects are writen
    # =============================================================================
    check_file = os.path.isfile(storage_path
                                + 'wkas_oracle_MaStR'
                                + '.csv')
    if check_file:
        print ('check')
        
    else: 
        f = open(storage_path + "wkas_oracle_MaStR" + ".csv", "w+")
        f.write("chunced_path,class_name,score,east,north\r")
        f.close()
        
    df = pd.read_csv(storage_path + 'wkas_oracle_MaStR' 
                     + '.csv', sep=',')
    
    # =============================================================================
    # add to existing df. 
    # =============================================================================
    get_points['chunced_path'] = storage_path_clipped_dop + get_points['picture_path'].str[-26:-11] + '_' + get_points['picture_path'].str[-10:-6] + '_1_' + get_points['unit_mastr_nr'].astype(str) + '.tif'
    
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
            
            with rasterio.open(file) as src:
                # Get the affine transformation
                affine = src.transform
                height = src.height
    
            east = affine[2] + (mittelpunkt_x / 5)
            
            north = affine[5] - (height/5) + (mittelpunkt_y / 5)
            
            
            # rel_east = format(float(int(file[-15:-12])-100+ (mittelpunkt_x / 5)),'.1f')
            # rel_east = rel_east.zfill(5)
            
            # rel_north = format(float(str(int(file[-7:-4])+100- mittelpunkt_y / 5)),'.1f')
            # rel_north = rel_north.zfill(5)
                    
            # east = str(file[-18:-15]) + str(rel_east)
            # north = str(file[-11:-7]) + str(rel_north)
       
            print_geokoordinate_score = str(east) + ' ' +  str(north)
            print(print_geokoordinate_score)
            
            new_row = {'chunced_path': file, 
                        'class_name': energysource, 
                        'score' : score, 
                        'east': east,
                        'north': north}
            
            df = df.append(pd.DataFrame([new_row]), ignore_index = True )
            
        print("processing time for" + file + " : ", time.time() - start)
    
    result = get_points.merge(df, on='chunced_path', how='left')
    
    result.to_csv(storage_path + "wkas_oracle_MaStR"  + '.csv',  
                      sep=',',
                      index = True,
                      header= True)

# =============================================================================
#     upload  
# =============================================================================
    config = configparser.ConfigParser()
    config.read(Path(Path.home(), "iee.ini"))
    pgsql_info = dict(config["work_db"])
    
    df = pd.read_csv(storage_path + "wkas_oracle_MaStR"  + '.csv', 
                     sep = ',', index =False)
    
    from sqlalchemy import create_engine

    db_url = (f"postgresql://{pgsql_info['user']}:{pgsql_info['password']}"
              f"@{pgsql_info['host']}/{pgsql_info['database']}")
    
    engine = create_engine(db_url)
    
    # Write the DataFrame to the PostgreSQL database
    table_name = "wkas_oracle_MaStR"  # Replace with the actual table name
    df.to_sql(table_name, con = db_url, if_exists='replace')
    
# =============================================================================
# cleaning up things
# =============================================================================
# import os
# # deleting all files from folder storage_path_clipped_dop
# del_path = '/share/data1/mkleebauer/check_wkas/clipped_dop'

# for f in os.listdir(del_path):
#     os.remove(os.path.join(del_path,f))
