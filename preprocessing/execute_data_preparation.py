# -*- coding: utf-8 -*-
"""
Created on Mon Nov  2 10:07:18 2020

@author: mkleebauer
"""

# =============================================================================
# The working script prepares a dataset of all existing WKAs for training
# an object deetector with RetinaNet. Functions of the script
# data_preparation are used.

# Using a dataset of the UTM 32N coordinates of the existing WKAs in the
# gederal territory,the associated DOPs are derived, sliced into 25 subsections
# per DOP tile, and stored. Finally, informatation for the annotationtable is
# appended to the data set, which contains the relative location of each WKA
# in the cut DOP.
# =============================================================================

from preprocessing import adding_info_for_annotable, get_picture_dop
from multiprocessing import Pool
import rasterio
import psycopg2
from glob import glob
import pandas as pd
import numpy as np
import os

# login applik 114
user_applik114 = "***"
pw_applik114 = "***"

# choose the DOP composits - rgb, cir and ir are possible
compose = 'rgb'

# complete storage path
dop_folder_prefix = '/share/data2/dop20_' + compose + '_utm32/'

# storagepath for sliced DOPs
storage_path_clipped_dop = '/share/data1/mkleebauer/wind/wind_' + compose + '/'

# creating dataframe with the coordinates
con_rohdb = psycopg2.connect(database="work_db",
                             user=user_applik114,
                             password=pw_applik114,
                             host="applik-114.iwes.fraunhofer.de")

coordinates = (f" Select ST_X(ST_Transform(geom,25832)) as coordinate_x, "
               f" ST_Y(ST_Transform(geom,25832)) as coordinate_y"
               f" FROM res_net.windpower_eichhorn")

coordinates_df = pd.read_sql_query(coordinates, con_rohdb)

# set for adding_info_for_annotable
buffer = float(30)
pixel_width = float(1000)
pixel_height = float(1000)
resolution = float(0.2)
class_name = 'wind'

# function to append the image path
coordinates_df['picture_path'] = coordinates_df.apply(lambda row: get_picture_dop(row['coordinate_x'],
                                                                                  row['coordinate_y'],
                                                                                  compose,
                                                                                  storage_path_clipped_dop),
                                                      axis = 1)

dops = []

# construct the pathname of the complete dop
for i in range(0, coordinates_df.shape[0]):
    file = coordinates_df.iloc[i]['picture_path']
    dops.append(dop_folder_prefix
                + str(file[-16:-11]) + '/'
                + str(file[-26:-11]) + '_'
                + str(file[-9:-5]) + '_1.tif')

# filter so that each DOP is listed once only
unique_dops = list(set(dops))
len(unique_dops)

# function to slice each dop in 25 tiles


def clip_dop(parameter_list):
    state_file = str(parameter_list[0])
    storage_path = str(parameter_list[1])

    with rasterio.open(state_file) as dop:
        ras_data = dop.read()
        ras_meta = dop.profile
        counter_x = 1

    for i in range(4, -1, -1):
        x = str((counter_x - 1)*2)

        counter_y = 1
        for j in range(0, 5):

            y = str((counter_y - 1)*2)

            name = storage_path
            + str(state_file[-26:-11])
            + str(y) + '_'
            + str(state_file[-10:-6])
            + str(x)
            + '.tif'

            cliped_array = ras_data[0:3,
                                    i*1000:i*1000+1000,
                                    j*1000:j*1000+1000]
            ras_meta['width'] = 1000
            ras_meta['height'] = 1000

            with rasterio.open(name, 'w', **ras_meta) as dst:
                dst.write(cliped_array)

            print(name)

            counter_y = counter_y + 1

        counter_x = counter_x + 1

# preparation of the transfer of the parameters memory location and
# original DOPs as well as the new DOPs to the function


parameter_listoflists = []
parameter_listoflists = [[i] for i in unique_dops]
for i in range(len(parameter_listoflists)):
    parameter_listoflists[i].append(storage_path_clipped_dop)

# multiprocess using multiple cpus
p = Pool(10)

# functions execution
tabel = list(p.map(clip_dop, parameter_listoflists))


# list all cut DOPs
storage_path_clipped_dop
clipped_files = []
pattern = '*.tif'

for dir,_,_ in os.walk(storage_path_clipped_dop):
    clipped_files.extend(glob(os.path.join(dir,pattern)))

clipped_files.sort()

# function with apply for xlower and ylower 
coordinates_df['xlower'] = coordinates_df.apply(lambda row: row['picture_path'][-14:-10],
                                                axis = 1).astype(float) * 100
coordinates_df['ylower'] = coordinates_df.apply(lambda row: row['picture_path'][-9:-4],
                                                axis = 1).astype(float) * 100


coordinates_df[['minx_rel',
                'miny_rel', 
                'maxx_rel', 
                'maxy_rel', 
                'class_name', 
                'object_completely_in_pic']] = coordinates_df.apply(lambda row: adding_info_for_annotable(row['coordinate_x'],
                                                                                                         row['coordinate_y'],
                                                                                                         row['picture_path'],
                                                                                                         row['xlower'],
                                                                                                         row['ylower'], 
                                                                                                         class_name, 
                                                                                                         buffer,
                                                                                                         pixel_width,
                                                                                                         pixel_height, 
                                                                                                         resolution),
                                                                                            axis = 1, result_type = "expand")

# save entire dataframe as csv
storage_path = '/share/data1/mkleebauer/wind/'

coordinates_df.to_csv(storage_path + 'check_new_df.csv',  
                      sep=',',
                      index = False,
                      header= True)                                                                                       
