# -*- coding: utf-8 -*-
"""
Created on Wed Feb 16 14:51:00 2022

@author: mkleebauer
"""

## generate samples for gan - training and nn upsamling test

from sqlalchemy import create_engine
import psycopg2
from glob import glob
import pandas as pd
import numpy as np
import os

# login applik 82
user_applik82 = "mkleebauer"
pw_applik82 = "2cTPrF6Mj0IxX8"

con_rohdb = psycopg2.connect(database="roh_db",
                             user=user_applik82,
                             password=pw_applik82,
                             host="applik-82.iee.fraunhofer.de")

coordinates = (f" Select id, ST_X(ST_Transform(geom,25832)) as coordinate_x, "
               f" ST_Y(ST_Transform(geom,25832)) as coordinate_y"
               f" FROM stamm_wind.wea_iee")

coordinates_df = pd.read_sql_query(coordinates, con_rohdb)



con_workdb = psycopg2.connect(database="work_db",
                              user=user_applik82,
                              password=pw_applik82,
                              host="applik-82.iee.fraunhofer.de")

trainingsamples = (f" SELECT index, coordinate_x, coordinate_y "
                    f"FROM res_detect.s2_german_wka_samples_bigboxes")

trainingsamples = pd.read_sql_query(trainingsamples, con_workdb)
coordinates_df = trainingsamples


#for i in range(len(coordinates_df)):
#    coordinates_df.at[i, 'left_image'] = int(str(coordinates_df.loc[i, 'coordinate_x'])[0:3])*1000
#    coordinates_df.at[i, 'bottom'] = int(str(coordinates_df.loc[i, 'coordinate_y'])[0:4])*1000


for i in range(len(coordinates_df)):
    if int(str(coordinates_df.loc[i, 'coordinate_x'])[2:6]) >= 0 and int(str(coordinates_df.loc[i, 'coordinate_x'])[2:6]) < 2500:
        coordinates_df.at[i, 'left'] = 0
        coordinates_df.at[i, 'x_rel'] = int(str(coordinates_df.loc[i, 'coordinate_x'])[2:5])*4
    if int(str(coordinates_df.loc[i, 'coordinate_x'])[2:6]) >= 2500 and int(str(coordinates_df.loc[i, 'coordinate_x'])[2:6]) < 5000:
        coordinates_df.at[i, 'left'] = 25
        coordinates_df.at[i, 'x_rel'] = (int(str(coordinates_df.loc[i, 'coordinate_x'])[2:5])-250)*4
    if int(str(coordinates_df.loc[i, 'coordinate_x'])[2:6]) >=5000 and int(str(coordinates_df.loc[i, 'coordinate_x'])[2:6]) < 7500:
        coordinates_df.at[i, 'left'] = 50
        coordinates_df.at[i, 'x_rel'] = (int(str(coordinates_df.loc[i, 'coordinate_x'])[2:5])-500)*4
    if int(str(coordinates_df.loc[i, 'coordinate_x'])[2:6]) >= 7500:
        coordinates_df.at[i, 'left'] = 75
        coordinates_df.at[i, 'x_rel'] = (int(str(coordinates_df.loc[i, 'coordinate_x'])[2:5])-750)*4
        
for i in range(len(coordinates_df)):
    if int(str(coordinates_df.loc[i, 'coordinate_y'])[3:7]) >=0 and int(str(coordinates_df.loc[i, 'coordinate_y'])[3:7]) < 2500:
        coordinates_df.at[i, 'bottom'] = 0
        coordinates_df.at[i, 'y_rel'] = 1000 - ((int(str(coordinates_df.loc[i, 'coordinate_y'])[3:6]))*4)
    if int(str(coordinates_df.loc[i, 'coordinate_y'])[3:7]) >= 2500 and int(str(coordinates_df.loc[i, 'coordinate_y'])[3:7]) < 5000:
        coordinates_df.at[i, 'bottom'] = 25
        coordinates_df.at[i, 'y_rel'] = 1000 - ((int(str(coordinates_df.loc[i, 'coordinate_y'])[3:6])-250)*4)
    if int(str(coordinates_df.loc[i, 'coordinate_y'])[3:7]) >= 5000 and int(str(coordinates_df.loc[i, 'coordinate_y'])[3:7]) < 7500:
        coordinates_df.at[i, 'bottom'] = 50
        coordinates_df.at[i, 'y_rel'] = 1000 - ((int(str(coordinates_df.loc[i, 'coordinate_y'])[3:6])-500)*4)
    if int(str(coordinates_df.loc[i, 'coordinate_y'])[3:7]) >=7500 :
        coordinates_df.at[i, 'bottom'] = 75
        coordinates_df.at[i, 'y_rel'] = 1000 - ((int(str(coordinates_df.loc[i, 'coordinate_y'])[3:6])-750)*4)
        
coordinates_df['left'] = coordinates_df.left.map("{:02}".format)
coordinates_df['bottom'] = coordinates_df.bottom.map("{:02}".format)
    
#coordinates_df['coordinate_y']  
# coordinates_df['left'] 
# coordinates_df['x_rel'] 
# coordinates_df['bottom'] 
# coordinates_df['y_rel'] 


for i in range(len(coordinates_df)):    
    name = 's2_bkg_2020_32' + str(coordinates_df.loc[i, 'coordinate_x'])[0:2]  + str(coordinates_df.loc[i, 'left'])[0:2] + '_' + str(coordinates_df.loc[i, 'coordinate_y'])[0:3] + str(coordinates_df.loc[i, 'bottom'])[0:2] + '.png'
    coordinates_df.at[i, 'filename'] = name

coordinates_df['filename']

for i in range(len(coordinates_df)):    
    coordinates_df.at[i, 'x1_rel'] = coordinates_df.at[i, 'x_rel'] - 64
    coordinates_df.at[i, 'x2_rel'] = coordinates_df.at[i, 'x_rel'] + 64
    coordinates_df.at[i, 'y1_rel'] = (coordinates_df.at[i, 'y_rel'] - 64)
    coordinates_df.at[i, 'y2_rel'] = (coordinates_df.at[i, 'y_rel'] + 64)
    coordinates_df.at[i, 'class_name'] = 'wka'

for i in range(len(coordinates_df)):
    if coordinates_df.at[i, 'x1_rel'] <= 0:
        coordinates_df.at[i, 'x1_rel'] = 0
    if coordinates_df.at[i, 'x2_rel'] <= 0:
        coordinates_df.at[i, 'x2_rel'] = 0
    if coordinates_df.at[i, 'x1_rel'] >= 1000:
        coordinates_df.at[i, 'x1_rel'] = 1000
    if coordinates_df.at[i, 'x2_rel'] >= 1000:
        coordinates_df.at[i, 'x2_rel'] = 1000
        
    if coordinates_df.at[i, 'y1_rel'] <= 0:
        coordinates_df.at[i, 'y1_rel'] = 0
    if coordinates_df.at[i, 'y2_rel'] <= 0:
        coordinates_df.at[i, 'y2_rel'] = 0
    if coordinates_df.at[i, 'y1_rel'] >= 1000:
        coordinates_df.at[i, 'y1_rel'] = 1000
    if coordinates_df.at[i, 'y2_rel'] >= 1000:
        coordinates_df.at[i, 'y2_rel'] = 1000

coordinates_df['x1_rel'] = [int(i) for i in coordinates_df['x1_rel']]
coordinates_df['x2_rel'] = [int(i) for i in coordinates_df['x2_rel']]
coordinates_df['y1_rel'] = [int(i) for i in coordinates_df['y1_rel']]
coordinates_df['y2_rel'] = [int(i) for i in coordinates_df['y2_rel']]

for i in range(len(coordinates_df)):
     coordinates_df.at[i, 'full_filename_gan'] = '/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/' + coordinates_df.at[i, 'filename']

for i in range(len(coordinates_df)):
     coordinates_df.at[i, 'full_filename_nn'] = '/share/data1/mkleebauer/trainingsamples/s2_wka_nn_clipped/' + coordinates_df.at[i, 'filename']


postgres_engine = create_engine(f"postgresql://{user_applik82}:"
                                f"{pw_applik82}"
                                f"@applik-82.iee.fraunhofer.de/work_db")

coordinates_df.to_sql('s2_german_wka_samples_gan_nn_bigboxes', postgres_engine, schema='res_detect')      


