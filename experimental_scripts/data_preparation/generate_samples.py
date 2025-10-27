# -*- coding: utf-8 -*-
"""
Created on Tue Feb  8 10:50:25 2022

@author: mkleebauer
"""

from sqlalchemy import create_engine
import psycopg2
from glob import glob
import pandas as pd
import numpy as np
import os

# login applik
user_applik82 = "mkleebauer"
pw_applik82 = "***"

con_rohdb = psycopg2.connect(database="roh_db",
                             user=user_applik82,
                             password=pw_applik82,
                             host="applik-82.iee.fraunhofer.de")

coordinates = (f" Select id, ST_X(ST_Transform(geom,25832)) as coordinate_x, "
               f" ST_Y(ST_Transform(geom,25832)) as coordinate_y"
               f" FROM stamm_wind.wea_iee")

coordinates_df = pd.read_sql_query(coordinates, con_rohdb)

for i in range(len(coordinates_df)):
    coordinates_df.at[i, 'left'] = int(str(coordinates_df.loc[i, 'coordinate_x'])[0:2])*10000
    coordinates_df.at[i, 'right'] = (int(str(coordinates_df.loc[i, 'coordinate_x'])[0:2])+1)*10000
    coordinates_df.at[i, 'bottom'] = int(str(coordinates_df.loc[i, 'coordinate_y'])[0:3])*10000
    coordinates_df.at[i, 'top'] = (int(str(coordinates_df.loc[i, 'coordinate_y'])[0:3])+1)*10000

for i in range(len(coordinates_df)):    
    bbox = int(coordinates_df.loc[i, 'left']), int(coordinates_df.loc[i, 'bottom']), int(coordinates_df.loc[i, 'right']), int(coordinates_df.loc[i, 'top'])
    bbox = str(bbox)
    coordinates_df.at[i, 'bbox'] = bbox
    name = 's2_bkg_2020_' + '32' + str(coordinates_df.loc[i, 'left'])[0:3] + '_' + str(coordinates_df.loc[i, 'bottom'])[0:4] + '_1.png'
    coordinates_df.at[i, 'filename'] = name

for i in range(len(coordinates_df)):
    coordinates_df.at[i, 'x_rel'] = int(str(coordinates_df.loc[i, 'coordinate_x'])[2:5])
    coordinates_df.at[i, 'y_rel'] = int(str(coordinates_df.loc[i, 'coordinate_y'])[3:6])

for i in range(len(coordinates_df)):    
    coordinates_df.at[i, 'x1_rel'] = coordinates_df.at[i, 'x_rel'] - 16
    coordinates_df.at[i, 'x2_rel'] = coordinates_df.at[i, 'x_rel'] + 16
    coordinates_df.at[i, 'y2_rel'] = 1000 - (coordinates_df.at[i, 'y_rel'] - 16)
    coordinates_df.at[i, 'y1_rel'] = 1000 - (coordinates_df.at[i, 'y_rel'] + 16)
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
     coordinates_df.at[i, 'full_filename_2'] = '/share/data1/mkleebauer/trainingsamples/s2_wka/' + coordinates_df.at[i, 'filename']

postgres_engine = create_engine(f"postgresql://{user_applik82}:"
                                f"{pw_applik82}"
                                f"@applik-82.iee.fraunhofer.de/work_db")

coordinates_df.to_sql('s2_german_wka_samples_bigboxes', postgres_engine, schema='res_detect')      

