# -*- coding: utf-8 -*-
"""
Created on Tue Feb  8 11:52:48 2022

@author: mkleebauer
"""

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

download_list = (f" SELECT distinct on (filename) bbox, filename FROM "
                  f" res_detect.s2_german_wka_samples order by filename")

download_list = pd.read_sql_query(download_list, con_workdb)

import os
from pathlib import Path, PurePath
from owslib.wms import WebMapService
import pandas as pd

wms = WebMapService('https://sg.geodatenzentrum.de/wms_sentinel2_de?request=GetCapabilities&service=wms')

input_folder = '/share/data1/mkleebauer/trainingsamples/s2_wka/'

def load_and_write_wms(input_folder, filename, wms, bbox):
    
    img = wms.getmap(   layers=['sentinel2-de:rgb_2020'],
                        srs='EPSG:25832',
                        bbox=bbox,
                        size=(1000, 1000),
                        format='image/png', 
                        transparent=True
                        )

    filename_with_coordinates = input_folder + filename 
    print('downloading ' + filename_with_coordinates)
    out = open(filename_with_coordinates, 'wb')
    out.write(img.read())
    out.close()

for i in range(len(download_list)):
    filename = download_list.loc[i, 'filename']
    bbox = download_list.loc[i, 'bbox']
    bbox = eval(bbox)  
    load_and_write_wms(input_folder = input_folder, filename = filename, wms = wms, bbox = bbox)

    
    