# -*- coding: utf-8 -*-
"""
Created on Wed Feb 23 09:48:37 2022

@author: mkleebauer
"""

from pathlib import Path, PurePath
from glob import glob
import pandas as pd
import numpy as np
import os
import re

from sqlalchemy import create_engine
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

s2 = next(os.walk("/share/data1/mkleebauer/trainingsamples/s2_wka_nn_clipped/"))[2]
files = [ fi for fi in s2 if fi.endswith(".png")]

not_clipped = [x for x in files if x not in samples]

negative_df = pd.DataFrame(not_clipped, columns = ['filename'])
negative_df[["x1_rel", "y1_rel", "x2_rel", "y2_rel", "class_name"]] = ""

storage_path = '/share/data1/mkleebauer/trainingsamples/'

for i in range(len(negative_df)):    
    negative_df.at[i, 'filename_gan'] = '/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/' + str(negative_df.loc[i, 'filename'])
    negative_df.at[i, 'filename_nn'] = '/share/data1/mkleebauer/trainingsamples/s2_wka_nn_clipped/' + str(negative_df.loc[i, 'filename'])

postgres_engine = create_engine(f"postgresql://{user_applik82}:"
                                f"{pw_applik82}"
                                f"@applik-82.iee.fraunhofer.de/work_db")

negative_df.to_sql('s2_german_wka_samples_gan_nn_negatives', postgres_engine, schema='res_detect')      


negative_df.to_csv(storage_path + 'negative_samples_s2_wka_gan.csv',  
                      sep=',',
                      index = False,
                      header= False)
