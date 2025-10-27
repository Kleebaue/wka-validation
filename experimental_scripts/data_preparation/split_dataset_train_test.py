# -*- coding: utf-8 -*-
"""
Created on Tue Feb  8 15:08:56 2022

@author: mkleebauer
"""

import pandas as pd
import numpy as np
import psycopg2

# login applik
user_applik82 = "mkleebauer"
pw_applik82 = "2cTPrF6Mj0IxX8"

con_workdb = psycopg2.connect(database="work_db",
                              user=user_applik82,
                              password=pw_applik82,
                              host="applik-82.iee.fraunhofer.de")


trainingsamples = (f" SELECT full_filename, x1_rel, y1_rel, x2_rel, y2_rel, class_name FROM "
                  f" res_detect.s2_german_wka_samples_gan_nn order by filename")

trainingsamples = pd.read_sql_query(trainingsamples, con_workdb)

storage_path = '/share/data1/mkleebauer/trainingsamples/annotations/'

trainingsamples.to_csv(storage_path + 'german_s2_wka_annotable_bigboxes.csv',
                     sep=',',
                     index = False,
                     header= False)    

# create a dataframe containing the classes of objects inside the images
#dataframe_classes = create_classtable(annotable_df)

#dataframe_classes.to_csv(storage_path + 'germany_wka_classes.csv',
#                          sep=',',
#                          index = False,
#                          header = False)

# random division of images into training and test
# (currently 80% for training - 20% for validation or test)
# could be useful to split in three parts - training, validation and test
msk = np.random.rand(len(trainingsamples)) < 0.8
train = trainingsamples[msk]
test = trainingsamples[~msk]

train.to_csv(storage_path + 'german_s2_wka_train.csv',
                      sep=',',
                      index = False,
                      header= False)    

msk = np.random.rand(len(test)) < 0.8
val = trainingsamples[msk]
val_intern = trainingsamples[~msk]

val.to_csv(storage_path + 'german_s2_wka_val.csv',  
                      sep=',',
                      index = False,
                      header= False)

val_intern.to_csv(storage_path + 'german_s2_wka_val_intern.csv',  
                      sep=',',
                      index = False,
                      header= False)
