
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 17 09:50:01 2022

@author: mkleebauer
"""
## clip gan wka s2 images

import rasterio
from glob import glob
import pandas as pd
import numpy as np
import os
from pathlib import Path, PurePath

# complete storage path
s2_folder = '/share/data1/mkleebauer/trainingsamples/s2_wka_nn/'

# list all cut DOPs
s2 = []
pattern = '*.png'

for dir,_,_ in os.walk(s2_folder):
    s2.extend(glob(os.path.join(dir,pattern)))

s2.sort()

# storagepath for sliced s2 nn
storage_path_clipped_dop = '/share/data1/mkleebauer/trainingsamples/s2_wka_nn_clipped/'

input_posix = [f for f in Path(s2_folder).glob("*.png")]

len(input_posix)

inputs = [f.as_posix() for f in input_posix]


## nn clipping
for file in inputs:
    tst = file
    print(tst)
    with rasterio.open(tst) as dop:
            ras_data = dop.read()
            ras_meta = dop.profile
            counter_x = 1
    
    for i in range(3, -1, -1):
        x = str("{:02d}".format((counter_x - 1)*25))
        print(x)        
      
        counter_y = 1
        for j in range(0, 4):
    
            y = str("{:02d}".format((counter_y - 1)*25))
    
            name = storage_path_clipped_dop + str(tst[-31:-15]) + str(y) + '_' + str(tst[-13:-10]) + str(x) + '.png'
    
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

