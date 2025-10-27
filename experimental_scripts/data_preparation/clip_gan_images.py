# -*- coding: utf-8 -*-
"""
Created on Thu Feb 17 09:50:01 2022

@author: mkleebauer
"""
## clip gan wka s2 images

from multiprocessing import Pool
import rasterio
import psycopg2
from glob import glob
import pandas as pd
import numpy as np
import os
from pathlib import Path, PurePath

# complete storage path
s2_folder = '/share/data1/mkleebauer/trainingsamples/s2_wka_gan/'

## kaputt : 
# s2_bkg_2020_32610_5300_1_gan.png   
# s2_bkg_2020_32600_5990_1_gan.png 
# s2_bkg_2020_32600_5960_1_ga
s2_bkg_2020_32600_5950_1_gan.png

/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/s2_bkg_2020_325350_56925.png
/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/s2_bkg_2020_325600_57050

/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/s2_bkg_2020_324500_54550.png
/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/s2_bkg_2020_324150_58925.png

# 
# list all cut DOPs
s2 = []
pattern = '*.png'

for dir,_,_ in os.walk(s2_folder):
    s2.extend(glob(os.path.join(dir,pattern)))

s2.sort()

save_all_images = s2


# storagepath for sliced DOPs
storage_path_clipped_dop = '/share/data1/mkleebauer/trainingsamples/s2_wka_gan_clipped/'

input_posix = [f for f in Path(s2_folder).glob("*.png")]

input_posix = input_posix[0:600]
len(input_posix)

inputs = [f.as_posix() for f in input_posix]

inputs.index("/share/data1/mkleebauer/trainingsamples/s2_wka_gan/s2_bkg_2020_32450_5450_1_gan.png")

def clip_dop(parameter_list):
    tst = str(parameter_list[0])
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
    
            name = storage_path_clipped_dop + str(tst[-32:-16]) + str(y) + '_' + str(tst[-14:-11]) + str(x) + '.png'
    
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


parameter_listoflists = []
parameter_listoflists = [[i] for i in inputs]

# multiprocess using multiple cpus
p = Pool(1)

# functions execution
tabel = list(p.map(clip_dop, parameter_listoflists))

