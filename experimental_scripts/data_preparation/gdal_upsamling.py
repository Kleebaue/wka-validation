# -*- coding: utf-8 -*-
"""
Created on Mon Feb 21 13:33:26 2022

@author: mkleebauer
"""

import os
import json
from pathlib import Path, PurePath

def gdal_resample(input_file, destination_file):
    '''
    resamling png images by fixed size of x: 96 y: 96. 
    
    Parameters
    ----------
    input_file : TYPE
        DESCRIPTION.
    destination_file : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    '''
    os.system("gdal_translate -r nearest -outsize 4000 4000 " + input_file + " " + destination_file)


# =============================================================================
# ausführen für alle Dateien im Unter-unterordner
# =============================================================================

inputs = sorted([f for f in Path("/share/data1/mkleebauer/trainingsamples/s2_wka/").glob("*.png")])

for i in inputs:
    input_file = str(i)
    destination_file = input_file.replace(".png","_nn.png")
    gdal_resample(input_file, destination_file)
