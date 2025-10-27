# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 09:43:33 2020

@author: mkleebauer
"""
# =============================================================================
# Plots für publikatinon WKA Validierung
# =============================================================================

from collections import defaultdict
from packaging import version
import matplotlib.pyplot as plt
from datetime import datetime
from tensorflow import keras
import tensorflow as tf
import pandas as pd
import numpy as np
import os
import sys

import seaborn as sns

sys.path.append(os.path.join(".."))
sys.path.append(os.path.join("../.."))

def parse_events_file(path: str) -> pd.DataFrame:
    '''
    parse_events_file converts the logfile into a pandas dataframe.
    A column is created for each of the logged values.
    A row is written for each step.

    Parameters
    ----------
    path : path pointing to logile. The Logfile usually
        takes the file extension v2 - str

    Returns
    -------
    metrics_df : pandas dataframe, which lists all logged values per step

    '''
    metrics = defaultdict(list)
    for e in tf.train.summary_iterator(path):
        for v in e.summary.value:
            metrics[v.tag].append(v.simple_value)
    metrics_df = pd.DataFrame({k: v for k, v in metrics.items() if len(v) > 1})
    return metrics_df

storage_path = 'C:/Users/mkleebauer/Documents/WKAsStandortkorrektur/Validierung_paper/'

# =============================================================================
# # read logfiles
# =============================================================================
metrics_df = parse_events_file(storage_path + 'WKA_Trainiert_ungefiltert.v2')

metrics_df2 = parse_events_file(storage_path + 'WKA_Trainiert_gefiltert.v2')
metrics_df2 = metrics_df2.drop(metrics_df2.index[-1])


# =============================================================================
# # mAP from both models to compare
# =============================================================================

sns.set_style("whitegrid")

# Set the figure size (in inches)
fig, ax = plt.subplots(figsize=(8, 6))

x = metrics_df2.index.tolist()
plt.xticks(range(0, 18, 2))

# Use more distinguishable colors and solid lines
plt.plot(x, metrics_df['epoch_mAP'], 'b-', label='AP without filtered training samples', linewidth=2)
plt.plot(x, metrics_df2['epoch_mAP'], 'r-', label='AP with filtered training samples', linewidth=2)

plt.title('First and Second Training AP', fontsize=16)
plt.xlabel('Epochs', fontsize=14)
plt.ylabel('Average Precision', fontsize=14)
plt.legend(loc='lower right', fontsize=12)

# Adjust tick font size
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

# Ensure tight layout
plt.tight_layout()

# Save the figure with a higher resolution for publication (adjust dpi as needed)
plt.savefig('C:/Users/mkleebauer/Documents/WKAsStandortkorrektur/Validierung_paper/ap.png', dpi=400)
plt.show

# =============================================================================
# 
# =============================================================================

sns.set_style("whitegrid")

# Set the figure size (in inches)
fig, ax = plt.subplots(figsize=(8, 6))

x = metrics_df2.index.tolist()
plt.xticks(range(0, 18, 2))

# Use more distinguishable colors and line styles
plt.plot(x, metrics_df['epoch_loss'], 'r-', label='Total Loss (unfiltered)', linewidth=2)
plt.plot(x, metrics_df['epoch_regression_loss'], 'b-', label='Regression Loss (unfiltered)', linewidth=2)
plt.plot(x, metrics_df['epoch_classification_loss'], 'g-', label='Classification Loss (unfiltered)', linewidth=2)

plt.plot(x, metrics_df2['epoch_loss'], 'r--', label='Total Loss (filtered)', linewidth=2)
plt.plot(x, metrics_df2['epoch_regression_loss'], 'b--', label='Regression Loss (filtered)', linewidth=2)
plt.plot(x, metrics_df2['epoch_classification_loss'], 'g--', label='Classification Loss (filtered)', linewidth=2)

plt.title('First and Second Training Losses', fontsize=16)
plt.xlabel('Epochs', fontsize=14)
plt.ylabel('Loss', fontsize=14)
plt.legend(loc='upper right', fontsize=12)

# Adjust tick font size
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

# Ensure tight layout
plt.tight_layout()

# Save the figure with a higher resolution for publication (adjust dpi as needed)
plt.savefig('C:/Users/mkleebauer/Documents/WKAsStandortkorrektur/Validierung_paper/loss.png', dpi=400)

plt.show





