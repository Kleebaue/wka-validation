# -*- coding: utf-8 -*-
"""
Created on Mon Nov  2 09:59:02 2020

@author: mkleebauer
"""
# functions to prepare trainingsdata for retinanet
# using retinanets csv generator

import pandas as pd


def check_even_odd(num):
    '''
    Check if an integer is even or odd and returning 0 if integer is even and
    1 if integer is odd

    Parameters
    ----------
    num : integer

    Returns
    -------
    0 or 1 as integer

    '''
    if(num % 2) == 0:
        even_odd_output = 0
    else:
        even_odd_output = 1
    return even_odd_output


def get_picture_dop(coordinate_x,
                    coordinate_y,
                    compose,
                    storage_path_pictures):
    '''
    The function creating a  picturepath, including picture name for each DOP
    according to the specification of picture names of the BKG.

    Parameters
    ----------
    coordinate_x : TYPE
        DESCRIPTION.
    coordinate_y : TYPE
        DESCRIPTION.
    compose : rgb oder cir oder ir as stinrg
    storage_path_pictures: path to folder containing pictures as sting

    Returns
    -------
    picture_path as sting

    '''

    int_to_check_even_odd = int(str(coordinate_x)[3:4])
    correct_x = check_even_odd(int_to_check_even_odd)
    xnew = int_to_check_even_odd - correct_x

    int_to_check_even_odd = int(str(coordinate_y)[4:5])
    correct_y = check_even_odd(int_to_check_even_odd)
    ynew = int_to_check_even_odd - correct_y

    picture_path = str(storage_path_pictures
                       + 'dop20_'
                       + compose
                       + '_32'
                       + str(coordinate_x)[0:3]
                       + str(xnew) + '_'
                       + str(coordinate_y)[0:4]
                       + str(ynew)
                       + '.tif')

    return picture_path


def adding_info_for_annotable(coordinate_x,
                              coordinate_y,
                              picture_path,
                              xlower,
                              ylower,
                              class_name,
                              buffer,
                              pixel_width,
                              pixel_height,
                              resolution):
    '''
    using coordinates from coordinates_df to create a dataframe containing
    relative location of the bounding boxes called annotationstable,
    retinanets csv.

    only annotationtable completely lying inside pictures will used as
    if min_x > xlower or max_x < (xlower + pixel_width * resolution) or
    min_y < ylower or max_y < (ylower + pixel_height * resolution)

    Parameters
    ----------
    coordinate_x : objects x coordinate as string
    coordinate_y : objects y coordinate as string
    picture_path : DOP's path as string
    xlower : x coordinate of the lower left corner of the DOP as string
    ylower : y coordinate of the lower left corner of the DOP as string
    class_name : objects class name used for the training
    buffer : distance from the center of the object to draw a rectangle as num
    pixel_width : number of horizontal pixals in the DOP as num
    pixel_height : number of vertical pixals in the DOP as num
    resolution : each pixels size as num

    Returns
    -------
    minx_rel : TYPE
        DESCRIPTION.
    miny_rel : TYPE
        DESCRIPTION.
    maxx_rel : TYPE
        DESCRIPTION.
    maxy_rel : TYPE
        DESCRIPTION.
    class_name : TYPE
        DESCRIPTION.
    object_completely_in_pic : TYPE
        DESCRIPTION.
    '''

    min_x = coordinate_x - buffer
    max_x = coordinate_x + buffer
    min_y = coordinate_y - buffer
    max_y = coordinate_y + buffer

    minx_rel = int((min_x - xlower) / resolution)  # round off
    maxx_rel = int((max_x - xlower) / resolution)  # round up

    maxy_rel = int(pixel_height + (ylower - min_y) / resolution)  # round off
    miny_rel = int(pixel_height + (ylower - max_y) / resolution)  # round up

    if (minx_rel > 0 and miny_rel > 0 and maxx_rel < int(pixel_width) and
            maxy_rel < pixel_height):

        object_completely_in_pic = 'True'
        return minx_rel, miny_rel, maxx_rel, maxy_rel, \
            class_name, object_completely_in_pic

    else:
        object_completely_in_pic = 'False'
        return minx_rel, miny_rel, maxx_rel, maxy_rel, \
            class_name, object_completely_in_pic


def create_classtable(annotationtable_df):
    '''
    The function creates a dataframe containing object classes of the
    annotation table. For this purpose a column is added, which contains a
    consecutive number for each object class. The table is needed by
    RetinaNet when training with the csv generator.

    Parameters
    ----------
    annotationtable_df : the dataframe needs a column called 'class_name'

    Returns
    -------
    a dataframe containing a column containing all object classes as sting
    and a column containing a consecutive number for each object class.

    '''
    object_classes = annotationtable_df['class_name'].drop_duplicates()
    dataframe_classes = pd.DataFrame(object_classes)
    dataframe_classes['id'] = dataframe_classes.index
    return(dataframe_classes)
