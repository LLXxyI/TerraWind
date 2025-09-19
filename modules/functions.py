import os
from datetime import datetime
# Installed packages
from osgeo import gdal, gdal_array
import numpy as np
import torch
# Project modules
from progsettings import t_device, t_type


def compute_slope_aspect(dem, res):
    """Computes the slope and trigonometric aspect of the input 2D array 'dem' with spatial resolution 'res'."""

    fileout_temp = 'slope_aspect_temp'
    aspect = gdal.DEMProcessing(str(fileout_temp),
                                gdal_array.OpenNumPyArray(dem / res,False),
                                'aspect', zeroForFlat=True,
                                trigonometric=True).ReadAsArray()
    aspect *= np.pi / 180
    aspect[0, :] = aspect[1, :]  # gdal generates wrong values
    aspect[-1, :] = aspect[-2, :]
    aspect[:, 0] = aspect[:, 1]
    aspect[:, -1] = aspect[:, -2]

    slope = gdal.DEMProcessing(str(fileout_temp),
                               gdal_array.OpenNumPyArray(dem / res,False),
                               'slope', zeroForFlat=True,
                               trigonometric=True).ReadAsArray()
    slope *= np.pi / 180
    slope[0, :] = slope[1, :]  # gdal generates wrong values
    slope[-1, :] = slope[-2, :]
    slope[:, 0] = slope[:, 1]
    slope[:, -1] = slope[:, -2]

    os.remove(fileout_temp)

    return (slope, aspect)


def generate_time_features(timestamp):
    """Generates for each datetime in the list 'timestamp' 4 time features.

    Those features are the sine and cosine of the time of the year and sine and cosine of the time of the day.
    Values are thus between -1 and 1.
    For time of year, sin=0 and cos=1 for June 21st (summer solstice)
    For time of day, sin=0 and cos=1 for 13h30 (solar zenith)

    Returns 'time_feature', a numpy array (n_times, 4)
    """
    if not isinstance(timestamp, list):
        timestamp = [timestamp]
    hour_in_year = [(t - datetime(timestamp[0].year - 1, 6, 21, 0)).seconds / 3600 +
                    (t - datetime(timestamp[0].year - 1, 6, 21, 0)).days * 24
                    for t in timestamp]
    hour_in_year = np.asarray(hour_in_year, dtype=np.float32)
    sin_year = np.sin((hour_in_year) / (365.25 * 24) * 2 * np.pi)
    cos_year = np.cos((hour_in_year) / (365.25 * 24) * 2 * np.pi)

    hour_in_day = [t.hour for t in timestamp]
    hour_in_day = np.asarray(hour_in_day, dtype=np.float32)
    sin_day = np.sin((hour_in_day - 13.5) / 24 * 2 * np.pi)  # 13h30 is the average solar zenith time
    cos_day = np.cos((hour_in_day - 13.5) / 24 * 2 * np.pi)

    time_feature = np.vstack((sin_year, cos_year, sin_day, cos_day)).T

    return time_feature
