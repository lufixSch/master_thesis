from numpy import ndarray
from pandas import DataFrame

def scale_min_max(data: ndarray | DataFrame, min: ndarray, max: ndarray):
    """Scale data in array or DataFrame using min and max values"""

    return (data - min) / (max - min)
