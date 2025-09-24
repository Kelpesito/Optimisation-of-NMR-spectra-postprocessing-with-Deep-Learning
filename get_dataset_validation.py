import os
import numpy as np
from scipy.signal import resample
from tqdm import tqdm


def load_data_from_folder(folder):
    """
    Loads the files from a specified folder into a dicionary
    ----------
    Parameters:
    -----------
    folder: str
        Path for the containing files
    -----------
    Returns:
    --------
    dict
        A dictionary where keys are filenames and values are NumPy arrays
        loaded from the files. 
    """

    signals = {}
    for folder_ in tqdm(sorted(os.listdir(folder)),
                     desc=f"Loading data from {folder}"):
        for file in os.listdir(os.path.join(folder, folder_)):
            file_path = os.path.join(folder, folder_, file)
            if file != "ppm.npy":
                signals[f"{folder_}_{file}"] = np.load(file_path)
    
    return signals


def pre_process(unphased, phased, n=800):
    # Get real parts
    unphased = np.real(unphased)
    phased = np.real(phased)
    
    # Resample signals
    unphased = resample(unphased, n)
    phased = resample(phased, n)
    
    # Normalize data
    unphased = unphased / np.max(np.abs(unphased))
    phased = phased / np.max(np.abs(phased))
    
    # Change format to float32
    unphased = unphased.astype(np.float32)
    phased = phased.astype(np.float32)
    
    return unphased, phased
    
    
def prepare_dataset():
    # Load data
    X_dict = load_data_from_folder("Validation_Data_Lab//Data//unphased")
    y_dict = load_data_from_folder("Validation_Data_Lab//Data//phased")
    
    x, y = [], []
    for name in tqdm(X_dict, desc="Preparing dataset"):
        unphased = X_dict[name]
        phased = y_dict[name]
        
        # Pre-process signals
        unphased, phased = pre_process(unphased, phased)
        x.append(unphased)
        y.append(phased)
    
    x = np.array(x)
    y = np.array(y)
    
    return x, y
        