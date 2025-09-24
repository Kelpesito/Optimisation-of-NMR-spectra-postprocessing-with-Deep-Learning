import numpy as np
import os
from sklearn.model_selection import train_test_split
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
    for file in tqdm(sorted(os.listdir(folder)),
                     desc=f"Loading data from {folder}"):
        file_path = folder + file
        signals[file] = np.load(file_path)
    return signals


def pre_process(altered_signal, gt_signal):
    """
    Preprocesses a pair of signals by extracting the real part, normalizing
    and converting to float32.

    The normalization is done by dividing alytered signal and ground-truth by
    the maximum absolute value of the altered signal.
    ----------
    Parameters:
    -----------
    altered_signal: np.ndarray
        The distorted input signal, complex-valued.
    gt_signal: np.ndarray
        The corresponding ground-truth signal, complex-valued.
    -----------
    Returns:
    --------
    tuple[np.array]
        - `altered_signal`: Pre-processed version of the input signal
        - `gt_signal`: Pre-processed version of the input signal
    """

    # Get the real part of the signals
    altered_signal = np.real(altered_signal)
    gt_signal = np.real(gt_signal)

    # Normalize data
    m = np.max(np.abs(altered_signal))  # Factor to normalize data
    altered_signal = altered_signal / m
    gt_signal = gt_signal / m

    # Change format to float32
    altered_signal = altered_signal.astype(np.float32)
    gt_signal = gt_signal.astype(np.float32)

    return altered_signal, gt_signal


def pre_process_multioutput(altered_signal, intermediate_signals,
                            final_signal):
    """
    Preprocesses an input signal and multiple output signals by extracting the
    real part, normalizing and converting to float32 format.
    
    The normalization is done by dividing alytered signal and ground-truths by
    the maximum absolute value of the altered signal.
    ----------
    Parameters:
    -----------
    altered_signal: np.ndarray
        The distorted input signal, complex-valued
    intermediate_signals: list[np.ndarray]
        List of intermediate ground-truth signals, complex-valued
    final_signal: list[np.ndarray]
        The final ground-truth signal, complex-valued
    -----------
    Returns:
    --------
    tuple:
        - `altered_signal`: np.ndarray
            Pre-processed version of the input signal
        - `intermediate_signals`: list[np.ndarray]
            List of pre-processed versions intermediate and final signal
    """

    # Get the real part
    altered_signal = np.real(altered_signal)
    intermediate_signals = [np.real(int_signal)
                            for int_signal in intermediate_signals]
    final_signal = np.real(final_signal)

    # Normalize data
    m = np.max(np.abs(altered_signal))  # Factor to normalize data
    altered_signal = altered_signal / m
    intermediate_signals = [int_signal / m
                            for int_signal in intermediate_signals]
    final_signal = final_signal / m

    # Change format to float32
    altered_signal = altered_signal.astype(np.float32)
    intermediate_signals = [int_signal.astype(np.float32)
                            for int_signal in intermediate_signals]
    final_signal = final_signal.astype(np.float32)

    intermediate_signals.append(final_signal)

    return altered_signal, intermediate_signals


def prepare_dataset(altered_folder, corrected_folder, test_size=0.1,
                    random_state=123456):
    """
    Loads and preprocesses signals from specified folders, and splits them
    into training and test sets.
    ----------
    Parameters:
    altered_folder: str
        Path to the folder containing distorted input signals
    corrected_folder: str
        Path to the folder containing corrected ground-truth signals
    test_size: float
        Proportion of the dataset to include in the test split.
        Default = 0.1
    random_state: int
        Random seed used for reproducibility
        Default = 123456
    -----------
    Returns:
    --------
    tuple[tuple[nd.array]]
        (X_train, y_train), (X_test, y_test) containing the training and
        testing datasets.
    """

    # Load data
    X_dict = load_data_from_folder(altered_folder)
    y_dict = load_data_from_folder(corrected_folder)
    
    x, y = [], []
    for altered_name, altered_signal in tqdm(X_dict.items(),
                                             desc="Preparing dataset"):
        # Get name and ground-truth signal
        gt_name = altered_name.split('_')[0]
        try:
            gt_signal = y_dict[gt_name + ".npy"]
        except Exception:
            gt_signal = y_dict[altered_name]

        # Pre-process signal
        altered_signal, gt_signal = pre_process(altered_signal, gt_signal)
        x.append(altered_signal)
        y.append(gt_signal)
    
    x = np.array(x)
    y = np.array(y)
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state)
    
    return (X_train, y_train), (X_test, y_test)


def prepare_multioutput_dataset(altered_folder, corrected_folders,
                                test_size=0.1, random_state=123456):
    """
    Loads and preprocesses signals for a multi-output model, then splits them
    into training and test sets.
    ----------
    Parameters:
    -----------
    altered_folder: str
        Path to the folder containing distorted input signals
    corrected_folders: list[str]
        List of paths to folders containing the corrected versions of the
        signals
    test_size: float
        Proportion of the dataset to include in the test split.
        Default = 0.1
    random_state: int
        Random seed used for reproducibility
        Default = 123456
    -----------
    Returns:
        tuple[tuple[nd.array]]
            A tuple ((X_train, y_train), (X_test, y_test)), where:
                - `X_train` and `X_test` are arrays of preprocessed input signals.
                - `y_train` and `y_test` are arrays of shape (num_samples, num_outputs, signal_length), 
                containing all output targets per input.
    
    """

    # Load data
    X_dict = load_data_from_folder(altered_folder)
    y_dicts = [load_data_from_folder(folder) for folder in corrected_folders]
    num_outputs = len(y_dicts)

    x = []
    y = [[] for _ in range(num_outputs)]
    for altered_name, altered_signal in tqdm(X_dict.items(),
                                             desc="Preparing dataset"):
        # Get name and ground-truth signal
        gt_name = altered_name.split("_")[0]
        gt_signal = y_dicts[-1][gt_name+".npy"]
        intermediate_signals = []
        for i in range(num_outputs-1):
            int_signal = y_dicts[i][altered_name]
            intermediate_signals.append(int_signal)
        
        # Pre-process signal
        altered_signal, gt_signals = pre_process_multioutput(
            altered_signal, intermediate_signals, gt_signal)
        x.append(altered_signal)
        for i in range(num_outputs):
            y[i].append(gt_signals[i])
        
    x = np.array(x)
    y = np.array(y)
    y = np.transpose(y, (1, 0, 2))

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state)

    return (X_train, y_train), (X_test, y_test)

