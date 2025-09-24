import numpy as np
from scipy.stats import norm

from peak_areas import find_peaks_spectrum

def calculate_snr(signal, noise, y_true, epsilon=1e-7):
    snrs = []
    for i, (signal_i, noise_i, y_true_i) in enumerate(zip(signal, noise, y_true)):
        if len(signal_i.shape) == 3:
            signal_i = np.ravel(signal_i)
        
        peaks, widths = find_peaks_spectrum(y_true_i)
        for j, peak in enumerate(peaks):
            left = int(widths[2][j])
            right = int(widths[3][j])
            
            A = np.abs(np.max(signal_i[left:right]))
            mad = np.median(np.abs(noise_i))
            sigma = 1/norm.ppf(0.75)*mad
            
            snr = 20*np.log10((A + epsilon)/(sigma + epsilon))
            
            snrs += [snr]
    
    return snrs
            