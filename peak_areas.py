from scipy.signal import find_peaks, peak_widths
from scipy.integrate import simpson
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def find_peaks_spectrum(y, min_height=0, prominence=0.03):
    # 1. Peak detection
    peaks, _ = find_peaks(y, height=min_height * np.max(y), prominence=prominence)
    
    # 2. Calculate width
    widths = peak_widths(y, peaks, rel_height=0.9)
    
    return peaks, widths
    
    
def calculate_areas(x, y, min_height=0, prominence=0.03):
    peaks, widths = find_peaks_spectrum(y, min_height, prominence)
    
    areas = []
    limites = []
    for i, peak in enumerate(peaks):
        left = int(widths[2][i])
        right = int(widths[3][i])
        
        x_peak = x[left:right]
        y_peak = y[left:right]
        
        area = simpson(y_peak, x_peak)
        areas.append((peak, x[peak], area))
        limites.append((x[left], x[right]))
    
    return areas, peaks, limites, widths


def calculate_areas_pred(x, y_pred, peaks, real_widths):
    areas = []
    for i, peak in enumerate(peaks):
        left = int(real_widths[2][i])
        right = int(real_widths[3][i])
        
        x_peak = x[left:right]
        y_peak = y_pred[left:right]
        
        area = simpson(y_peak, x_peak)
        areas.append((peak, x[peak], area))
    
    return areas


def plot_example_errors(model_name, f, y_true, y_pred, peaks, areas_true, areas_pred, limits):
    plt.subplots(1,2, figsize=(12, 3))
    plt.subplot(1,2,1)
    plt.plot(f, y_true, label="Spectrum")
    plt.plot(f[peaks], y_true[peaks], "rx", label="Peaks")
    for i, (idx, centro, area) in enumerate(areas_true):
        x_left, x_right = limits[i]

        # Rellenar el área bajo el pico
        mask = (f >= x_left) & (f <= x_right)
        plt.fill_between(f[mask], y_true[mask], alpha=0.3)

        plt.text(centro, y_true[idx] + 0.05, f"{area:.3f}", ha='center', fontsize=10)

    plt.legend()
    plt.title("Real peak areas", fontsize=14, weight="bold")
    plt.xlabel("Frequency (Hz)", fontsize=12)
    plt.ylabel("Intensity (A.U.)", fontsize=12)
    
    plt.subplot(1,2,2)
    plt.plot(f, y_pred, label="Spectrum")
    plt.plot(f[peaks], y_pred[peaks], "rx", label="Peaks")
    for i, (idx, centro, area) in enumerate(areas_pred):
        x_left, x_right = limits[i]

        # Rellenar el área bajo el pico
        mask = (f >= x_left) & (f <= x_right)
        plt.fill_between(f[mask], y_pred[mask], alpha=0.3)

        plt.text(centro, y_pred[idx] + 0.05, f"{area:.3f}", ha='center', fontsize=10)

    plt.legend()
    plt.title("Predicted peak areas", fontsize=14, weight="bold")
    plt.xlabel("Frequency (Hz)", fontsize=12)
    plt.ylabel("Intensity (A.U.)", fontsize=12)
    
    plt.suptitle(f"Example of real vs predicted peak areas. {model_name}", fontsize=14)
    plt.tight_layout()
    sns.despine()
    plt.show()
    
    
def plot_example_errors_2(f, x_test, y_true, y_pred, peaks, areas_true, areas_pred, limits, save=None):
    plt.subplots(1,3, figsize=(18, 3))
    plt.subplot(1,3,1)
    plt.plot(f, y_true, label="Spectrum")
    plt.plot(f[peaks], y_true[peaks], "rx", label="Peaks")
    for i, (idx, centro, area) in enumerate(areas_true):
        x_left, x_right = limits[i]

        # Rellenar el área bajo el pico
        mask = (f >= x_left) & (f <= x_right)
        plt.fill_between(f[mask], y_true[mask], alpha=0.3)

        plt.text(centro, y_true[idx] + 0.05, f"{area:.3f}", ha='center', fontsize=10)

    plt.legend()
    plt.title("Real peak areas", fontsize=14, weight="bold")
    plt.xlabel("Frequency (Hz)", fontsize=12)
    plt.ylabel("Intensity (A.U.)", fontsize=12)
    
    plt.subplot(1,3,2)
    plt.plot(f, y_pred, label="Spectrum")
    plt.plot(f[peaks], y_pred[peaks], "rx", label="Peaks")
    for i, (idx, centro, area) in enumerate(areas_pred):
        x_left, x_right = limits[i]

        # Rellenar el área bajo el pico
        mask = (f >= x_left) & (f <= x_right)
        plt.fill_between(f[mask], y_pred[mask], alpha=0.3)

        plt.text(centro, y_pred[idx] + 0.05, f"{area:.3f}", ha='center', fontsize=10)

    plt.legend()
    plt.title("Predicted peak areas", fontsize=14, weight="bold")
    plt.xlabel("Frequency (Hz)", fontsize=12)
    plt.ylabel("Intensity (A.U.)", fontsize=12)
    
    plt.subplot(1,3,3)
    plt.plot(f, x_test)
    plt.xlabel("Frequency (Hz)", fontsize=12)
    plt.ylabel("Intensity (A.U.)", fontsize=12)
    plt.title("Input", weight="bold")
    
    plt.suptitle("Example of real vs predicted peak areas.", fontsize=14)
    plt.tight_layout()
    sns.despine()
    if save:
        plt.savefig("model_analysis/example_peaks/" + save + ".png", dpi=300, bbox_inches='tight')
    plt.show()
    

def calculate_peak_int_errors(model_name, y_test, y_pred, n, f=np.linspace(-40, 40, 800), eps=1e-7, min_height=0, plot=True, version=1,
                              x_test=None, save=None):
    errors = []
    for i, (y_true_i, y_pred_i) in enumerate(zip(y_test, y_pred)):
        y_pred_i = np.ravel(y_pred_i)
        
        # Calculate real peak areas
        areas_true, peaks, limits, real_widths = calculate_areas(f, y_true_i, min_height=min_height)
        
        # Calculate predicted peak areas
        areas_pred = calculate_areas_pred(f, y_pred_i, peaks, real_widths)
        
        areas_true_value = [areas_true[j][2] for j in range(len(areas_true))]
        areas_pred_value = [areas_pred[j][2] for j in range(len(areas_pred))]
        areas_error = [(areas_pred_value[j] - areas_true_value[j]) / (areas_true_value[j] + eps) * 100 for j in range(len(areas_true_value))]
        
        errors += areas_error
        
        if i == n and plot and version == 1:
            plot_example_errors(model_name, f, y_true_i, y_pred_i, peaks, areas_true, areas_pred, limits)
        elif i == n and version == 2 and x_test is not None:
            x_test_i = x_test[i]
            plot_example_errors_2(f, x_test_i, y_true_i, y_pred_i, peaks, areas_true, areas_pred, limits, save)
    
    return errors


def map_peak_spectrum(y_true):
    spectra = []
    for i, (y_true_i) in enumerate(y_true):
        peaks, widths = find_peaks_spectrum(y_true_i)
        for j, peak in enumerate(peaks):
            spectra += [i]
    
    return spectra
