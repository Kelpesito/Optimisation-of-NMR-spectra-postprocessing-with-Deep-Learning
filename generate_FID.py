import json
import numpy as np
import os
from scipy.stats import truncnorm
from tqdm import tqdm

with open("data_gen_params.json", "r") as file:
    data_gen = json.load(file)


def generate_FIDs(num, folder, fs=1024, T=10, perc_rep=0.7, perc_high=0.2, 
                  seed=123456):
    """
    Generate the files with synthetic FID.
    --------
    Parameters:
    -----------
    num: int
        Number of FID to be generated
    folder: str
        Direction of the folder to be saved
    fs: number
        Sampling rate, in Hz (number of points in a second).
        By default = 1024 Hz
    perc_rep: float
        Percentage of signals that are representative. By default = 70%
    perc_high: float
        If a signal is representative, the percentage of peaks that are high. 
        By default = 20%
    T: number
        Acquisition time, in seconds. By default = 10 s
    seed: number
        Seed to initialize random algorithms. By default = 123456
    -----------
    Returns:
    --------
    None
    """

    np.random.seed(seed)
    
    fid_folder = folder + "FID/"  # Folder to save the FIDs
    # Folder to save the FID parameters
    fid_params_folder = folder + "FID_params/"

    
    t = np.arange(0, T, 1/fs)  # Time vector
    
    for i in tqdm(range(num), desc="Generating FIDs"):
        # Number of peaks
        num_peaks = np.random.randint(data_gen["K"][0], data_gen["K"][1],
                                      dtype=int)
        # Choice if this is a representative signal
        rep = np.random.choice([True, False], p=[perc_rep, 1-perc_rep])
        
        # Containers for the parameters of sub-FIDs
        As = []  # Amplittude
        f0s = []  # Frequency
        T2s = []  # T2 relaxation
        FID = np.zeros(len(t))  # Initialization of FID
        for k in range(num_peaks):
            # Ak selection
            if rep:  # Representative
                if k+1 <= np.ceil(perc_high*num_peaks):  # High peak
                    A = np.random.uniform(data_gen["Ak_rep_high"][0],
                                          data_gen["Ak_rep_high"][1])
                else:  # Low peak
                    A = np.random.uniform(data_gen["Ak_rep_low"][0],
                                          data_gen["Ak_rep_low"][1])
            else:  # Non-representative
                A = np.random.uniform(data_gen["Ak_no_rep"][0],
                                      data_gen["Ak_no_rep"][1])

            # fk selection
            f0 = np.random.uniform(data_gen["fk"][0], data_gen["fk"][1])
            # T2 selection
            T2 = np.random.uniform(data_gen["T2k"][0], data_gen["T2k"][1])
            
            # Save params
            As += [A]
            f0s += [f0]
            T2s += [T2]
            
            # FID generation
            fid = A * np.exp(1j*2*np.pi*f0*t) * np.exp(-1/T2*t)
            FID = FID + fid
    
        # Save FID and parameters
        np.save(fid_folder + f"{i+1}.npy", FID)
        dic = {"representative": int(rep),
               "K": num_peaks,
               "Ak": As,
               "fk": f0s,
               "T2k": T2s}
        with open(fid_params_folder + f"{i+1}.json", "w") as f:
            json.dump(dic, f)


def get_clean_spectra(folder):
    """
    Transforms the FID signals to the frequency domain
    --------
    Parameters:
    -----------
    folder: str
        Direction of the folder to be loaded and saved
    -----------
    Returns:
    --------
    None
    """

    fid_folder = folder + "FID/"  # Folder to load the FIDs
    clean_spectra_folder = folder + "clean/"  # Folder to save the spectra
    
    list_fid = os.listdir(fid_folder)  # List of FIDs files
    for fid_file in tqdm(list_fid, desc="Processing Spectra"):
        fid = np.load(fid_folder + fid_file)
        spectrum = np.fft.fftshift((np.fft.fft(fid)))
        
        # Save spectrum
        np.save(clean_spectra_folder + fid_file, spectrum)


def add_noise_phase_error_baseline(num, folder, fs=1024, BW=80, seed=123456):
    """
    Generate alterations (noise, baseline, phase errors) to the spectra
    --------
    Parameters:
    -----------
    num: int
        Number of altered signals generated for each clean signal
    folder: str
        Direction of the folder to be loaded and saved
    fs: number
        Sampling rate, in Hz (number of points in a second).
        By default = 1024 Hz
    BW: number
        Bandwith, in Hz (Frequency range where there is signal).
        By default = 80 Hz
    seed: number
        Seed to initialize random algorithms. By default = 123456
    -----------
    Returns:
    --------
    None
    """
    
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    
    # Folders where to load or save the signals
    fid_folder = folder + "FID/"
    clean_spectra_folder = folder + "clean/"
    phase_spectra_folder = folder + "phase/"
    baseline_spectra_folder = folder + "baseline/"
    pe_bl_spectra_folder = folder + "phase_baseline/"
    noised_spectra_folder = folder + "noised/"
    phase_noised_spectra_folder = folder + "noised_phase/"
    baseline_noised_spectra_folder = folder + "noised_baseline/"
    pe_bl_noised_spectra_folder = folder + "noised_phase_baseline/"
    alteration_params_folder = folder + "alteration_params/"

    list_fid = os.listdir(fid_folder)  # List of FIDs files
    list_clean = os.listdir(clean_spectra_folder)  # List od spectra files
    for fid_file, clean_spectrum_file in tqdm(zip(list_fid, list_clean),
                                              total=len(list_fid), 
                                              desc="Generating alterations"):
        
        i, _ = os.path.splitext(clean_spectrum_file)
        # Load fid and spectrum
        fid = np.load(fid_folder + fid_file)
        spectrum = np.load(clean_spectra_folder + clean_spectrum_file)
        N = len(fid)  # Number of points in the signal
        f = np.fft.fftshift(np.fft.fftfreq(N)*fs)  # Frequency vector
        
        # Indexs to Crop spectra
        lim_inf, lim_sup = N//2 - BW*N//(2*fs), N//2 + BW*N//(2*fs)  
        for j in range(num):
            if j > 0:
                # Noise params
                # Cálculo de a y b para truncnorm
                a = (data_gen["F"][0] - data_gen["F"][2]) / data_gen["F"][3]
                b = (data_gen["F"][1] - data_gen["F"][2]) / data_gen["F"][3]
                noise_factor = truncnorm(a, b, loc=data_gen["F"][2],
                                         scale=data_gen["F"][3]).rvs(random_state=rng)
                noise_std = np.random.uniform(data_gen["sigma"][0],
                                              data_gen["sigma"][1])
                # Phase error params
                phi_0 = np.random.uniform(data_gen["phi_0"][0],
                                          data_gen["phi_0"][1])
                phi_1 = np.random.normal(0, data_gen["phi_1"])
                # Baseline params
                # Add sinc baseline
                A = np.exp(np.random.uniform(np.log(data_gen["A"][0]),
                                             np.log(data_gen["A"][1])))
                B = 1/np.random.uniform(data_gen["B"][0], data_gen["B"][1])
                C = np.random.uniform(data_gen["C"][0], data_gen["C"][1])

                # Save params
                dic = {"Noise_f": noise_factor,
                       "Noise_std": noise_std,
                       "phi_0": phi_0,
                       "phi_1": phi_1,
                       "sinc_A": A,
                       "sinc_B": B,
                       "sinc_C": C}
                with open(alteration_params_folder + f"{i}_{j+1}.json",
                          "w") as file:
                    json.dump(dic, file)

                # Phase error
                spectrum_phase = spectrum * np.exp(1j*phi_0)  # PE spectrum

                ## Baseline alteration
                baseline = A*np.sinc(B*(f-C))  # sinc baseline
                # P1 error
                spectrum_baseline = spectrum * np.exp(1j*2*np.pi*phi_1*f) \
                    + baseline
                
                # Spectrum with phase error and linebase alteration
                spectrum_phase_baseline = spectrum_phase \
                    * np.exp(1j*2*np.pi*phi_1*f) + baseline

                ## Generate noise
                a = np.random.normal(0, noise_std, N)  # Real part noise
                b = np.random.normal(0, noise_std, N)  # Imaginary part noise
                n = a + b*1j  # Noise signal (before amplify)
                noise = noise_factor * n  # Noise signal
                fid_noise = fid + noise  # Noised FID

                # Noised spectrum
                spectrum_noise = np.fft.fftshift((np.fft.fft(fid_noise))) 
                
                # Phase error. PE, noised spectrum
                spectrum_noise_phase = spectrum_noise * np.exp(1j*phi_0)  

                # Baseline alteration
                spectrum_noise_baseline = spectrum_noise \
                    * np.exp(1j*2*np.pi*phi_1*f) + baseline

                # Noised spectrum with phase error and linebase alteration
                spectrum_noise_phase_baseline = spectrum_noise_phase\
                    * np.exp(1j*2*np.pi*phi_1*f) + baseline
                
                # Save spectra
                np.save(phase_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum_phase[lim_inf:lim_sup])
                np.save(baseline_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum_baseline[lim_inf:lim_sup])
                np.save(pe_bl_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum_phase_baseline[lim_inf:lim_sup])
                np.save(noised_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum_noise[lim_inf:lim_sup])
                np.save(phase_noised_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum_noise_phase[lim_inf:lim_sup])
                np.save(baseline_noised_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum_noise_baseline[lim_inf:lim_sup])
                np.save(pe_bl_noised_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum_noise_phase_baseline[lim_inf:lim_sup])
        
            else:  # If j = 0, save original clean spectra in altered folders
                np.save(phase_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum[lim_inf:lim_sup])
                np.save(baseline_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum[lim_inf:lim_sup])
                np.save(pe_bl_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum[lim_inf:lim_sup])
                np.save(noised_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum[lim_inf:lim_sup])
                np.save(phase_noised_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum[lim_inf:lim_sup])
                np.save(baseline_noised_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum[lim_inf:lim_sup])
                np.save(pe_bl_noised_spectra_folder + f"{i}_{j+1}.npy",
                        spectrum[lim_inf:lim_sup])

        # Save original spectra (cropped)
        np.save(clean_spectra_folder + f"{i}.npy", spectrum[lim_inf:lim_sup])
