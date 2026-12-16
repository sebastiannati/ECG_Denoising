import numpy as np
import itertools
import random
import wfdb
import os
import matplotlib.pyplot as plt

os.chdir('src/')

N_LEADS = 12
LEADS = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6'] # Order of the PTB-XL records
DURATION = 10 # seconds

def get_time(x):
    '''
    Time vector of one lead. x holds the 12 leads one after the other, all recorded
    simultaneously : each lead lasts 10 seconds and starts at t = 0.
    '''
    n_samples = len(x) // N_LEADS
    return np.arange(n_samples) * DURATION / n_samples

def get_PLI_noise(x,noise_power):
    '''
    Generates PLI noise with a frequency of 50 Hz to be added to the input signal x.

    Parameters:
        x (numpy array): Input signal.

    Returns:
        numpy array: PLI noise with the same length as x.
    '''
    t = get_time(x)
    
    # Generate a random phase shift for each lead
    phase_noise = np.random.uniform(0, 2 * np.pi, (N_LEADS, 1))
    
    # Generate the PLI noise signal
    # At 100 Hz, 50 Hz is the Nyquist frequency : the sampled noise alternates between +a and -a
    pli_noise = np.sin(2 * np.pi * 50 * t + phase_noise).flatten()

    return pli_noise * np.sqrt(noise_power / np.mean(pli_noise ** 2))

def get_BW_noise(x,noise_power):
    '''
    Generates Baseline Wander (BW) noise to be added to the input signal x.

    Parameters:
        x (numpy array): Input signal.

    Returns:
        numpy array: BW noise with the same length as x.
    '''
    t = get_time(x)

    delta_f = 1 / DURATION  # Frequency resolution : fs / N = 0.1 Hz
    K = round(0.5 / delta_f)  # Highest component : 0.5 Hz
    k = np.arange(K + 1)

    # Generate random coefficients and phases for each lead and each sinusoidal component
    a_k = np.random.uniform(0, 1, (N_LEADS, K + 1, 1))  # Random amplitudes
    phase_noise = np.random.uniform(0, 2 * np.pi, (N_LEADS, K + 1, 1))  # Random phases

    # Sum the contribution of each sinusoidal component
    angles = 2 * np.pi * delta_f * k[None, :, None] * t + phase_noise
    bw_noise = (a_k * np.cos(angles)).sum(axis=1).flatten()

    return bw_noise * np.sqrt(noise_power / np.mean(bw_noise ** 2))

def get_EMG_noise(x, noise_power):
    '''
    Generates Electromyographic (EMG) noise to be added to the input signal x.

    Parameters:
        x (numpy array): Input signal.
        SNR_dB (float): Desired Signal-to-Noise Ratio in decibels.

    Returns:
        numpy array: EMG noise with the same length as x.
    '''
    # Generate white Gaussian noise with zero mean and unit variance
    emg_noise = np.random.normal(0, 1, len(x))

    # Scale the noise to match the desired noise power
    emg_noise = emg_noise * np.sqrt(noise_power / np.mean(emg_noise ** 2))

    return emg_noise

def get_white_gaussian_noise(x, noise_power):

    noise = np.random.normal(0, np.sqrt(noise_power), len(x))

    return noise

def get_EMA_noise(x, noise_power):
    '''
    Adds random artifacts to the input signal x.

    Parameters:
        x (numpy array): Input signal (e.g., signal with BW noise).    

    Returns:
        numpy array: Signal with added random artifacts.
    '''

    ema_noise = np.zeros_like(x)

    num_artifacts = np.random.randint(1,10)

    # Add random artifacts
    for _ in range(num_artifacts):

        duration = np.random.randint(10,50) if len(x) == 12000 else np.random.randint(50,250)

        # Random start index for the artifact
        start_idx = np.random.randint(0, len(x) - duration)
        
        # Add the artifact (random Gaussian noise) to the signal
        ema_noise[start_idx:start_idx + duration] +=  np.random.normal(0, 1, duration) #over 50-250 samples

    if np.mean(ema_noise ** 2) == 0:
        return ema_noise  # return as is (all zeros)

    return ema_noise * np.sqrt(noise_power / np.mean(ema_noise ** 2))

def get_random_combination_weights(n=5):
    weights = np.random.rand(n)
    return weights / np.sum(weights)

# Each signal keeps the same style in all the graphs. The noisy signal is always drawn behind.
SIGNAL_STYLES = {'Noisy':    dict(color='#8a8984', alpha=0.55, linewidth=1.0, zorder=2),
                 'Original': dict(color='#2a78d6', alpha=0.50, linewidth=3.0, zorder=3),
                 'Denoised': dict(color='#d9480f', alpha=1.00, linewidth=1.1, zorder=4)}

def plot_signal(signal,signal2 = None,name = "signal",label = "Original",label2 = "Denoised",title = None) :
    '''
    Plots the 12 leads of one or two signals (n_samples,12), and saves the figure in {name}_test.pdf.
    label and label2 are the names of the curves in the legend, and give their style (SIGNAL_STYLES).
    '''
    fig, axes = plt.subplots(N_LEADS, 1, figsize=(14, 2 * N_LEADS), sharex=True)

    for i in range(N_LEADS):
        axes[i].plot(signal[:, i], label=label, **SIGNAL_STYLES.get(label, {}))
        if signal2 is not None:
            axes[i].plot(signal2[:, i], label=label2, **SIGNAL_STYLES.get(label2, {}))
        axes[i].set_title(f'Lead {LEADS[i]}', loc='left', fontsize=11)
        axes[i].set_ylabel('Amplitude')
        axes[i].grid(color='#e8e7e3', linewidth=0.6)
        axes[i].spines[['top', 'right']].set_visible(False)
        axes[i].margins(x=0.005)
    axes[-1].set_xlabel('Time (samples)')

    if title is not None:
        fig.suptitle(title, fontsize=16, y=0.995)
    # One legend above the leads, so that it never hides the signals
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.984), ncol=2, frameon=False, fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.972)) # Keep some space for the title and the legend
    plt.savefig(f'{name}_test.pdf')
    plt.close(fig)

def plot_comparison(original,noisy,denoised,name,title,n_leads = 3) :
    '''
    Original vs denoised (left) and noisy vs denoised (right) in the same figure, for the first
    n_leads leads. The signals are (n_samples,12), the figure is saved in {name}.png.
    '''
    fig, axes = plt.subplots(n_leads, 2, figsize=(16, 2.3 * n_leads + 1), sharex=True, sharey='row')

    for col, (signal, label) in enumerate(((original, 'Original'), (noisy, 'Noisy'))):
        for i in range(n_leads):
            ax = axes[i, col]
            ax.plot(signal[:, i], label=label, **SIGNAL_STYLES[label])
            ax.plot(denoised[:, i], label='Denoised', **SIGNAL_STYLES['Denoised'])
            ax.grid(color='#e8e7e3', linewidth=0.6)
            ax.spines[['top', 'right']].set_visible(False)
            ax.margins(x=0.005)
        axes[0, col].set_title(f'{label} vs denoised', fontsize=13, pad=26)
        axes[0, col].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
        axes[-1, col].set_xlabel('Time (samples)')
    for i in range(n_leads):
        axes[i, 0].set_ylabel(f'Lead {LEADS[i]}\nAmplitude')

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{name}.png', dpi=130)
    plt.close(fig)

def apply_noises(x, snr_dB):
    '''
    Applies multiple types of noise to the input signal x and adjusts the total noise power 
    to match the target SNR.

    Parameters:
        x (numpy array): Input signal.
        snr_dB (float): Desired Signal-to-Noise Ratio in decibels.

    Returns:
        tuple: Noisy signal and total noise.
    '''
    # Weights
    weights = get_random_combination_weights()

    # Calculate the power of the input signal
    signal_power = np.mean(x ** 2)

    # Calculate the total noise power based on the target SNR
    total_noise_power = signal_power / (10**(snr_dB / 10))

    # Distribute the total noise power according to the weights
    P_individual_noises = [w * total_noise_power for w in weights]

    # Generate noises with their specific power
    pli = get_PLI_noise(x, P_individual_noises[0])
    bw = get_BW_noise(x, P_individual_noises[1])
    emg = get_EMG_noise(x, P_individual_noises[2])
    wgn = get_white_gaussian_noise(x, P_individual_noises[3])
    ema = get_EMA_noise(x, P_individual_noises[4])

    # Combine all noises
    total_noise = pli + bw + emg + wgn + ema
    noise_snr = calculate_snr(x,total_noise)
    #print("Target Noise SNR level : {} | Noise SNR level : {:.4f}".format(snr_dB,noise_snr))

    # Add the total noise to the signal
    x_noisy = x + total_noise


    return x_noisy

def calculate_snr(signal, noise):
    power_noise = np.mean(noise**2)
    
    power_signal = np.mean(signal**2)
    
    snr = 10 * np.log10(power_signal / power_noise)
    
    return snr





