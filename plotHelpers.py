import numpy as np
import matplotlib.pyplot as plt
plt.style.use('ggplot')

def time_and_psd(array, labels, whatIsIt: str = 'Signal'):

    map_kin_to_units = {
        'Pitch': [r"$\theta$", "rad"],
        'Surge': [r"$x_0$", "m"],
        'Velocity': [r"$V$", "m/s"],
        'Pitch Angle': [r"\phi$", "rad"],
        'Signal': ["", ""]
    }

    nfft = 1024
    if not isinstance(array, list):
        array = [array]

    if not isinstance(labels, list):
        labels = [labels]

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].set_title(f"Time Series of {map_kin_to_units[whatIsIt][0]} ({map_kin_to_units[whatIsIt][1]})")
    ax[0].set_xlabel("Time (s)")
    ax[0].set_ylabel(f"{map_kin_to_units[whatIsIt][0]} ({map_kin_to_units[whatIsIt][1]})")
    for line, lab in zip(array, labels):
        ax[0].plot(line, label=lab, linewidth=1)
    ax[0].legend()


    ax[1].set_title(f"Power Spectral Density of {map_kin_to_units[whatIsIt][0]} ({map_kin_to_units[whatIsIt][1]})")
    ax[1].set_xlabel(f"Frequency (Hz)")
    ax[1].set_ylabel(rf"PSD of {map_kin_to_units[whatIsIt][0]} ({map_kin_to_units[whatIsIt][1]}$^2$/Hz)")
    for line, lab in zip(array, labels):
        ax[1].psd(line, NFFT=nfft, window=np.hanning(nfft), sides='onesided', noverlap=nfft//2, label=lab)
    ax[1].legend()
    ax[1].set_xscale('log')
    # ax[1].set_yscale('log')

    fig.tight_layout()
    plt.show()

# Test
# x1 = np.sin(np.linspace(0, 10, 500))
# x2 = np.cos(np.linspace(0, 10, 500))
# time_and_psd([x1, x2], ['sin', 'cos'], 'Pitch')
