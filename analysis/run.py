import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter, butter

fc = [5, 15, 40, 120]
rates = [50, 100, 200, 500]

fig, axs = plt.subplots(2,2, figsize=(10,8))
validate = []

for f in fc:
    x,y = np.loadtxt(f'data/spice_ac_{f}.txt', usecols=(0,1).T)

    y+=20
    measured = 10**np.interp(-3.0103, y[::-1], np.log10(x[::-1]))
    axs[0,0].semilogx(x, y, label=f'{f} Hz')

    t,v = np.loadtxt(f'data/spice_transient_{f}.txt', usecols=(0,1).T)
    measured_ts = t[(t>=0.1)*(v>=0.6705)][0] - 0.1
    expected_ts = -np.log(0.02)/(2*np.pi*f)
    validate.append([f, measured, measured_ts, expected_ts])
    axs[0,1].plot(t, v, label=f'{f} Hz')

np.savetxt('data/validate.txt', validate, delimiter=',', header="expected_fc,measured_fc,expected_ts,measured_ts",comments='')
