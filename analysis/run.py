import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter, butter

fc = [5, 15, 40, 120]
rates = [50, 100, 200, 500]

fig, axs = plt.subplots(2,2, figsize=(10,8))
validate = []

for f in fc:
    x, y = np.loadtxt(f'data/spice_ac_{f}.txt', usecols=(0, 1)).T

    y+=20
    measured = 10**np.interp(-3.0103, y[::-1], np.log10(x[::-1]))
    axs[0,0].semilogx(x, y, label=f'{f} Hz')

    t, v = np.loadtxt(f'data/spice_transient_{f}.txt', usecols=(0, 1)).T    
    measured_ts = t[(t>=0.1)*(v>=0.6705)][0] - 0.1
    expected_ts = -np.log(0.02)/(2*np.pi*f)
    validate.append([f, measured, measured_ts, expected_ts])
    axs[0,1].plot(t, v, label=f'{f} Hz')

np.savetxt('data/validate.txt', validate, delimiter=',', header="expected_fc,measured_fc,expected_ts,measured_ts",comments='')




fs = 4000
time = np.arange(0, 12, 1/fs)

p = np.select([time<2, time<4, time<6, time<9], [4,15,7,10+3*np.sin(3*np.pi*time)], default=12)

def adc(v):
    return np.round(np.clip(v,0,1.2)*4095/1.2)*1.2/4095

def low_pass(v,f):
    a=np.exp(-2*np.pi*f/fs)
    return lfilter([1-a], [1,-a], v, zi=[a*v[0]])[0]

def sensor(p, rng):
    return 0.025 + 0.046575*(p+rng.normal(0,.5,np.shape(p)))

c = np.array([2, 5, 8, 12, 16, 19])
rng = np.random.default_rng(42)
cv = adc(sensor(np.tile(c, (1000,1)), rng)).mean(axis=0)
gain, offset = np.polyfit(c, cv, 1)



rows = []

for f in fc:
    for rate in rates:
        for seed in [7, 11, 13]:
            rng = np.random.default_rng(seed)
            v = sensor(p, rng) + 0.046575*.25*np.sin(120*np.pi*time)
            step = fs//rate
            filtered_stuff = low_pass(v,f)[::step]
            q = adc(filtered_stuff)
            est = (q-offset)/gain
            error = est-p[::step]
            rms_error = np.sqrt(np.mean(error**2))
            noisemaker = np.std(est[time[::step]>=10])
            rows.append([f, rate, seed, rms_error, noisemaker])

            if (f,rate,seed) == (40,200,11):
                axs[1,0].plot(time, p, label='truth')
                axs[1,0].plot(time[::step], est, label='estimate')

rows = np.array(rows)
np.savetxt("data/sweep.csv", rows, delimiter=",",
           header="cutoff,rate,seed,rmse,noise", comments="")



linspace = np.linspace(0, 1.2, 10000)
assert np.max(abs(adc(linspace)-linspace)) <= 1.2/8190 + 1e-12

summary = rows.reshape(-1,3,5).mean(axis=1)[:,[0,1,3,4]]
np.savetxt("data/summary.csv", summary, delimiter=",",
           header="cutoff,rate,rmse,noise", comments="")

for rate in rates:
    s = summary[summary[:,1]==rate]
    axs[1,1].plot(s[:,0], s[:,2], "o-", label=f"{rate} SPS")

titles = ["Frequency response", "Step response",
          "Optical power estimation", "Bandwidth trade-off"]
labels = [("Frequency (Hz)", "Gain (dB)"),
          ("Time (s)", "Voltage (V)"),
          ("Time (s)", "Power (uW)"),
          ("Cutoff (Hz)", "RMS Error (uW)")]

for axis, title, (xl,yl) in zip(axs.flat,titles,labels):
    axis.set(title=title, xlabel=xl, ylabel=yl)
    axis.legend()
    axis.grid(alpha=.25)

plt.tight_layout()
plt.savefig("figures/characterization.png", dpi=300)
print(summary)
plt.show()