import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter

fc = [5, 15, 40, 120]
rates = [50, 100, 200, 500]

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
validation = []

for f in fc:
    x, y = np.loadtxt(f"data/spice_ac{f}.txt",
                      usecols=(0, -1)).T
    y = y + 20
    measured = 10**np.interp(-3.0103, y[::-1],
                             np.log10(x[::-1]))
    ax[0,0].semilogx(x, y, label=f"{f} Hz")

    t, volts = np.loadtxt(f"data/spice_transient{f}.txt",
                      usecols=(0, -1)).T
    measured_ts = t[(t >= 0.1) & (volts >= 0.6705)][0] - 0.1
    expected_ts = -np.log(0.02)/(2*np.pi*f)
    validation.append([f, measured, expected_ts, measured_ts])
    print(f"Target: {f} Hz | Measured: {measured:.3f} Hz | Settling: {measured_ts*1000:.2f} ms")
    ax[0,1].plot(t, volts, label=f"{f} Hz")

np.savetxt("data/validation.csv", validation, delimiter=",",
    header="expected_fc,measured_fc,expected_ts,measured_ts",
    comments="")



fs = 4000
time = np.arange(0, 12, 1/fs)

p = np.select([time<2, time<4, time<6, time<9],
    [4, 15, 7, 10+3*np.sin(3*np.pi*time)], default=12)

def adc(v):
    return np.round(np.clip(v, 0, 1.2)*4095/1.2)*1.2/4095

def lowpass(v, f):
    a = np.exp(-2*np.pi*f/fs)
    return lfilter([1-a], [1, -a], v, zi=[a*v[0]])[0]

def sensor(p, rng):
    return 0.025 + 0.046575*(p+rng.normal(0,.5,np.shape(p)))

c = np.array([2, 5, 8, 12, 16, 19])
rng = np.random.default_rng(99)
cv = adc(sensor(np.tile(c, (1000,1)), rng)).mean(axis=0)
gain, offset = np.polyfit(c, cv, 1)



rows = []

for f in fc:
    for rate in rates:
        for seed in [11, 29, 73]:
            rng = np.random.default_rng(seed)
            v = sensor(p, rng) + .046575*.25*np.sin(120*np.pi*time)
            step = fs//rate
            filtered = lowpass(v, f)[::step]
            assert np.all((filtered >= 0) & (filtered <= 1.2))
            q = adc(filtered)
            est = (q-offset)/gain
            error = est-p[::step]
            rmse = np.sqrt(np.mean(error**2))
            noise = np.std(est[time[::step]>=10])
            rows.append([f, rate, seed, rmse, noise])

            if (f,rate,seed) == (40,200,11):
                ax[1,0].plot(time, p, label="truth")
                ax[1,0].plot(time[::step], est, label="Estimated")

rows = np.array(rows)
np.savetxt("data/sweep.csv", rows, delimiter=",",
           header="cutoff,rate,seed,rmse,noise", comments="")



x = np.linspace(0, 1.2, 10000)
assert np.max(abs(adc(x)-x)) <= 1.2/8190 + 1e-12

summary = rows.reshape(-1,3,5).mean(axis=1)[:,[0,1,3,4]]
np.savetxt("data/summary.csv", summary, delimiter=",",
           header="cutoff,rate,rmse,noise", comments="")

for rate in rates:
    s = summary[summary[:,1]==rate]
    ax[1,1].plot(s[:,0], s[:,2], "o-", label=f"{rate} SPS")

titles = ["Frequency response", "Step response",
          "Optical power estimation", "Bandwidth trade-off"]
labels = [("Frequency (Hz)", "Gain (dB)"),
          ("Time (s)", "Voltage (V)"),
          ("Time (s)", "Power (uW)"),
          ("Cutoff (Hz)", "RMSE (uW)")]

for a, title, (xl,yl) in zip(ax.flat,titles,labels):
    a.set(title=title, xlabel=xl, ylabel=yl)
    a.legend()
    a.grid(alpha=.25)

plt.tight_layout()
plt.savefig("figures/characterization.png", dpi=300)
print(summary)
plt.show()