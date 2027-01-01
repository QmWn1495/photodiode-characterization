# Calculations

## Feedback resistance
Iph = RP

Imax = 0.45 * 20 * 10^-6 = 9uA

Rf = 100kΩ

Vmax = Imax * Rf = 0.9V
(assume the ADC has 1.2V reference, so this is ok)

## Analog Transfer Function

The feedback impedance equation is:

Zf(s) = Rf || 1/(s * Cf)

Recall a||b =  HM(a,b)/2

so Zf(s) = (Rf)/(1+s * Rf * Cf)

Because of this, the cutoff frequency(fc) is:

fc = 1/(2pi * Rf * Cf)

Calculate for 5, 15, 40, and 120Hz:

| Cutoff | Resistance | Capacitance |
| --- | --- | --- |
| 5Hz | 100kΩ | 318.31nF |
| 10Hz | 100kΩ | 106.10nF |
| 40Hz | 100kΩ | 39.79nF |
| 120Hz | 100kΩ | 13.26nF |
