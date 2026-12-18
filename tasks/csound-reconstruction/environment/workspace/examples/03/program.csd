<CsoundSynthesizer>
<CsInstruments>
sr = 16000
ksmps = 32
nchnls = 1
0dbfs = 1

giwave ftgen 1, 0, 4096, 10, 1

gasend init 0

instr 1
  ihz = p4
  ilev = p5
  kenv linen ilev, p3*0.204, p3, p3*0.139
  asig vco2 kenv, ihz, 10
  gasend = gasend + asig
endin

instr 9
acomb comb gasend, 2.49, 0.074
out gasend*0.56 + acomb*0.131
gasend = 0
endin

</CsInstruments>
<CsScore>
i 1 0.18 1.43 587.33 0.288
i 1 1.62 1.704 293.66 0.59
i 1 3.52 0.262 587.33 0.403
i 9 0 4
e
</CsScore>
</CsoundSynthesizer>
