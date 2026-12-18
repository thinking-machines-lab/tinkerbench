<CsoundSynthesizer>
<CsInstruments>
sr = 16000
ksmps = 32
nchnls = 1
0dbfs = 1

giwave ftgen 1, 0, 4096, 10, 1

instr 1
  ihz = p4
  ilev = p5
  kenv linen ilev, p3*0.224, p3, p3*0.334
  kglide expseg 1, p3, 0.667
  kcut expseg 600, p3, 2442
  kfreq = ihz*kglide
  asig foscili kenv, kfreq, 1, 0.5, 6.81, 1
  asig moogladder asig, kcut, 0.45
  out asig
endin

</CsInstruments>
<CsScore>
i 1 0.419 2.226 404.57 0.583
e
</CsScore>
</CsoundSynthesizer>
