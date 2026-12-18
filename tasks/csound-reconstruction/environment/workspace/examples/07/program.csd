<CsoundSynthesizer>
<CsInstruments>
; three layered voices
sr=16000
ksmps=32
nchnls=1
0dbfs=1

giwave ftgen 1, 0, 4096, 10, 1

instr 1
  ihz = p4
  ilev = p5
  kamp linseg 0, p3*0.51, ilev, p3*0.49, 0
  aosc vco2 kamp, ihz, 10
  out aosc
endin

instr 2
  ihz = p4
  ilev = p5
  kamp linseg 0, p3*0.62, ilev, p3*0.38, 0
  aosc vco2 kamp, ihz, 12
  aosc reson aosc, 2055, 535.7, 1
  out aosc
endin

instr 3
  ihz = p4
  ilev = p5
  kamp expseg ilev, 4.674, 0.001*ilev
  kglide expseg 1, p3, 0.75
  kcps = ihz*kglide
  aosc poscil kamp, kcps, 1
  out aosc
endin

</CsInstruments>
<CsScore>
; score
i 1 0.637 2.529 175.13 0.128
i 2 0.277 2.221 289.51 0.126
i 3 0.252 3.732 340.3 0.322
e
</CsScore>
</CsoundSynthesizer>
