<CsoundSynthesizer>
<CsInstruments>
; arrangement of four chords with bass and reverb
sr=16000
ksmps=32
nchnls=1
0dbfs=1

giwave ftgen 1, 0, 4096, 10, 1

gasend init 0

instr 1
  ihz = p4
  ilev = p5
  kamp expseg ilev, 6.377, 0.001*ilev
  klfo poscil 0.0276, 4.1, 1
  kcps = ihz*(1+klfo)
  aosc foscili kamp, kcps, 1, 0.5, 1.96, 1
  aosc butterlp aosc, 3359
  gasend = gasend + aosc
endin

instr 2
  ihz = p4
  ilev = p5
  kamp linen ilev, p3*0.148, p3, p3*0.278
  aosc poscil kamp, ihz, 1
  gasend = gasend + aosc
endin

instr 9
arev nreverb gasend, 2.14, 0.75
out gasend*0.75 + arev*0.25
gasend = 0
endin

</CsInstruments>
<CsScore>
; score
i 1 0.658 0.603 196 0.098
i 1 0.658 0.551 261.63 0.11
i 1 0.658 0.4 349.23 0.137
i 2 0.658 0.198 98 0.18
i 2 1.019 0.194 98 0.165
i 1 1.38 0.796 233.08 0.119
i 1 1.38 0.751 311.13 0.138
i 1 1.38 0.816 392 0.11
i 2 1.38 0.267 116.54 0.246
i 2 1.788 0.362 116.54 0.232
i 1 2.197 0.204 155.56 0.126
i 1 2.197 0.281 196 0.112
i 2 2.197 0.202 77.78 0.372
i 1 2.492 0.525 196 0.103
i 1 2.492 0.664 261.63 0.123
i 1 2.492 0.482 349.23 0.106
i 2 2.492 0.525 98 0.297
i 9 0 4
e
</CsScore>
</CsoundSynthesizer>
