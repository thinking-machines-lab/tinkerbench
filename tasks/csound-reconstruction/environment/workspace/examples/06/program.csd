<CsoundSynthesizer>
<CsInstruments>
; single plucked tone, swell envelope
sr=16000
ksmps=32
nchnls=1
0dbfs=1

giwave ftgen 1, 0, 4096, 10, 1

instr 20
  ihz = p4
  ilev = p5
  kamp linseg 0, p3*0.34, ilev, p3*0.66, 0
  aosc pluck kamp, ihz, 440, 0, 1
  out aosc
endin

</CsInstruments>
<CsScore>
; score
i 20 0.136 2.758 287.16 0.637
e
</CsScore>
</CsoundSynthesizer>
