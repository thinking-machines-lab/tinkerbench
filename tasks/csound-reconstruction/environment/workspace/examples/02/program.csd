<CsoundSynthesizer>
<CsInstruments>
; arrangement of three chords with bass and reverb
sr = 16000
ksmps = 32
nchnls = 1
0dbfs = 1

giwave ftgen 1, 0, 4096, 10, 1

gasend init 0

instr 1
ihz = p4
ilev = p5
kamp linen ilev, p3*0.146, p3, p3*0.188
kcut expseg 5939, p3, 368
ktrem poscil 0.151, 12, 1
aosc buzz kamp, ihz, 22, 1
aosc moogladder aosc, kcut, 0.43
aosc = aosc*(1-0.151+ktrem)
gasend = gasend + aosc
endin

instr 2
ihz = p4
ilev = p5
kamp linen ilev, p3*0.185, p3, p3*0.385
aosc poscil kamp, ihz, 1
gasend = gasend + aosc
endin

instr 9
aL, aR reverbsc gasend, gasend, 0.62, 11579
out gasend*0.59 + aL*0.41
gasend = 0
endin

</CsInstruments>
<CsScore>
; score
i 1 0.155 0.611 110 0.176
i 1 0.155 0.769 138.59 0.147
i 1 0.155 0.436 164.81 0.122
i 1 0.155 0.461 207.65 0.157
i 2 0.155 0.243 55 0.25
i 2 0.563 0.34 55 0.173
i 1 0.97 0.499 146.83 0.125
i 1 0.97 0.398 185 0.11
i 2 0.97 0.592 73.42 0.218
i 1 1.648 0.618 138.59 0.13
i 1 1.648 0.925 164.81 0.175
i 1 1.648 0.573 207.65 0.154
i 2 1.648 0.609 69.3 0.268
i 9 0 4
e
</CsScore>
</CsoundSynthesizer>
