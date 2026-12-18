<CsoundSynthesizer>
<CsInstruments>
sr=16000
ksmps=32
nchnls=1
0dbfs=1

giwave ftgen 1, 0, 4096, 10, 1

gasend init 0

instr 1
    ihz = p4
    ilev = p5
    kenv expseg ilev, 11.909, 0.001*ilev
    asig vco2 kenv, ihz, 0
    gasend = gasend + asig
endin

instr 7
kenv expseg 1, 0.068, 0.001
anz rand kenv*p5
anz butterhp anz, 5229
gasend = gasend + anz
endin

instr 8
kenv expseg 1, 0.136, 0.001
kpit expon p4, 0.164, 56
akick poscil kenv*p5, kpit, 1
gasend = gasend + akick
endin

instr 9
adel delayr 1
atap deltap 0.319
delayw gasend + atap*0.32
out gasend*0.63 + atap*0.37
gasend = 0
endin

</CsInstruments>
<CsScore>
i 1 0.005 1.077 123.47 0.108
i 1 0.005 0.986 155.56 0.105
i 1 1.371 0.399 155.56 0.133
i 1 1.371 0.365 185 0.133
i 1 1.371 0.394 233.08 0.128
i 1 1.371 0.394 277.18 0.112
i 1 1.975 1.07 123.47 0.135
i 1 1.975 0.718 155.56 0.14
i 1 1.975 1.049 185 0.086
i 7 0.005 0.2 0 0.137
i 7 0.407 0.2 0 0.191
i 7 1.613 0.2 0 0.2
i 7 2.014 0.2 0 0.182
i 7 2.416 0.2 0 0.174
i 9 0 4
e
</CsScore>
</CsoundSynthesizer>
