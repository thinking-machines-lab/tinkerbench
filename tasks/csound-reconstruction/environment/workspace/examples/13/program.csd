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
kenv linen ilev, p3*0.193, p3, p3*0.048
kcut expseg 566, p3, 6777
asig vco2 kenv, ihz, 0
asig moogladder asig, kcut, 0.72
gasend = gasend + asig
endin

instr 2
ihz = p4
ilev = p5
kenv linen ilev, p3*0.238, p3, p3*0.068
asig poscil kenv, ihz, 1
gasend = gasend + asig
endin

instr 7
kenv expseg 1, 0.107, 0.001
anz rand kenv*p5
anz butterhp anz, 3793
gasend = gasend + anz
endin

instr 8
kenv expseg 1, 0.169, 0.001
kpit expon p4, 0.091, 36
akick poscil kenv*p5, kpit, 1
gasend = gasend + akick
endin

instr 9
aL, aR freeverb gasend, gasend, 0.9, 0.41
out gasend*0.73 + aL*0.27
gasend = 0
endin

</CsInstruments>
<CsScore>
i 1 0.159 0.574 415.3 0.052
i 1 0.159 0.558 523.25 0.056
i 1 0.159 0.616 622.25 0.047
i 2 0.159 0.289 207.65 0.333
i 2 0.465 0.282 207.65 0.288
i 2 0.771 0.279 207.65 0.355
i 1 1.076 0.573 311.13 0.032
i 1 1.076 0.837 369.99 0.049
i 1 1.076 0.756 466.16 0.031
i 2 1.076 0.298 155.56 0.199
i 2 1.501 0.391 155.56 0.265
i 1 1.925 0.77 415.3 0.032
i 1 1.925 0.988 523.25 0.05
i 1 1.925 0.672 622.25 0.044
i 2 1.925 0.244 207.65 0.339
i 2 2.307 0.349 207.65 0.37
i 2 2.689 0.251 207.65 0.16
i 1 3.072 0.833 233.08 0.037
i 1 3.072 0.585 277.18 0.052
i 1 3.072 0.788 349.23 0.044
i 2 3.072 0.717 116.54 0.287
i 8 0.395 0.5 70 0.744
i 8 1.34 0.5 70 0.744
i 8 1.812 0.5 70 0.744
i 7 2.048 0.2 0 0.049
i 8 2.048 0.5 70 0.744
i 8 2.52 0.5 70 0.744
i 8 3.701 0.5 70 0.744
i 9 0 4
e
</CsScore>
</CsoundSynthesizer>
