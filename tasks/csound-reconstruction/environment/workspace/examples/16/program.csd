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
	kenv linseg 0, p3*0.179, ilev, p3*0.325, ilev*0.41, p3*0.121, ilev*0.85, p3*0.375, 0
	kcut expseg 6334, p3, 668
	asig vco2 kenv, ihz, 10
	asig moogladder asig, kcut, 0.55
	gasend = gasend + asig
endin

instr 2
	ihz = p4
	ilev = p5
	kenv linseg 0, p3*0.293, ilev, p3*0.281, ilev*0.19, p3*0.242, ilev*0.98, p3*0.184, 0
	kcut expseg 2985, p3, 333
	ktrem poscil 0.235, 7.44, 1
	asig pluck kenv, ihz, 220, 0, 1
	asig moogladder asig, kcut, 0.53
	asig = asig*(1-0.235+ktrem)
	gasend = gasend + asig
endin

instr 3
	ihz = p4
	ilev = p5
	kenv madsr 0.141, 0.196, 0.58, 0.553
	kenv = kenv*ilev
	kglide expseg 1, p3, 0.5
	kfreq = ihz*kglide
	asig poscil kenv, kfreq, 1
	asig butterhp asig, 1666
	gasend = gasend + asig
endin

instr 4
	ihz = p4
	ilev = p5
	kenv linseg 0, p3*0.66, ilev, p3*0.34, 0
	asig vco2 kenv, ihz, 2, 0.1
	gasend = gasend + asig
endin

instr 8
	kenv madsr 0.054, 0.118, 0.31, 0.389
	kenv = kenv*p5
	asig rand kenv
	asig butterbp asig, p4, p4*0.23
	gasend = gasend + asig
endin

instr 9
adel delayr 1
atap deltap 0.39
delayw gasend + atap*0.33
out gasend*0.61 + atap*0.39
gasend = 0
endin

</CsInstruments>
<CsScore>
i 1 0.883 0.644 530.55 0.112
i 2 2.413 0.664 766.66 0.216
i 2 2.233 1.142 159.01 0.103
i 2 2.818 1.087 312.27 0.184
i 3 1.882 1.236 150.36 0.144
i 4 1.666 1.37 134.96 0.117
i 4 1.363 0.503 100.63 0.204
i 4 2.889 0.526 57.11 0.077
i 8 1.595 0.305 1890.61 0.119
i 9 0 4
e
</CsScore>
</CsoundSynthesizer>
