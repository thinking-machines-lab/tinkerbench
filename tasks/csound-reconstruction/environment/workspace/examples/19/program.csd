<CsoundSynthesizer>
<CsInstruments>
sr=16000
ksmps=32
nchnls=1
0dbfs=1

giwave ftgen 1, 0, 4096, 10, 1
giharm ftgen 2, 0, 4096, 10, 1, 0.026, 0.139, 0.126, 0.065, 0.164, 0.089, 0.101, 0.055, 0.177

instr 1
	ihz = p4
	ilev = p5
	kenv expseg ilev, 2.405, 0.001*ilev
	ktrem poscil 0.171, 3.29, 1
	asig poscil kenv, ihz, 1
	asig = asig*(1-0.171+ktrem)
	out asig
endin

instr 2
	ihz = p4
	ilev = p5
	kenv linseg 0, p3*0.64, ilev, p3*0.36, 0
	ktrem poscil 0.201, 11.17, 1
	asig poscil kenv, ihz, 2
	asig = asig*(1-0.201+ktrem)
	out asig
endin

</CsInstruments>
<CsScore>
i 1 1.236 0.809 1235.62 0.396
i 2 1.205 1.023 405.97 0.416
e
</CsScore>
</CsoundSynthesizer>
