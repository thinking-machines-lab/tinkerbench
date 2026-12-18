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
    kgain expseg ilev, 4.324, 0.001*ilev
    asnd buzz kgain, ihz, 12, 1
    asnd butterlp asnd, 3812
    gasend = gasend + asnd
endin

instr 2
    ihz = p4
    ilev = p5
    kgain linen ilev, p3*0.132, p3, p3*0.079
    ktrem poscil 0.147, 9.03, 1
    asnd buzz kgain, ihz, 11, 1
    asnd reson asnd, 657, 174, 1
    asnd = asnd*(1-0.147+ktrem)
    gasend = gasend + asnd
endin

instr 3
    ihz = p4
    ilev = p5
    kgain expseg ilev, 3.984, 0.001*ilev
    asnd vco2 kgain, ihz, 2, 0.2
    asnd reson asnd, 728, 33.4, 1
    asnd butterhp asnd, 1260
    gasend = gasend + asnd
endin

instr 4
    ihz = p4
    ilev = p5
    kgain linseg 0, p3*0.104, ilev, p3*0.07, ilev*0.33, p3*0.069, ilev*0.9, p3*0.757, 0
    asnd buzz kgain, ihz, 7, 1
    asnd butterlp asnd, 3978
    gasend = gasend + asnd
endin

instr 5
    ihz = p4
    ilev = p5
    kgain linseg 0, p3*0.166, ilev, p3*0.323, ilev*0.27, p3*0.405, ilev*0.78, p3*0.107, 0
    kglide expseg 1, p3, 2
    khz = ihz*kglide
    asnd pluck kgain, khz, 110, 0, 1
    gasend = gasend + asnd
endin

instr 9
arev nreverb gasend, 1.65, 0.7
out gasend*0.77 + arev*0.23
gasend = 0
endin

</CsInstruments>
<CsScore>
i 1 0.577 1.073 74.62 0.079
i 1 2.874 0.825 78.45 0.131
i 2 0.117 2.253 466.1 0.07
i 3 2.607 1.008 81.17 0.094
i 3 2.452 0.824 81.79 0.098
i 3 2.628 0.493 501.52 0.173
i 4 2.821 1.021 350.96 0.117
i 4 2.394 1.415 118.42 0.141
i 4 0.016 2.248 1291.53 0.155
i 5 2.986 0.629 106.62 0.185
i 5 0.232 0.712 417.56 0.117
i 5 2.028 0.486 490.56 0.183
i 9 0 4
e
</CsScore>
</CsoundSynthesizer>
