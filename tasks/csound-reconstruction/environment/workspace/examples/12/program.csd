<CsoundSynthesizer>
<CsInstruments>
; single FM tone with a static low-pass filter and a high-pass filter
sr=16000
ksmps=32
nchnls=1
0dbfs=1

giwave ftgen 1, 0, 4096, 10, 1

instr 1
    ihz = p4
    ilev = p5
    kgain linen ilev, p3*0.092, p3, p3*0.213
    asnd foscili kgain, ihz, 1, 7, 2.61, 1
    asnd butterlp asnd, 1768
    asnd butterhp asnd, 330
    out asnd
endin

</CsInstruments>
<CsScore>
; score
i 1 0.017 3.243 101.85 0.534
e
</CsScore>
</CsoundSynthesizer>
