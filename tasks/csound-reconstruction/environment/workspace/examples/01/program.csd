<CsoundSynthesizer>
<CsInstruments>
; single FM tone, multi-stage envelope
sr = 16000
ksmps = 32
nchnls = 1
0dbfs = 1

giwave ftgen 1, 0, 4096, 10, 1

instr 7
    ihz = p4
    ilev = p5
    kamp linseg 0, p3*0.114, ilev, p3*0.785, ilev*0.43, p3*0.062, ilev*0.51, p3*0.04, 0
    aosc foscili kamp, ihz, 1, 7, 0.98, 1
    out aosc
endin

</CsInstruments>
<CsScore>
; score
i 7 0.067 0.942 230.56 0.399
e
</CsScore>
</CsoundSynthesizer>
