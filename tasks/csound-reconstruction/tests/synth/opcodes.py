"""Every opcode name of Csound 6.18.1 with its plugins: the first column of `csound -z1`, 1444
names. The installed Csound has 1211 of them; the lint refuses the others too.

Some opcode names fit the pattern of a variable (`active`, `ftlen`, `in`), so the lint needs the
full list: a name in this list that the subset does not allow is never a variable.
"""

KNOWN = frozenset(
    """
ATSadd ATSaddnz ATSbufread ATScross ATSinfo ATSinterpread ATSpartialtap ATSread ATSreadnz
ATSsinnoi FLbox FLbutBank FLbutton FLcloseButton FLcolor FLcolor2 FLcount FLexecButton FLgetsnap
FLgroup FLgroupEnd FLgroup_end FLhide FLhvsBox FLhvsBoxSetValue FLjoy FLkeyIn FLknob FLlabel
FLloadsnap FLmouse FLpack FLpackEnd FLpack_end FLpanel FLpanelEnd FLpanel_end FLprintk FLprintk2
FLroller FLrun FLsavesnap FLscroll FLscrollEnd FLscroll_end FLsetAlign FLsetBox FLsetColor
FLsetColor2 FLsetFont FLsetPosition FLsetSize FLsetSnapGroup FLsetText FLsetTextColor
FLsetTextSize FLsetTextType FLsetVal FLsetVal_i FLsetVali FLsetsnap FLshow FLslidBnk FLslidBnk2
FLslidBnk2Set FLslidBnk2Setk FLslidBnkGetHandle FLslidBnkSet FLslidBnkSetk FLslider FLtabs
FLtabsEnd FLtabs_end FLtext FLupdate FLvalue FLvkeybd FLvslidBnk FLvslidBnk2 FLxyin JackoAudioIn
JackoAudioInConnect JackoAudioOut JackoAudioOutConnect JackoFreewheel JackoInfo JackoInit
JackoMidiInConnect JackoMidiOut JackoMidiOutConnect JackoNoteOut JackoOn JackoTransport K35_hpf
K35_lpf MixerClear MixerGetLevel MixerReceive MixerSend MixerSetLevel MixerSetLevel_i OSCbundle
OSCcount OSCinit OSCinitM OSClisten OSCraw OSCsend OSCsend_lo S STKBandedWG STKBeeThree
STKBlowBotl STKBlowHole STKBowed STKBrass STKClarinet STKDrummer STKFMVoices STKFlute
STKHevyMetl STKMandolin STKModalBar STKMoog STKPercFlut STKPlucked STKResonate STKRhodey
STKSaxofony STKShakers STKSimple STKSitar STKStifKarp STKTubeBell STKVoicForm STKWhistle
STKWurley a abs active adsr adsyn adsynt adsynt2 aftouch allpole alpass alwayson ampdb ampdbfs
ampmidi ampmidicurve ampmidid apoleparams arduinoRead arduinoReadF arduinoStart arduinoStop
areson aresonk atone atonek atonex autocorr babo balance balance2 bamboo barmodel bbcutm bbcuts
betarand bexprnd bformdec1 bformdec2 bformenc1 binit biquad biquada birnd bob bpf bpfcos bqrez
butbp butbr buthp butlp butterbp butterbr butterhp butterlp button buzz c2r cabasa cauchy
cauchyi cbrt ceil cell cent centroid ceps cepsinv cggoto chanctrl changed changed2 chani chano
chebyshevpoly checkbox chn_S chn_a chn_k chnclear chnexport chnget chngeta chngeti chngetk
chngetks chngets chnmix chnparams chnset chnseta chnseti chnsetk chnsetks chnsets chuap cigoto
cingoto ckgoto clear clfilt clip clockoff clockon cmp cmplxprod cngoto cnkgoto cntCreate
cntCycles cntDelete cntDelete_i cntRead cntReset cntState comb combinv compilecsd compileorc
compilestr compress compress2 connect control convle convolve copya2ftab copyf2array cos cosh
cosinv cosseg cossegb cossegr count count_i cps2pch cpsmidi cpsmidib cpsmidinn cpsoct cpspch
cpstmid cpstun cpstuni cpsxpch cpumeter cpuprc cross2 crossfm crossfmi crossfmpm crossfmpmi
crosspm crosspmi crunch ctlchn ctrl14 ctrl21 ctrl7 ctrlinit ctrlpreset ctrlprint
ctrlprintpresets ctrlsave ctrlselect cuserrnd dam date dates db dbamp dbfsamp dcblock dcblock2
dconv dct dctinv deinterleave delay delay1 delayk delayr delayw deltap deltap3 deltapi deltapn
deltapx deltapxw denorm diff diode_ladder directory diskgrain diskin diskin2 dispfft display
distort distort1 divz doppler dot downsamp dripwater dssiactivate dssiaudio dssictls dssiinit
dssilist dumpk dumpk2 dumpk3 dumpk4 duserrnd dust dust2 elapsedcycles elapsedtime endin endop
envlpx envlpxr ephasor eqfil evalstr event event_i eventcycles eventtime exciter exitnow exp
expcurve expon exprand exprandi expseg expsega expsegb expsegba expsegr fareylen fareyleni
faustaudio faustcompile faustctl faustdsp faustgen faustplay fft fftinv ficlose filebit filelen
filenchnls filepeak filescal filesr filevalid fillarray filter2 fin fini fink fiopen flanger
flashtxt flooper flooper2 floor fluidAllOut fluidCCi fluidCCk fluidControl fluidEngine fluidInfo
fluidLoad fluidNote fluidOut fluidProgramSelect fluidSetInterpMethod fmanal fmax fmb3 fmbell
fmin fmmetal fmod fmpercfl fmrhode fmvoice fmwurlie fof fof2 fofilter fog fold follow follow2
foscil foscili fout fouti foutir foutk fprintks fprints frac fractalnoise framebuffer freeverb
ftaudio ftchnls ftconv ftcps ftexists ftfree ftgen ftgenonce ftgentmp ftlen ftload ftloadk
ftlptim ftmorf ftom ftprint ftresize ftresizei ftsamplebank ftsave ftsavek ftset ftslice
ftslicei ftsr gain gainslider gauss gaussi gausstrig gbuzz genarray genarray_i gendy gendyc
gendyx getcfg getcol getftargs getrow getseed gogobel goto grain grain2 grain3 granule gtadsr
gtf guiro harmon harmon2 harmon3 harmon4 hdf5read hdf5write hilbert hilbert2 hrtfearly hrtfmove
hrtfmove2 hrtfreverb hrtfstat hsboscil hvs1 hvs2 hvs3 hypot i igoto ihold imagecreate imagefree
imagegetpixel imageload imagesave imagesetpixel imagesize in in32 inch inh init initc14 initc21
initc7 inleta inletf inletk inletkid inletv ino inq inrg ins insglobal insremot instr int integ
interleave interp invalue inx inz jacktransport jitter jitter2 joystick jspline k kgoto lag
lagud lastcycle lenarray lfo lfsr limit limit1 lincos line linen linenr lineto link_beat_force
link_beat_get link_beat_request link_create link_enable link_is_enabled link_metro link_peers
link_tempo_get link_tempo_set linlin linrand linseg linsegb linsegr liveconv locsend locsig log
log10 log2 logbtwo logcurve loop_ge loop_gt loop_le loop_lt loopseg loopsegp looptseg loopxseg
lorenz loscil loscil3 loscil3phs loscilphs loscilx lowpass2 lowres lowresx lpcanal lpcfilter
lpf18 lpform lpfreson lphasor lpinterp lposcil lposcil3 lposcila lposcilsa lposcilsa2 lpread
lpreson lpshold lpsholdp lpslot lufs mac maca madsr mags mandel mandol maparray maparray_i
marimba massign max max_k maxabs maxabsaccum maxaccum maxalloc maxarray mclock mdelay median
mediank metro metro2 metrobpm mfb midglobal midiarp midic14 midic21 midic7 midichannelaftertouch
midichn midicontrolchange midictrl mididefault midifilestatus midiin midinoteoff midinoteoncps
midinoteonkey midinoteonoct midinoteonpch midion midion2 midiout midiout_i midipgm midipitchbend
midipolyaftertouch midiprogramchange miditempo midremot min minabs minabsaccum minaccum minarray
mincer mirror mode modmatrix monitor moog moogladder moogladder2 moogvcf moogvcf2 moscil
mp3bitrate mp3in mp3len mp3nchnls mp3out mp3scal mp3sr mpulse mrtmsg ms2st mtof mton multitap
mute mvchpf mvclpf1 mvclpf2 mvclpf3 mvclpf4 mvmfilter mxadsr nchnls_hw nestedap nlalp nlfilt
nlfilt2 noise noteoff noteon noteondur noteondur2 notnum nreverb nrpn nsamp nstance nstrnum
nstrstr ntof ntom ntrpol nxtpow2 octave octcps octmidi octmidib octmidinn octpch olabuffer
opcode oscbnk oscil oscil1 oscil1i oscil3 oscili oscilikt osciliktp oscilikts osciln oscils
oscilx out out32 outall outc outch outh outiat outic outic14 outipat outipb outipc outkat outkc
outkc14 outkpat outkpb outkpc outleta outletf outletk outletkid outletv outo outq outq1 outq2
outq3 outq4 outrg outs outs1 outs2 outvalue outx outz p pan pan2 pareq part2txt partials
partikkel partikkelget partikkelset partikkelsync passign paulstretch pcauchy pchbend pchmidi
pchmidib pchmidinn pchoct pchtom pconvolve pcount pdclip pdhalf pdhalfy peak pgmassign pgmchn
phaser1 phaser2 phasor phasorbnk phs pindex pinker pinkish pitch pitchac pitchamdf planet
platerev plltrack pluck poisson pol2rect polyaft polynomial port portk poscil poscil3 pow
powershape powoftwo pows prealloc prepiano print print_type printarray printf printf_i printk
printk2 printks printks2 println prints printsk product pset ptablew ptrack puts pvadd pvbufread
pvcross pvinterp pvoc pvread pvs2array pvs2tab pvsadsyn pvsanal pvsarp pvsbandp pvsbandr
pvsbandwidth pvsbin pvsblur pvsbuffer pvsbufread pvsbufread2 pvscale pvscent pvsceps pvscfs
pvscross pvsdemix pvsdiskin pvsdisp pvsenvftw pvsfilter pvsfread pvsfreeze pvsfromarray pvsftr
pvsftw pvsfwrite pvsgain pvsgendy pvshift pvsifd pvsin pvsinfo pvsinit pvslock pvslpc pvsmaska
pvsmix pvsmooth pvsmorph pvsosc pvsout pvspitch pvstanal pvstencil pvstrace pvsvoc pvswarp
pvsynth pwd pyassign pyassigni pyassignt pycall pycall1 pycall1i pycall1t pycall2 pycall2i
pycall2t pycall3 pycall3i pycall3t pycall4 pycall4i pycall4t pycall5 pycall5i pycall5t pycall6
pycall6i pycall6t pycall7 pycall7i pycall7t pycall8 pycall8i pycall8t pycalli pycalln pycallni
pycallt pyeval pyevali pyevalt pyexec pyexeci pyexect pyinit pylassign pylassigni pylassignt
pylcall pylcall1 pylcall1i pylcall1t pylcall2 pylcall2i pylcall2t pylcall3 pylcall3i pylcall3t
pylcall4 pylcall4i pylcall4t pylcall5 pylcall5i pylcall5t pylcall6 pylcall6i pylcall6t pylcall7
pylcall7i pylcall7t pylcall8 pylcall8i pylcall8t pylcalli pylcalln pylcallni pylcallt pyleval
pylevali pylevalt pylexec pylexeci pylexect pylrun pylruni pylrunt pyrun pyruni pyrunt qinf qnan
r2c rand randc randh randi random randomh randomi rbjeq readclock readf readfi readk readk2
readk3 readk4 readks readscore readscratch rect2pol reinit release remoteport remove repluck
reshapearray reson resonbnk resonk resonr resonx resonxk resony resonz resyn return reverb
reverb2 reverbsc rewindscore rezzy rfft rifft rigoto rireturn rms rnd rnd31 rndseed round
rspline rtclock s16b14 s32b14 samphold sandpaper sc_lag sc_lagud sc_phasor sc_trig scale scale2
scalearray scanhammer scantable schedkwhen schedkwhennamed schedule schedulek schedwhen
scoreline scoreline_i seed sekere select semitone sense sensekey seqtime seqtime2 sequ sequstate
serialBegin serialEnd serialFlush serialPrint serialRead serialWrite serialWrite_i setcol
setctrl setksmps setrow setscorepos sfilist sfinstr sfinstr3 sfinstr3m sfinstrm sfload sflooper
sfpassign sfplay sfplay3 sfplay3m sfplaym sfplist sfpreset shaker shiftin shiftout signum sin
sinh sininv sinsyn skf sleighbells slicearray slicearray_i slider16 slider16f slider16table
slider16tablef slider32 slider32f slider32table slider32tablef slider64 slider64f slider64table
slider64tablef slider8 slider8f slider8table slider8tablef sliderKawai sndloop sndwarp sndwarpst
sockrecv sockrecvs socksend socksends sorta sortd soundin space spat3d spat3di spat3dt spdist
spf splitrig sprintf sprintfk spsend sqrt squinewave st2ms statevar sterrain stix strcat strcatk
strchar strchark strcmp strcmpk strcpy strcpyk strecv streson strget strindex strindexk
string2array strlen strlenk strlower strlowerk strrindex strrindexk strset strstrip strsub
strsubk strtod strtodk strtol strtolk strupper strupperk stsend subinstr subinstrinit sum
sumarray svfilter svn syncgrain syncloop syncphasor system system_i systime tab tab2array
tab2pvs tab_i tabifd table table3 table3kt tablecopy tablefilter tablefilteri tablegpw tablei
tableicopy tableigpw tableikt tableimix tablekt tablemix tableng tablera tableseg tableshuffle
tableshufflei tablew tablewa tablewkt tablexkt tablexseg tabmorph tabmorpha tabmorphak tabmorphi
tabplay tabrec tabsum tabw tabw_i tambourine tan tanh taninv taninv2 tbvcf tempest tempo
temposcal tempoval tigoto timedseq timeinstk timeinsts timek times timout tival tlineto tone
tonek tonex tradsyn trandom transeg transegb transegr trcross trfilter trhighest trigExpseg
trigLinseg trigexpseg trigger trighold triglinseg trigphasor trigseq trim trim_i trirand
trlowest trmix trscale trshift trsplit turnoff turnoff2 turnoff2_i turnoff3 turnon tvconv
unirand unwrap upsamp urandom urd vactrol vadd vadd_i vaddv vaddv_i vaget valpass vaset vbap
vbapg vbapgmove vbaplsinit vbapmove vbapz vbapzmove vcella vclpf vco vco2 vco2ft vco2ift
vco2init vcomb vcopy vcopy_i vdel_k vdelay vdelay3 vdelayk vdelayx vdelayxq vdelayxs vdelayxw
vdelayxwq vdelayxws vdivv vdivv_i vecdelay veloc vexp vexp_i vexpseg vexpv vexpv_i vibes vibr
vibrato vincr vlimit vlinseg vlowres vmap vmirror vmult vmult_i vmultv vmultv_i voice vosim
vphaseseg vport vpow vpow_i vpowv vpowv_i vps vpvoc vrandh vrandi vsubv vsubv_i vtaba vtabi
vtabk vtable1k vtablea vtablei vtablek vtablewa vtablewi vtablewk vtabwa vtabwi vtabwk vwrap
waveset websocket weibull wgbow wgbowedbar wgbrass wgclar wgflute wgpluck wgpluck2 wguide1
wguide2 window wrap writescratch wterrain wterrain2 xadsr xin xout xtratim xyscale zacl zakinit
zamod zar zarg zaw zawm zdf_1pole zdf_1pole_mode zdf_2pole zdf_2pole_mode zdf_ladder zfilter2
zir ziw ziwm zkcl zkmod zkr zkw zkwm
""".split()
)
