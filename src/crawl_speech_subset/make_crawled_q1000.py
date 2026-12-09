"""크롤드 라디오 음성 → 품질선별 1000시간(`crawled_q1000_{train,val}_s3.jsonl`) 생성.

2026-09-19 다른 세션이 단계마다 인라인으로 실행해 만든 것을 **로직 무변경으로** 한 파일에
복원했다(2026-09-28). 원문 출처: ①② agentic-e2e-full-duplex
`models/gemma_duplex_tool/train_tts/outputs/audit_crawled_sel1000/screen_all.py`,
③ select_v3 · ④ make_v3 는 그 세션 대화 기록의 인라인 코드. 바꾼 것은 입출력 경로를 인자로
받게 한 것뿐이다. 재현 확인(2026-09-28): ①③④ 재실행 → meta.npz·maps.json·pick_v3.npy 일치,
train/val jsonl sha256 일치(`3ccad2d2…` / `582368c9…`). ② 는 기존 screen.npz 사용(미재실행).
소비처: agentic-e2e-full-duplex `models/gemma_duplex_tool/train_tts/configs/stage_{a,b}/*q1000*.json`.

단계:
  ① meta   — `crawled_train.jsonl` 전량의 길이·글자수·화자·채널 → 1차 후보
             (길이 1.5~15초 · 글자수>=8 · 발화속도 4.5~11.5 자/초)            → meta.npz, maps.json
  ② screen — 1차 후보 오디오 **실판독**: SNR(프레임 90%-10%) · peak · hf4(4kHz 초과
             에너지비 = 전화음 판별) · RMS                                      → screen.npz
             🚨 500만 건 판독이라 오래 걸린다(48프로세스).
  ③ select — SNR 25~50dB · peak<0.99 · hf4>=0.0005 · RMS<=-14dBFS 통과분을 SNR 높은 순으로,
             같은 전사 최대 2회 · 화자 상한(300→600초, 1000시간을 채우는 첫 값)     → pick_v3.npy
             SNR 상한 50dB: 디지털 무음이 섞인 광고·징글이 80dB 대로 올라온다(지표 허점).
  ④ make   — 화자 단위로 val ~1,000건 분리(seed 7, 화자 누수 assert) 후
             `crawled_train_s3.jsonl` 에서 해당 줄만 기록                       → *_s3.jsonl

사용:
  python src/crawl_speech_subset/make_crawled_q1000.py \\
      --manifest-dir <crawled_train.jsonl · crawled_train_s3.jsonl 이 있는 폴더> \\
      --work <중간산출 폴더> [--out <jsonl 출력 폴더, 기본 = manifest-dir>] [--steps meta,screen,select,make]
  기본 --steps 는 전부. 이미 meta/screen 이 있으면 `--steps select,make` 로 ③④만 돈다.
"""
import argparse, collections, hashlib, json, os
import numpy as np

D = None   # 원본 매니페스트 폴더(끝에 / 포함) — main 에서 --manifest-dir 로 채운다


def step_meta_screen(O, do_screen):
    import soundfile as sf
    from multiprocessing import Pool
    # ── ① 매니페스트 메타 (screen_all.py 원문) ──
    dur=[]; nch=[]; spk=[]; ch=[]; path=[]
    smap={}; cmap={}
    for l in open(D+"crawled_train.jsonl", encoding="utf-8"):
        d=json.loads(l)
        dur.append(d["duration"]); nch.append(len(d["transcript"]))
        spk.append(smap.setdefault(d["speaker_id"], len(smap)))
        p=d["audio_path"]; path.append(p)
        c=p.split("/dataset/")[-1].split("/")[0:2]
        ch.append(cmap.setdefault("/".join(c) if len(c)==2 else "?", len(cmap)))
    dur=np.array(dur,np.float32); nch=np.array(nch,np.int32)
    spk=np.array(spk,np.int32); ch=np.array(ch,np.int32)
    rate=nch/np.maximum(dur,1e-6)
    coarse=(dur>=1.5)&(dur<=15.0)&(nch>=8)&(rate>=4.5)&(rate<=11.5)
    idx=np.flatnonzero(coarse)
    np.savez(O+"/meta.npz", dur=dur, nch=nch, spk=spk, ch=ch, coarse=coarse)
    json.dump({"spk":list(smap),"ch":list(cmap)}, open(O+"/maps.json","w"))
    print(f"전량 {len(dur):,} · 1차 후보 {len(idx):,} ({dur[idx].sum()/3600:,.0f}h)", flush=True)
    if not do_screen:
        return

    # ── ② 오디오 실판독 (screen_all.py 원문) ──
    _W = np.hanning(1024)
    global _one
    def _one(i):
        try: x,sr = sf.read(path[i], dtype="float32")
        except Exception: return (i,-1.,1.,1.,0.,0.)
        if x.ndim>1: x=x.mean(1)
        n=int(0.025*sr); nf=len(x)//n
        if nf<8: return (i,-1.,1.,1.,0.,0.)
        e=np.sqrt((x[:nf*n].reshape(nf,n)**2).mean(1)+1e-12); db=20*np.log10(e)
        snr=float(np.percentile(db,90)-np.percentile(db,10))
        S=[]
        for k in range(0, max(1,len(x)-1024), 1024*4):
            s=x[k:k+1024]
            if len(s)<1024: break
            S.append(np.abs(np.fft.rfft(s*_W))**2)
        if not S: return (i,-1.,1.,1.,0.,0.)
        P=np.mean(S,0); f=np.linspace(0,sr/2,len(P))
        hf4=float(P[f>4000].sum()/max(P.sum(),1e-12))
        return (i, snr, float(np.abs(x).max()), hf4,
                float(np.mean(np.abs(x)>0.99)),
                float(20*np.log10(np.sqrt((x**2).mean())+1e-12)))

    out=[]
    with Pool(48) as p:
        for k,r in enumerate(p.imap_unordered(_one, idx.tolist(), chunksize=256)):
            out.append(r)
            if (k+1)%500000==0: print(f"  {k+1:,}/{len(idx):,}", flush=True)
    out.sort(); a=np.array(out)
    np.savez(O+"/screen.npz", idx=a[:,0].astype(np.int64), snr=a[:,1].astype(np.float32),
             peak=a[:,2].astype(np.float32), hf4=a[:,3].astype(np.float32),
             clip=a[:,4].astype(np.float32), rms=a[:,5].astype(np.float32))
    snr,peak,hf4,clip,rms = a[:,1],a[:,2],a[:,3],a[:,4],a[:,5]
    ok = snr>=0
    print(f"\n판독 실패 {int((~ok).sum()):,}", flush=True)
    for k,lab in (("snr","SNR(dB)"),("hf4","4kHz초과 에너지비"),("rms","RMS(dBFS)")):
        v={"snr":snr,"hf4":hf4,"rms":rms}[k][ok]
        print(f"  {lab:<18} " + " ".join(f"{p}%={np.percentile(v,p):.3f}" for p in (5,10,25,50,75,90)))
    print(f"  클리핑(peak>=0.99) {100*np.mean(peak[ok]>=0.99):.1f}%")


def step_select(O):
    # ── ③ select_v3 (대화 기록 원문) ──
    m=np.load(O+"/meta.npz"); s=np.load(O+"/screen.npz")
    dur, spk, ch = m["dur"], m["spk"], m["ch"]
    i, snr, peak, hf4, rms = s["idx"], s["snr"], s["peak"], s["hf4"], s["rms"]
    hard = (snr>=25.0)&(snr<=50.0)&(peak<0.99)&(hf4>=0.0005)&(rms<=-14.0)
    cand = i[hard]
    print(f"하드+SNR구간 통과 {len(cand):,}건 {dur[cand].sum()/3600:,.0f}시간", flush=True)
    want=set(cand.tolist()); h={}
    for n,l in enumerate(open(D+"crawled_train.jsonl", encoding="utf-8")):
        if n in want:
            t=json.loads(l)["transcript"].strip()
            h[n]=hashlib.blake2b(t.encode(), digest_size=8).digest()
    print(f"전사 해시 {len(h):,} · 고유 {len(set(h.values())):,}", flush=True)
    csnr = snr[hard]
    order = np.argsort(-csnr)
    MAXDUP, TARGET = 2, 1000*3600
    for CAP in (300., 360., 420., 480., 600.):
        acc=np.zeros(spk.max()+1); seen=collections.Counter(); tot=0.0; pick=[]
        for j in order:
            g=int(cand[j])
            if acc[spk[g]]+dur[g] > CAP: continue
            k=h.get(g)
            if k is None or seen[k] >= MAXDUP: continue
            acc[spk[g]]+=dur[g]; seen[k]+=1; tot+=dur[g]; pick.append(g)
            if tot>=TARGET: break
        print(f"  화자상한 {CAP/60:.0f}분 → {len(pick):,}건 {tot/3600:.1f}h 화자 {len(np.unique(spk[pick])):,}", flush=True)
        if tot>=TARGET:
            np.save(O+"/pick_v3.npy", np.array(pick)); print(f"  ★ 채택: 상한 {CAP/60:.0f}분", flush=True)
            return
    raise SystemExit("1000시간을 채우는 화자 상한이 없다")


def step_make(O, OUTD):
    # ── ④ make_v3 (대화 기록 원문) ──
    rng=np.random.default_rng(7)
    m=np.load(O+"/meta.npz"); dur, spk = m["dur"], m["spk"]
    pick=np.load(O+"/pick_v3.npy")
    spks=np.unique(spk[pick]); rng.shuffle(spks)
    val_spk=set(); n=0
    for sp in spks:
        c=int((spk[pick]==sp).sum())
        if n+c > 1200: continue
        val_spk.add(int(sp)); n+=c
        if n>=1000: break
    isv=np.array([spk[g] in val_spk for g in pick])
    tr, va = pick[~isv], pick[isv]
    print(f"train {len(tr):,} {dur[tr].sum()/3600:.1f}h 화자 {len(np.unique(spk[tr])):,}", flush=True)
    print(f"val   {len(va):,} {dur[va].sum()/3600:.2f}h 화자 {len(val_spk)}", flush=True)
    assert not (set(np.unique(spk[tr]).tolist()) & val_spk), "화자 누수"
    for name, sel in (("crawled_q1000_train", tr), ("crawled_q1000_val", va)):
        want={int(x) for x in sel}
        out=open(os.path.join(OUTD, name+"_s3.jsonl"),"w",encoding="utf-8"); k=0
        for i,l in enumerate(open(D+"crawled_train_s3.jsonl", encoding="utf-8")):
            if i in want: out.write(l); k+=1
        out.close(); print(f"[write] {name}_s3.jsonl {k:,}줄", flush=True)
    print("완료", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="중간산출(meta.npz·screen.npz·pick_v3.npy) 폴더")
    ap.add_argument("--manifest-dir", required=True,
                    help="crawled_train.jsonl · crawled_train_s3.jsonl 이 있는 폴더 (agentic-e2e: core/tts_shared/data)")
    ap.add_argument("--out", default=None, help="jsonl 출력 폴더 (기본 = --manifest-dir)")
    ap.add_argument("--steps", default="meta,screen,select,make")
    a = ap.parse_args()
    D = os.path.join(a.manifest_dir, "")
    a.out = a.out or D
    st = set(a.steps.split(","))
    os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if "meta" in st or "screen" in st:
        step_meta_screen(a.work, "screen" in st)
    if "select" in st: step_select(a.work)
    if "make" in st: step_make(a.work, a.out)
