"""fkl_rows.py <record window> <rehearsal window> <official window>: the three FKL rows, start by start, against the record; clock and temperature during the timed blocks of each row"""
import csv,sys,re,datetime as D,statistics as st,bisect
rec,reh,off=sys.argv[1:4]
def clocks(root):
    c=[]
    for l in open(root+"/gpu_clocks.csv"):
        x=[y.strip() for y in l.split(",")]
        try: c.append((D.datetime.strptime(x[0],"%Y/%m/%d %H:%M:%S.%f").timestamp()*1e3,int(x[1].split()[0]),int(x[6].split()[0]),float(x[5].split()[0])))
        except Exception: pass
    return c
def load(root,run,c,prog="e16-fp8",f="e16_fp8.csv"):
    t=[y[0] for y in c]; o={}
    for r in csv.DictReader(l for l in open(f"{root}/timed/{prog}/run{run}/{f}") if not l.startswith("#")):
        if r["blocks"]=="0": continue
        a,b=bisect.bisect_left(t,float(r["t_start_ms"])),bisect.bisect_right(t,float(r["t_end_ms"])); s=c[a:b]
        o[(r["variant"],int(r["d"]),int(r["causal"]),int(r["seq"]))]=(float(r["time_ms_median"]),st.median(y[1] for y in s) if s else None,st.median(y[2] for y in s) if s else None,min((y[1] for y in s),default=None))
    return o
C={x:clocks(x) for x in(rec,reh,off)}
RE=[load(rec,i,C[rec]) for i in(1,2,3)]; RH=load(reh,1,C[reh]); OF=[load(off,i,C[off]) for i in range(1,6)]
keys=list(OF[0]); base={k:st.median(r[k][0] for r in RE) for k in keys}
V=("fkl_fp8","fkl_bf16","fkl_fp16")
def line(name,d):
    s=[]
    for v in V:
        x=[(d[k][0]/base[k]-1)*100 for k in keys if k[0]==v]; s.append("%+.2f (%+.2f..%+.2f)"%(st.median(x),min(x),max(x)))
    T=[d[k][2] for k in keys if d[k][2] is not None]; F=[d[k][1] for k in keys if d[k][1] is not None]
    first=min(keys,key=lambda k:0) 
    print(f"{name:12s} | "+" | ".join(s)+f" | {T[0]:.0f} | {min(T):.0f}..{max(T):.0f} | {st.median(F):.0f} ({min(F):.0f}..{max(F):.0f})")
print("start | fkl_fp8 % vs record, median (min..max of 20 points) | fkl_bf16 | fkl_fp16 | C at first row | C all rows | core MHz median (min..max of rows)")
for i,r in enumerate(RE): line(f"record {i+1}",r)
line("rehearsal",RH)
for i,r in enumerate(OF): line(f"official {i+1}",r)
print("\nfkl_fp8 by point: record ms | rehearsal %, starts 1-5 % | record C, rehearsal C, starts C | record MHz, rehearsal, starts")
for k in keys:
    if k[0]!="fkl_fp8": continue
    p=lambda d:"%+.1f"%((d[k][0]/base[k]-1)*100)
    print(f"d{k[1]}_c{k[2]}_s{k[3]:<5d} {base[k]:.4f} | {p(RH)} | "+" ".join(p(r) for r in OF)+" | "+"/".join("%.0f"%r[k][2] for r in RE)+f" | {RH[k][2]:.0f} | "+" ".join("%.0f"%r[k][2] for r in OF)+" | "+"/".join("%.0f"%r[k][1] for r in RE)+f" | {RH[k][1]:.0f} | "+" ".join("%.0f"%r[k][1] for r in OF))
