"""Verify external source identities and build the fixed waveform views."""
import hashlib
import io
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import wfdb
from scipy import io as sio, signal
from study import HERE,ROOT,LEADS,physical,code_input,low_input,save_json,sha


def make_views(raw,fs):
    return low_input(raw,fs),code_input(raw,fs)


def ludb():
    with zipfile.ZipFile(HERE/"assets/ludb-1.0.1.zip") as z:
        prefix=next(n for n in z.namelist() if n.endswith("/RECORDS")).rsplit("/",1)[0]+"/"
        sums=dict((n.strip().lstrip("*"),h) for h,n in (line.split(maxsplit=1) for line in z.read(prefix+"SHA256SUMS.txt").decode().splitlines()))
        def get(name):
            dat=z.read(prefix+name)
            assert hashlib.sha256(dat).hexdigest()==sums[name],name
            return dat
        official=pd.read_csv(io.BytesIO(get("ludb.csv")),usecols=["ID","Age"]).set_index("ID")
        files=get("RECORDS").decode().splitlines()
        folder=HERE/"assets/ludb"
        folder.mkdir(exist_ok=True)
        rows=[]
        for stem in files:
            assert re.fullmatch(r"data/[0-9]+",stem)
            rid=int(stem.split("/")[-1])
            header=get(stem+".hea")
            s=re.search(r"^#\s*<age>:\s*([^\r\n]*)",header.decode(),re.M|re.I)
            age=pd.to_numeric(s.group(1).strip(),errors="coerce") if s else np.nan
            age_text=str(official.at[rid,"Age"]).strip()
            if age_text==">89":
                assert age>=90
                continue
            table_age=pd.to_numeric(age_text,errors="coerce")
            assert (pd.isna(age) and pd.isna(table_age)) or age==table_age,(rid,age,table_age)
            if not 18<=age<=89:
                continue
            (folder/f"{rid}.hea").write_bytes(header)
            (folder/f"{rid}.dat").write_bytes(get(stem+".dat"))
            rows.append((rid,age))
    frame=pd.DataFrame(rows,columns=["record_id","age"])
    def read(i):
        x,m=wfdb.rdsamp(str(folder/str(int(frame.record_id.iat[i]))))
        return make_views(physical(x,m["sig_name"],m["units"]),int(m["fs"]))
    return frame,len(files),read,None


def chapman():
    folder=ROOT/"WFDB_ChapmanShaoxing"
    files=sorted(folder.glob("*.hea"))
    rows=[]
    for header in files:
        lines=header.read_text(encoding="utf-8").splitlines()
        age=pd.to_numeric(next((s.split(":",1)[1].strip() for s in lines if s.startswith("#Age:")),""),errors="coerce")
        if not 18<=age<=89:
            continue
        a=lines[0].split()
        assert (int(a[1]),float(a[2]),int(a[3]))==(12,500,5000)
        leads=[s.split() for s in lines[1:13]]
        assert [s[-1].upper() for s in leads]==LEADS
        assert all(s[2]=="1000/mV" and int(s[4])==0 for s in leads)
        rows.append((header.stem,age))
    frame=pd.DataFrame(rows,columns=["record_id","age"])
    def read(i):
        raw=sio.loadmat(folder/(frame.record_id.iat[i]+".mat"),variable_names=["val"])["val"]
        assert raw.shape==(12,5000)
        return make_views(raw.astype(np.float32)/1000.,500)
    return frame,len(files),read,None


def sami():
    folder=ROOT/"sami"
    meta=pd.read_csv(folder/"exams.csv",usecols=["exam_id","age"])
    assert meta.exam_id.is_unique and meta.age.notna().all()
    keep=np.flatnonzero(meta.age.between(18,89))
    frame=meta.iloc[keep].rename(columns={"exam_id":"record_id"}).reset_index(drop=True)
    h=h5py.File(folder/"exams.hdf5","r")
    src=h["tracings"]
    assert src.shape==(len(meta),4096,12)
    b,a=signal.butter(2,.5,fs=400,btype="highpass")
    def read(i):
        s=src[int(keep[i])]
        nz=np.flatnonzero(np.any(s!=0,axis=1))
        if len(nz):
            s=s[nz[0]:nz[-1]+1]
        # Reproduce the project's existing low-resolution SaMi baseline convention.
        low=signal.resample(signal.filtfilt(b,a,s,axis=0),1000,axis=0).T.astype(np.float32)
        return low,code_input(np.asarray(s.T,dtype=np.float32)/2.,400)
    return frame,len(meta),read,h


def prepare(split):
    if not (HERE/"model_lock.json").exists():
        raise RuntimeError("Freeze before external evaluation")
    frame,total,read,handle={"sami":sami,"chapman":chapman,"ludb":ludb}[split]()
    assert len(frame)>0 and frame.record_id.is_unique and frame.age.between(18,89).all()
    tmps=[HERE/f"{split}_{hz}.partial.npy" for hz in (100,400)]
    arr=[np.lib.format.open_memmap(t,mode="w+",dtype=np.float32,shape=(len(frame),12,length)) for t,length in zip(tmps,(1000,4096))]
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0,len(frame),64):
                part=list(pool.map(read,range(start,min(start+64,len(frame)))))
                for v,items in zip(arr,zip(*part)):
                    xs=np.stack(items)
                    assert np.isfinite(xs).all()
                    v[start:start+len(xs)]=xs
                if start%2048==0:
                    print(split,start,len(frame),flush=True)
    finally:
        if handle is not None:
            handle.close()
    for v in arr:
        v.flush()
    del v,arr
    for t,hz in zip(tmps,(100,400)):
        t.replace(HERE/f"{split}_{hz}.npy")
    manifest=HERE/f"{split}_manifest.csv"
    frame.to_csv(manifest,index=False)
    save_json(f"{split}_integrity.json",{"raw":total,"eligible":len(frame),"manifest_sha256":sha(manifest)})


if __name__=="__main__":
    prepare(sys.argv[1])
