"""Package all dependencies used by the portable single-ECG predictor."""
import json
import subprocess
import sys
import tempfile
import zipfile
from study import HERE,sha,save_json


def package():
    lock=json.loads((HERE/"model_lock.json").read_text())
    files={"predict_ecg.py","model_lock.json","INFERENCE.md","requirements-inference.txt","study.py","local_architecture.py",
        "encoders.py","beat_transfer.py","founder.py","morphology.py","heads.py","nonlinear.py","finetune.py","adapt.py",
        "assets/base_state.pth","assets/donor_state.pth","assets/model.pth","assets/config.json","assets/beat_ukb.pth","assets/founder.pth",
        "upstream_founder/net1d.py","upstream_code_age/resnet.py","upstream_beat_age/src/beat_age/models.py"}
    for k in ("upstream_founder","upstream_code_age","upstream_beat_age"):
        files.add(k+"/LICENSE")
    for k in ("base","donor","morph","code","beat","founder"):
        files.add(f"models/projection_{k}.npz")
    for member in {*lock["members"],lock["compact_winner"]}:
        if member in ("base","donor","code","beat"):
            continue
        if member in ("founder_tree","age_tree","fusion_tree"):
            files.add("models/"+member+".cbm")
        elif member.endswith("_mlp"):
            for seed in (29,71):
                files.add(f"models/{member}_{seed}.pth")
        elif member.endswith("_probe") or member in ("founder_fused","wave_kernel"):
            files.add("models/"+member+".npz")
        else:
            files.add(member+".pth")
    hashes={f:sha(HERE/f) for f in sorted(files)}
    save_json("inference_files.json",hashes)
    files.add("inference_files.json")
    temp=HERE/"ecg_age_model.partial.zip"
    out=HERE/"ecg_age_model.zip"
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in sorted(files):
            z.write(HERE/name,name)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        import pandas as pd
        check=pd.read_csv(HERE/"ludb_predictions.csv").iloc[0]
        record_id=int(check.record_id)
        with tempfile.TemporaryDirectory(prefix="verify_packaged_model_",dir=HERE) as folder:
            z.extractall(folder)
            test=subprocess.run([sys.executable,"-B","predict_ecg.py","--wfdb",str(HERE/f"assets/ludb/{record_id}")],
                                cwd=folder,capture_output=True,text=True,check=True)
            output=json.loads(test.stdout)
            error=abs(output["predicted_age_years"]-float(check.selected))
            assert error<.03,(check.selected,output)
    temp.replace(out)
    save_json("inference_package_sha256.json",{"file":out.name,"sha256":sha(out),"bytes":out.stat().st_size,
              "relocated_cli_check":{"cohort":"LUDB","record_id":record_id,"absolute_difference_years":error}})
    print("Verified inference package",out.stat().st_size,flush=True)


if __name__=="__main__":
    package()
