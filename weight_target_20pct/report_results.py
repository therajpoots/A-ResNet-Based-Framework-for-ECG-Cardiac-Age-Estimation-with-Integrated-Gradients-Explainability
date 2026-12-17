"""Compute paired uncertainty, check baseline replication, and produce the study report."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from study import HERE,PREV,ROOT,SOURCE,ptb,sha,save_json
from selection import RAW,MODELS,BLENDS,verify
from lead_consistency import run as lead_check
from all_datasets import ptb_coverage,pooled
from duplicate_sensitivity import run as dedup_check

COHORTS={"test":"PTB-XL fold 10","ludb":"LUDB","chapman":"Chapman-Shaoxing","sami":"SaMi-Trop"}
BANDS=[(18,29),(30,39),(40,49),(50,59),(60,69),(70,79),(80,89)]


def summary(frame,split,band):
    unit="patient_id" if "patient_id" in frame else "record_id"
    _,ids=np.unique(frame[unit],return_inverse=True)
    sizes=np.bincount(ids)
    base,final,compact=[np.abs(frame[k].to_numpy()-frame.age.to_numpy()) for k in ("base","selected","compact_selected")]
    sums=np.stack([np.bincount(ids,weights=v) for v in (base,final,compact)],axis=1)
    means=np.array([base.mean(),final.mean(),compact.mean()])
    draws=np.empty((5000,3))
    rng=np.random.default_rng(20261119)
    for i in range(0,len(draws),32):
        batch=min(32,len(draws)-i)
        sample=rng.integers(0,len(sizes),(batch,len(sizes)))
        draws[i:i+batch]=sums[sample].sum(axis=1)/sizes[sample].sum(axis=1)[:,None]
    out={"cohort":COHORTS[split],"band":band,"ecgs":len(frame),"units":len(sizes),"resampling_unit":unit,
        "original_mae":means[0],"selected_mae":means[1],"compact_mae":means[2],
        "gain_years":means[0]-means[1],"gain_percent":100*(1-means[1]/means[0]),
        "compact_gain_percent":100*(1-means[2]/means[0]),
        "mean_signed_error":float((frame.selected-frame.age).mean())}
    for k,d in [("original_mae",draws[:,0]),("selected_mae",draws[:,1]),("compact_mae",draws[:,2]),
                ("gain_years",draws[:,0]-draws[:,1]),("gain_percent",100*(1-draws[:,1]/draws[:,0])),
                ("compact_gain_percent",100*(1-draws[:,2]/draws[:,0]))]:
        out[k+"_lo"],out[k+"_hi"]=np.quantile(d,[.025,.975])
    return out


def agreement(frame,split):
    prior=pd.read_csv(PREV/f"{split}_predictions.csv")
    if "ecg_id" in prior:
        prior=prior.rename(columns={"ecg_id":"record_id"})
    q=frame.merge(prior,on="record_id",validate="one_to_one",suffixes=("","_prior"))
    assert len(q)==len(prior)==len(frame)
    np.testing.assert_array_equal(q.age,q.age_prior)
    diff=float(np.abs(q.base-q.original_age_prediction).max())
    assert diff<.001,(split,diff)
    return {"records":len(q),"max_baseline_discrepancy":diff,"earlier_blend_mae":float(np.abs(q.comparison_age_prediction-q.age).mean())}


def plot(res):
    os.environ.setdefault("MPLCONFIGDIR",str(HERE/"plot_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a=res[(res.cohort==COHORTS["test"])&(res.band!="All")].reset_index(drop=True)
    d=res[res.band=="All"].reset_index(drop=True)
    fig,(left,right)=plt.subplots(1,2,figsize=(10.5,4.8),gridspec_kw={"width_ratios":[1.08,1]})
    for ax in (left,right):
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",color="#dfe3e5",linewidth=.7)
        ax.set_axisbelow(True)
    for i,row in a.iterrows():
        left.plot([row.original_mae,row.selected_mae],[i,i],color="#b7bfc2",lw=2)
    left.scatter(a.original_mae,np.arange(len(a)),s=45,color="#69757e",label="Supplied",zorder=3)
    left.scatter(a.selected_mae,np.arange(len(a)),s=48,color="#006d6c",label="Selected",zorder=3)
    left.set_yticks(np.arange(len(a)),a.band)
    left.invert_yaxis()
    left.set_xlabel("Mean absolute error (years)")
    left.set_title("PTB-XL error by age group",loc="left",fontweight="bold")
    left.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    for i,row in d.iterrows():
        right.plot([row.gain_percent_lo,row.gain_percent_hi],[i,i],lw=2,color="#427a86")
        right.scatter(row.gain_percent,i,s=45,color="#006d6c",zorder=3)
    right.set_yticks(np.arange(len(d)),d.cohort)
    right.invert_yaxis()
    right.axvline(0,color="#88949c",lw=.8)
    right.axvline(20,color="#a56527",lw=1,ls="--",label="20% target")
    right.set_xlabel("Relative MAE reduction (%)")
    right.set_title("Overall improvement with 95% CI",loc="left",fontweight="bold")
    right.legend(loc="upper center",bbox_to_anchor=(.5,-.18),frameon=False)
    fig.tight_layout(pad=1.6)
    for ext in ("png","svg"):
        fig.savefig(HERE/f"age_performance.{ext}",dpi=210,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def table(x):
    cols=["Age","ECGs","Patients","Supplied MAE","Selected MAE","Reduction"]
    lines=["| "+" | ".join(cols)+" |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for _,r in x.iterrows():
        lines.append(f"| {r.band} | {r.ecgs:,} | {r.units:,} | {r.original_mae:.3f} | {r.selected_mae:.3f} | {r.gain_percent:.1f}% |")
    return lines


def report(res,all_ab,lock,parity,comp,edits,patient_result,lead,pooled_metrics,partition):
    winner,compact=lock["winner"],lock["compact_winner"]
    overall=res[res.band=="All"].set_index("cohort")
    test=overall.loc[COHORTS["test"]]
    val=pd.read_csv(HERE/"validation_candidates.csv").set_index("candidate")
    ref=json.loads((HERE/"reference_interventions.json").read_text())
    ctl=json.loads((HERE/"reading_controls.json").read_text())
    identity=json.loads((HERE/"waveform_overlap.json").read_text())
    inference=json.loads((HERE/"inference_parity.json").read_text())
    duplicates=dedup_check()
    flow=json.loads((HERE/"cohort_eligibility.json").read_text())
    edit_tests=edits[edits.cohort==COHORTS["test"]].set_index("edit")
    src=all_ab.set_index(["cohort","candidate"])
    source=src.loc[(COHORTS["test"],"donor")].mae
    pure=src.loc[(COHORTS["test"],"contrast_head")].mae
    projected=src.loc[(COHORTS["test"],"limb_projection")].mae
    n=ctl["age_error_permutations"]
    noisy=lead[(lead.cohort=="test")&(lead.waveform_inconsistency=="above_training_p90")].iloc[0]
    dev=ptb("dev")
    lines=["# ECG age prediction on PTB-XL and three external cohorts","",
        f"The frozen predictor reduced the mean absolute error for chronological age from **{test.original_mae:.4f} to {test.selected_mae:.4f} years** on PTB-XL fold 10. The paired reduction was **{test.gain_percent:.2f}%** (95% CI {test.gain_percent_lo:.2f}% to {test.gain_percent_hi:.2f}%), equal to {test.gain_years:.3f} years (95% CI {test.gain_years_lo:.3f} to {test.gain_years_hi:.3f}).","",
        f"The 20% target required an MAE of {test.original_mae*.8:.4f} years and the 30% target required {test.original_mae*.7:.4f}. The selected recipe was `{winner}`. Its components were "+", ".join(f"`{x}`" for x in lock["members"])+". Its sole input is the 12-lead ECG.","",
        "## PTB-XL test error across all prespecified age bands","",
        *table(res[res.cohort==COHORTS["test"]]),"",
        f"Each ECG contributes once to its age band. If each patient instead contributes one mean error, the original MAE is {patient_result['original_mae']:.3f} and the selected MAE is {patient_result['selected_mae']:.3f} years. The age-band estimates and confidence intervals are descriptive.","",
        "## External testing","",
        "| Cohort | ECGs | Supplied MAE | Selected MAE | Reduction | 95% CI for reduction |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,r in overall.iterrows():
        lines.append(f"| {name} | {r.ecgs:,} | {r.original_mae:.3f} | {r.selected_mae:.3f} | {r.gain_percent:.2f}% | {r.gain_percent_lo:.2f}% to {r.gain_percent_hi:.2f}% |")
    lines+=["","Each external age-band cell gives supplied → selected MAE in years, followed by the number of ECGs.","",
        "| Age | LUDB | Chapman-Shaoxing | SaMi-Trop |","| --- | ---: | ---: | ---: |"]
    for low,high in BANDS:
        label=f"{low}–{high}"
        cells=[]
        for split in ("ludb","chapman","sami"):
            group=res[(res.cohort==COHORTS[split])&(res.band==label)]
            if len(group):
                r=group.iloc[0]
                cells.append(f"{r.original_mae:.2f} → {r.selected_mae:.2f} ({r.ecgs:,})")
            else:
                cells.append("No eligible ECGs")
        lines.append("| "+" | ".join([label,*cells])+" |")
    o=pooled_metrics
    lines+=["",f"Pooling each evaluation ECG once gives an MAE of **{o['selected_mae']:.3f}** versus {o['original_mae']:.3f} years on {o['evaluation_recordings']:,} ECGs, a {o['reduction_percent']:.2f}% reduction (stratified paired 95% CI {o['paired_pct_ci95'][0]:.2f}% to {o['paired_pct_ci95'][1]:.2f}%). Chapman-Shaoxing supplies {100*overall.loc['Chapman-Shaoxing','ecgs']/o['evaluation_recordings']:.1f}% of this pooled sample. Giving each cohort equal weight gives {o['equal_cohort_original_mae']:.3f} versus {o['equal_cohort_selected_mae']:.3f} years. [Pooled comparison](pooled_evaluation.json)","",
        "The parent project's configured datasets are PTB-XL, Chapman-Shaoxing and SaMi-Trop. LUDB was added as a new external cohort. PTB-XL fold 10, Chapman-Shaoxing and SaMi-Trop had appeared in the earlier checkpoint audit. The new candidates were frozen before generating new predictions for any of these cohorts. The absolute-age reference assesses chronological age. Physiological aging and clinical outcomes were outside this evaluation.","",
        "## What the direct edits accomplished","",
        f"The original network’s six limb-lead input kernels had {100*ref['limb_projection']['fraction_limb_kernel_squared_norm_in_null_space']:.2f}% of their squared magnitude outside the two-dimensional subspace defined by Einthoven and Goldberger relations. Projecting them into that subspace gives exact first-layer invariance to additive perturbations in the four orthogonal directions. With synthetic 0.05 mV RMS perturbations on 96 training ECGs, the maximum prediction shift fell from {ref['synthetic_null_space_stress']['supplied']['maximum_absolute_prediction_shift_years']:.4f} years to {ref['synthetic_null_space_stress']['limb_projection']['maximum_absolute_prediction_shift_years']:.8f}. Ordinary fold-10 MAE was {projected:.4f} years. This intervention tests a specific signal inconsistency. The design follows the failure-direction test in [Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/).","",
        f"A second edit changed 16 output-head weights and the bias. The diagnostic used 2,048 training patients with comparable predictions and opposite errors. The fold-10 MAE was {pure:.4f} years. On fold 9 the edit lowered MAE by {n['observed_improvement_years']:.4f} years. Within predicted-age bins, {n['null_as_good_or_better']} of {n['permutations']} randomly shuffled error assignments yielded an equal or larger gain (empirical one-sided tail fraction {n['one_sided_empirical_tail_fraction']:.2f}). This gives little evidence that those channels are uniquely faulty.","",
        f"A function-preserving reordering of 512 middle-block channels changed {ctl['function_preserving_hidden_permutation']['changed_stored_values']:,} stored values. Its maximum prediction difference on all 2,132 validation ECGs was {ctl['function_preserving_hidden_permutation']['maximum_prediction_change_years']:.8f} years. Applying the same limb-lead projection under an incorrect lead order raised validation MAE to {ctl['incorrect_limb_lead_identity']['validation_mae']:.3f}. These controls adapt the audit proposed in [Ahmed, 2026](https://arxiv.org/abs/2611.08070).","",
        "| Direct edit on supplied model | Fold-10 MAE | Paired MAE reduction in years | 95% CI |",
        "| --- | ---: | ---: | ---: |"]
    for key in ("limb_projection","contrast_head","donor_alignment"):
        r=edit_tests.loc[key]
        lines.append(f"| {key} | {r.selected_mae:.4f} | {r.gain_years:.4f} | {r.gain_years_lo:.4f} to {r.gain_years_hi:.4f} |")
    lines+=["",f"For the {int(noisy.ecgs):,} PTB-XL test ECGs above the training 90th percentile of limb-lead inconsistency, the projection changed MAE from {noisy.original_mae:.4f} to {noisy.limb_projection_mae:.4f} years. The threshold used only training waveform amplitudes. [All natural inconsistency subgroups](lead_consistency_subgroups.csv)","",
        "## What contributed to predictive accuracy","",
        f"The eligible local donor had fold-10 MAE {source:.4f}. The earlier 75/25 blend reached {parity['test']['earlier_blend_mae']:.4f}. The single-checkpoint alternative chosen on screening, `{compact}`, reached {test.compact_mae:.4f} on the same test records. The package includes the fitted original-architecture readout. Unlabeled donor alignment uses training waveforms and donor predictions to fit a ridge correction. It uses no chronological ages in that fitting objective. Validation age labels select its regularization.","",
        "| Candidate | Screening MAE | Confirmation MAE | Fold-10 MAE |",
        "| --- | ---: | ---: | ---: |"]
    for key in dict.fromkeys(["base","donor","local_pair","code","beat","contrast_head","limb_projection",compact,"fused_probe","fusion_tree","founder_probe","founder_mlp","founder_tree","full_donor","full_code","beat_finetuned",winner]):
        lines.append(f"| {key} | {val.at[key,'screen_mae']:.3f} | {val.at[key,'confirmation_mae']:.3f} | {src.at[(COHORTS['test'],key),'mae']:.3f} |")
    lines+=["","The following paired comparisons put the gain over the supplied checkpoint in context.","",
        "| Cohort | Other comparator | Comparator MAE | Selected MAE | Selected model reduction | 95% CI |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for _,r in comp.iterrows():
        if (r.cohort==COHORTS["test"] and r.comparator in ("Earlier 75/25 blend","Local fold-4 donor","CODE on common waveform")) or r.comparator=="Published CODE on native SaMi":
            lines.append(f"| {r.cohort} | {r.comparator} | {r.original_mae:.3f} | {r.selected_mae:.3f} | {r.gain_percent:.1f}% | {r.gain_percent_lo:.1f}% to {r.gain_percent_hi:.1f}% |")
    lines+=["","## Data, model selection and uncertainty","",
        "| Source | Candidate records | Eligible ECGs aged 18–89 |",
        "| --- | ---: | ---: |"]
    for key,values in flow.items():
        lines.append(f"| {key} | {values['raw']:,} | {values['eligible']:,} |")
    lines+=["","The full PTB-XL project cohort exactly matched the set of eligible identifiers in the official release. The first two rows above refer to the full dataset and its test fold, respectively.","",
        "| PTB-XL partition | ECGs | Supplied MAE | Selected MAE |","| --- | ---: | ---: | ---: |"]
    for _,r in partition[partition.age_band=="All"].iterrows():
        lines.append(f"| {r.partition} | {r.ecgs:,} | {r.original_mae:.3f} | {r.selected_mae:.3f} |")
    lines+=["","The pooled evaluation above includes only PTB-XL fold 10 and the external cohorts. The training and validation predictions also ship with their fold identifiers. [All eligible PTB-XL predictions](ptb_all_selected_predictions.csv), [partition results by age](ptb_partition_metrics.csv)","",
        f"PTB-XL folds 1–8 supplied {sum(dev.strat_fold<9):,} training recordings from {dev.loc[dev.strat_fold<9,'patient_id'].nunique():,} patients. Fold 9 supplied 1,363 screening and 769 confirmation recordings, assigned by patient hash. The supplied checkpoint was historically selected on fold 9. The local cross-validation donor trained on folds 2–8, with fold 1 used for validation. Every other local cross-validation checkpoint had trained on fold 10 and was excluded. No PTB-XL patient spans these folds. [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)","",
        f"Among {len(val)} candidates and fixed equal-weight recipes, screening MAE selected the final model. Local fitting used age labels from folds 1–8. The imported encoders retain their authors’ pretraining. Screening could choose an epoch, a penalty or a model. For this run the primary and external cohort ages were used for eligibility and evaluation. The audit includes every age-eligible record with usable source data, every prespecified age group and every locked candidate. The comparison is retrospective. Prospective validation and clinical utility remain open.","",
        "We used the authors’ CODE age network at 400 Hz and verified its implementation against archived model output. For ECGFounder we used the diagnostic network’s intermediate and output representations. For Beat-Age we generated representative standardized beats for its UK Biobank encoder. Candidate heads included robust ridge regression, neural networks, boosted trees, nonlinear kernels and end-to-end fine-tuning. Branch inputs, deviations from upstream preprocessing and seeds are in the runnable scripts. [CODE model and data](https://github.com/antonior92/ecg-age-prediction), [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder), [Beat-Age](https://github.com/chiangfish/beat-age)","",
        "The normal PTB-XL local branch uses the source’s native 100 Hz ECG. The high-resolution branch starts with native 500 Hz mV, applies a zero-phase 0.5 Hz high-pass filter, resamples to 400 Hz and centers the signal in 4,096 samples. CODE receives twice the mV amplitude. The diagnostic encoder uses a globally standardized 5,000-sample view interpolated from the common 400 Hz recording. Chapman and LUDB use source-verified standard lead order and physical mV. SaMi’s low branch reproduces the project’s native-amplitude, trim/filter/resample convention. Its high branch accounts for the source’s twofold physical gain. This cohort-specific preprocessing is relevant to external transport. [SaMi-Trop](https://zenodo.org/records/4905618), [LUDB v1.0.1](https://physionet.org/content/ludb/1.0.1/)","",
        "Confidence intervals use 5,000 paired percentile bootstrap samples. Fold 10 resamples whole patients and retains repeat ECGs. The external cohorts resample recording identifiers. Age-group intervals are pointwise. These intervals condition on the fitted models and cohort. They do not quantify retraining or hospital-to-hospital variation.","",
        "Standardized waveform fingerprints matched development recordings in "+", ".join(f"{r['duplicates_with_development']} of {r['recordings']:,} {COHORTS[s]} ECGs" for s,r in identity["cohorts"].items())+". The fingerprint check detects identical standardized arrays. Patient identifiers provide the separate PTB-XL patient-disjointness check. The baseline matched the earlier per-record evaluation to within "+f"{max(x['max_baseline_discrepancy'] for x in parity.values()):.6f} years. Single-record inference from six raw WFDB records reproduced the selected batch predictions to within {inference['maximum_selected_absolute_difference_years']:.6f} years.","",
        f"Chapman-Shaoxing contained {duplicates['all_records']-duplicates['unique_fingerprints']} repeat entries under the waveform fingerprint. Keeping the first record for each unique fingerprint gave {duplicates['supplied_mae_after_deduplication']:.3f} versus {duplicates['selected_mae_after_deduplication']:.3f} years, a {duplicates['reduction_percent_after_deduplication']:.2f}% reduction. [Deduplicated sensitivity analysis](chapman_duplicate_sensitivity.json)","",
        "## Files","",
        "- [Frozen selection and SHA-256 hashes](model_lock.json) and [development candidates](validation_candidates.csv)",
        "- [All age-band estimates and paired intervals](age_group_mae.csv), [estimates at each observed age](each_age_mae.csv), [cohort ablations](cohort_ablation.csv), [stronger comparators](stronger_comparators.csv) and [baseline identity checks](baseline_replication.json)",
        "- Per-ECG predictions for [fold 10](test_predictions.csv), [LUDB](ludb_predictions.csv), [Chapman](chapman_predictions.csv) and [SaMi](sami_predictions.csv)",
        "- [Direct intervention measurements](reference_interventions.json), [individual readout weights before and after](direct_readout_weights.csv), [held-out direct-edit effects](direct_edit_effects.csv) and [permutation controls](reading_controls.json)",
        "- [Portable inference package](ecg_age_model.zip), [usage](INFERENCE.md), [raw-input reproducibility](inference_parity.json) and [duplicate-waveform analysis](waveform_overlap.json)",
        "- [Vector figure](age_performance.svg) and [raster figure](age_performance.png)",""]
    (HERE/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    lock=verify()
    official=pd.read_csv(SOURCE/"ptbxl_database.csv",usecols=["ecg_id","age","strat_fold"])
    original_ids=pd.read_csv(ROOT/"outputs/cohort_metadata.csv",usecols=["ecg_id"]).ecg_id
    eligible=official[official.age.between(18,89)]
    np.testing.assert_array_equal(np.sort(eligible.ecg_id),np.sort(original_ids))
    flow={"PTB-XL, all folds":{"raw":len(official),"eligible":len(eligible)},
          "PTB-XL, fold 10":{"raw":int(official.strat_fold.eq(10).sum()),"eligible":int(eligible.strat_fold.eq(10).sum())}}
    for split in ("ludb","chapman","sami"):
        source=json.loads((HERE/f"{split}_integrity.json").read_text())
        flow[COHORTS[split]]={k:source[k] for k in ("raw","eligible")}
    save_json("cohort_eligibility.json",flow)
    result,ab,comparators,exact,edits=[],[],[],[],[]
    datasets={}
    parity={}
    for split,name in COHORTS.items():
        frame=pd.read_csv(HERE/f"{split}_predictions.csv")
        datasets[split]=frame
        assert frame.record_id.is_unique and frame.age.between(18,89).all() and frame.notna().all().all()
        if split=="test":
            ref=ptb("test")
            for c in ("record_id","age","patient_id"):
                np.testing.assert_array_equal(frame[c],ref[c])
            patient_result={n+"_mae":float((frame[c]-frame.age).abs().groupby(frame.patient_id).mean().mean())
                            for n,c in (("original","base"),("selected","selected"))}
        if split!="ludb":
            parity[split]=agreement(frame,split)
        result.append(summary(frame,split,"All"))
        others={"Local fold-4 donor":frame.donor,"CODE on common waveform":frame.code}
        if split!="ludb":
            old=pd.read_csv(PREV/f"{split}_predictions.csv").rename(columns={"ecg_id":"record_id"}).set_index("record_id")
            others["Earlier 75/25 blend"]=old.loc[frame.record_id,"comparison_age_prediction"].to_numpy()
        if split=="sami":
            author=pd.read_csv(ROOT/"sami/exams.csv",usecols=["exam_id","age","nn_predicted_age"]).set_index("exam_id").loc[frame.record_id]
            np.testing.assert_array_equal(author.age,frame.age)
            others["Published CODE on native SaMi"]=author.nn_predicted_age.to_numpy()
        for label,p in others.items():
            rec=summary(frame.assign(base=np.asarray(p)),split,"All")
            rec["comparator"]=label
            comparators.append(rec)
        for candidate in ("limb_projection","contrast_head","donor_alignment"):
            rec=summary(frame.assign(selected=frame[candidate]),split,"All")
            rec["edit"]=candidate
            edits.append(rec)
        for age,part in frame.groupby("age"):
            exact.append({"cohort":name,"age":age,"ecgs":len(part),"units":part["patient_id" if "patient_id" in part else "record_id"].nunique(),
                "original_mae":np.abs(part.base-age).mean(),"selected_mae":np.abs(part.selected-age).mean(),
                "selected_mean_signed_error":(part.selected-age).mean()})
        for l,h in BANDS:
            subset=frame[frame.age.between(l,h)]
            if len(subset):
                result.append(summary(subset,split,f"{l}–{h}"))
        for n in (*RAW,*MODELS,*BLENDS):
            ab.append({"cohort":name,"candidate":n,"ecgs":len(frame),"mae":float(np.abs(frame[n]-frame.age).mean())})
    res,components=pd.DataFrame(result),pd.DataFrame(ab)
    comp=pd.DataFrame(comparators)
    direct=pd.DataFrame(edits)
    res.to_csv(HERE/"age_group_mae.csv",index=False)
    pd.DataFrame(exact).to_csv(HERE/"each_age_mae.csv",index=False)
    comp.to_csv(HERE/"stronger_comparators.csv",index=False)
    direct.to_csv(HERE/"direct_edit_effects.csv",index=False)
    components.to_csv(HERE/"cohort_ablation.csv",index=False)
    save_json("baseline_replication.json",parity)
    plot(res)
    lead=lead_check()
    aggregate=pooled(datasets)
    partition=ptb_coverage(lock,BANDS)
    report(res,components,lock,parity,comp,direct,patient_result,lead,aggregate,partition)
    print(res.loc[res.band=="All",["cohort","original_mae","selected_mae","gain_percent","gain_percent_lo","gain_percent_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
