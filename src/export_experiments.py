"""Build the assignment's development experiment index from existing CSVs only.
No images, new predictions, candidate selection or source mutation.
One row per source-local configuration, not per frame or unique algorithm.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

DEV = (11,12,15,43,46,53,54,55,59,61)
REF = dict(zip(DEV,(23,23,23,24,24,21,21,21,21,21)))
# source stem, grouping fields, expected configurations, expected frames, timing field
SPECS = (
 ('baseline_development_results',(),1,DEV,'processing_time_ms'),
 ('transformation_segmentation_results',('experiment_id',),13,DEV,'processing_time_ms'),
 ('filter_segmentation_results',('experiment_id',),16,DEV,'processing_time_ms'),
 ('filter_order_results',('experiment_id',),388,DEV,'processing_time_ms'),
 ('threshold_mask_results',('preprocessing_id','threshold_id','mask_policy'),135,DEV,'shared_threshold_mask_time_ms'),
 ('weak_recovery_results',('preprocessing_id','threshold_id','mask_policy'),24,DEV,'shared_recovery_time_ms'),
 ('dual_threshold_grid_results',('preprocessing_id','threshold_id','mask_policy'),3492,DEV,'threshold_mask_time_ms'),
 ('dual_recovery_grid_results',('preprocessing_id','threshold_id','mask_policy'),136,DEV,'shared_recovery_time_ms'),
 ('morphology_pilot_results',('pilot_id','morphology_id'),88,(11,61),'morphology_time_ms'),
 ('geometry_pilot_results',('pilot_id','geometry_id'),36,(11,61),'geometry_time_ms'),
 ('morphology_geometry_results',('pilot_id','order','morphology_id','geometry_id'),1464,DEV,'cached_execution_ms'),
 ('pipeline_error_trace_stages',('stage',),6,DEV,''),
 ('adaptive_watershed_results',('watershed_id',),13,DEV,''),
 ('low_contrast_results',('low_contrast_id',),13,DEV,''),
 ('boundary_object_results',('boundary_id',),3,DEV,''),
 ('annular_recovery_results',('annular_id',),13,DEV,''),
 ('candidate_development_replay_results',('candidate_id',),4,DEV,''),
 ('supplementary_method_results',('experiment_id',),6,DEV,'processing_time_ms'),
)
ORACLES = (
 ('transformation_oracle_results','', 'oracle_absolute_error',''),
 ('filter_order_oracle_results','', 'absolute_error',''),
 ('dual_analysis_oracle','count','count_oracle_error',''),
 ('dual_analysis_oracle','f1','','f1_oracle_value'),
 ('morphology_analysis_oracle','count','count_absolute_error',''),
 ('morphology_analysis_oracle','f1','f1_absolute_error','f1_oracle'),
 ('targeted_analysis_oracle','count','count_absolute_error','count_marker_f1'),
 ('targeted_analysis_oracle','f1','f1_absolute_error','f1_marker_f1'),
)
FIELDS = ('experiment_id','family','source_configuration_id','experiment_phase','record_role','data_group','sequence','seed','intensity','filter','segmentation','morphology','parameters_json','frames','frames_expected','frames_scored','frames_abstained','fallback_frames','reference_total','predicted_total','tp','fp','fn','mae','rmse','bias','exact_count_accuracy_pct','marker_precision_micro','marker_recall_micro','marker_f1_micro','marker_f1_macro','mean_processing_ms','mean_recorded_stage_ms','timing_scope','status','historical_selection_role','eligible_for_final_selection','source_file','source_sha256','source_rows')
PARAM_KEYS = ('experiment_id','method','parameters','preprocessing_id','transformation_id','filter_id','order','threshold_id','mask_policy','pilot_id','morphology_id','morphology_method','adaptive_fraction','geometry_id','geometry_method','area_fraction','stage','watershed_id','source','area_ratio','prominence_ratio','low_contrast_id','seed_z_threshold','boundary_id','policy','official','annular_id','minimum_sectors','candidate_id','preprocessing','segmentation','connectivity')
TH = {'TH-000':('otsu_control',{}),'TH-001':('multi_otsu',{}),'TH-002':('otsu_ratio',{'ratio':.35}),'TH-003':('otsu_ratio',{'ratio':.50}),'TH-004':('otsu_ratio',{'ratio':.75}),'TH-005':('li_otsu',{}),'TH-006':('percentiles',{'low_q':90,'high_q':98}),'TH-007':('background_statistics',{'low_k':2,'high_k':4}),'TH-008':('nested_otsu',{})}
PP = {'PP-000':('identity','identity','CONTROL'),'PP-001':('gamma 0.5','identity','CONTROL'),'PP-002':('identity','Gaussian 9x9','CONTROL'),'PP-003':('gamma 0.75','Mean 9x9','TF'),'PP-004':('Log k=255','NLM h=12','FT')}

def need(ok,msg):
    if not ok: raise ValueError(msg)

def number(s):
    x=float(s); need(math.isfinite(x),'nonfinite number'); return x

def integer(s):
    x=number(s); need(x.is_integer(),'noninteger count'); return int(x)

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); need(reader.fieldnames and len(set(reader.fieldnames))==len(reader.fieldnames),f'bad header {p}')
        rows=list(reader); need(rows and all(None not in r and None not in r.values() for r in rows),f'bad rows {p}'); return rows

def fmt(x): return f'{x:.12f}'

def stable_json(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))

def scope(r,f,oracle=False):
    need(f in DEV,'non-development frame')
    for key,value in [('sequence','01'),('data_group','development'),('seed','31426')]:
        if key in r: need(r[key]==value,f'wrong scope {key}: {r[key]}')
    if 'filename' in r: need(r['filename']==f't{f:03d}.tif','wrong filename')
    if r.get('reference_count',''): need(integer(r['reference_count'])==REF[f],'reference mismatch')

def value(r,*names):
    for n in names:
        if r.get(n,'')!='': return r[n]
    raise ValueError(f'missing {names}: {list(r)}')

def catalog(rows):
    out={}
    for r in rows:
        k=r['experiment_id']; v={'method':r['method'],'parameters':json.loads(r['parameters'])}
        need(k not in out or out[k]==v,'inconsistent method catalog');out[k]=v
    return out

def describe(stem,group,transforms,filters,candidates):
    r=group[0]; p={}
    for k in PARAM_KEYS:
        vals=sorted({x[k] for x in group if x.get(k,'')!=''})
        if vals: p[k]=vals[0] if len(vals)==1 else vals
    if 'parameters' in p: p['parameters']=json.loads(p['parameters'])
    if stem=='low_contrast_results': p['support_fraction']=r['support_fraction']
    if stem=='pipeline_error_trace_stages':
        p['stage_endpoint']=r['stage'];p['configuration_context_only']=True
        if r['stage'] in ('LOW','HIGH','HYSTERESIS'): p['mask_policy']=r['stage']
        if r['stage'] in ('LOW','HIGH','HYSTERESIS','RECOVERY'): p.pop('morphology_id',None)
        if r['stage']!='GEOMETRY': p.pop('geometry_id',None)
    if stem=='candidate_development_replay_results':
        p.update({k:v for k,v in candidates[r['candidate_id']].items() if k not in ('development_metrics','rationale')})
    if stem in ('adaptive_watershed_results','low_contrast_results','boundary_object_results','annular_recovery_results'):
        p.update({'preprocessing_id':'MX-TR-007-FL-015-FT','threshold_id':'TH-004','mask_policy':'WR-002','morphology_id':'MO-003','geometry_id':'GF-005','postprocessing_order':'MG'})
        if stem!='adaptive_watershed_results': p['watershed_id']='WS-007'
    pp=p.get('preprocessing_id',p.get('experiment_id','')); ti=p.get('transformation_id',''); fi=p.get('filter_id','')
    if pp.startswith('MX-'):
        _,tr,num,fl,fnum,order=pp.split('-');ti=f'{tr}-{num}';fi=f'{fl}-{fnum}';p['preprocessing_order']=order
    if stem=='transformation_segmentation_results': ti=r['experiment_id']
    if stem=='filter_segmentation_results': fi=r['experiment_id']
    intensity='identity'; filt='identity'; seg='Otsu'; morph='none'
    if pp in PP:
        intensity,filt,order=PP[pp];p['preprocessing_order']=order
    if ti:
        p['transformation_id']=ti
        if ti in transforms: p['transformation']=transforms[ti];intensity=transforms[ti]['method']
        else: intensity=ti
    if fi:
        p['filter_id']=fi;need(fi in filters,'unknown filter');p['filter']=filters[fi];filt=filters[fi]['method']
    if p.get('threshold_id') in TH:
        method,params=TH[p['threshold_id']];p['threshold_parameters']=params;seg=method+' / '+str(p.get('mask_policy',''))
    if 'morphology_id' in p:
        mid=p['morphology_id']; i=int(mid.split('-')[1]);morph=mid
        if mid.startswith('MA-'): p['morphology_parameters']={'method':'opening' if i<=3 else 'closing','radius_fraction':(.05,.10,.20)[(i-1)%3]}
        elif i in range(1,13): p['morphology_parameters']={'method':('erosion','dilation','opening','closing')[(i-1)//3],'radius_px':(1,2,4)[(i-1)%3]}
        elif i in (14,15):p['morphology_parameters']={'method':'opening_closing' if i==14 else 'closing_opening','radius_px':2}
        else:p['morphology_parameters']={'method':'identity' if i==0 else 'hole_filling'}
    if 'geometry_id' in p:
        i=int(p['geometry_id'].split('-')[1]);p['geometry_parameters']=({'method':'identity'} if i==0 else {'method':'fixed_area','minimum_px':10} if i==1 else {'method':'adaptive_area' if i<6 else 'small_and_irregular','area_fraction':(.05,.10,.15,.25,.15,.25,.50)[i-2]})
    if stem=='supplementary_method_results':
        method=r['experiment_id'];need(all(x['experiment_phase']=='post_test_supplementary_development' and x['eligible_for_final_selection']=='False' for x in group),'supplementary scope mismatch')
        if method=='SH-001':filt='Laplacian sharpening';p['kernel']=[[0,-1,0],[-1,5,-1],[0,-1,0]];p['border']='mirror';p['clip']=[0,255]
        if method.startswith('FT-'):seg='fixed';p['fixed_threshold']=integer(r['threshold_bright']);need(all(number(x['threshold_bright'])==p['fixed_threshold'] for x in group),'fixed threshold varies')
    p['connectivity']=8
    # Actual per-frame adaptive thresholds and scale measurements remain in source rows.
    return intensity,filt,seg,morph,stable_json(p)

def role(stem,r):
    if stem=='baseline_development_results':return 'baseline'
    if stem=='candidate_development_replay_results':return 'candidate_replay'
    if stem=='pipeline_error_trace_stages':return 'diagnostic_replay'
    if stem.endswith('_pilot_results'):return 'pilot_subset'
    if stem=='boundary_object_results' and r['boundary_id']!='BO-000':return 'sensitivity_only'
    if stem=='supplementary_method_results':return 'repeated_control' if r['experiment_id']=='BASELINE' else 'supplementary'
    if (stem=='filter_order_results' and r.get('order')=='CONTROL') or (stem=='dual_threshold_grid_results' and r.get('threshold_id')=='TH-000') or r.get('mask_policy')=='WR-000' or r.get('order')=='NONE':return 'repeated_control'
    if r.get('experiment_id') in ('TR-000','FL-000','MX-TR-000-FL-000-CONTROL') or r.get('threshold_id')=='TH-000' or any(r.get(k)==v for k,v in [('watershed_id','WS-000'),('low_contrast_id','LC-000'),('boundary_id','BO-000'),('annular_id','AR-000')]):return 'control'
    return 'controlled_experiment'

def aggregate(stem,group,frames,timing):
    seen=set(); valid=[]; fallback=0
    for r in group:
        f=integer(r['frame']);scope(r,f);need(f not in seen,f'duplicate frame {stem} {f}');seen.add(f)
        if r.get('pipeline_status')=='abstained':
            need(not r.get('predicted_count') and not r.get('reference_count'),'abstention with score');continue
        pred=integer(value(r,'predicted_count','cell_count','predicted_cell_count'));ref=integer(value(r,'reference_count','ground_truth_count','true_count'));need(ref==REF[f] and pred>=0,'bad counts');e=pred-ref
        for k,v in [('error',e),('absolute_error',abs(e)),('squared_error',e*e)]:
            if r.get(k,''):need(integer(r[k])==v,f'inconsistent {k}')
        marker=None
        if r.get('marker_tp','')!='':
            t,fp,fn=(integer(r[k]) for k in ('marker_tp','marker_fp','marker_fn'));need(min(t,fp,fn)>=0 and t+fp==pred and t+fn==ref,'marker count mismatch');marker=(t,fp,fn)
            if r.get('marker_f1',''):need(abs(number(r['marker_f1'])-2*t/(2*t+fp+fn))<=.000001,'marker F1 mismatch')
        elif all(r.get(k,'')!='' for k in ('tp','fp','fn')):
            t,fp,fn=(integer(r[k]) for k in ('tp','fp','fn'));need(min(t,fp,fn)>=0 and t+fp==pred and t+fn==ref,'marker count mismatch');marker=(t,fp,fn)
        if r.get('status')=='fallback' or r.get('fallbacks',''):fallback+=1
        valid.append((r,ref,pred,e,marker))
    need(seen==set(frames),f'frame coverage {stem}: {seen}')
    n=len(valid); out=dict(frames_expected=len(frames),frames_scored=n,frames_abstained=len(frames)-n,fallback_frames=fallback,status='complete' if n==len(frames) else 'partial_abstention',frames=';'.join(map(str,frames)))
    if n:
        es=[v[3] for v in valid];out.update(reference_total=sum(v[1] for v in valid),predicted_total=sum(v[2] for v in valid),mae=fmt(sum(map(abs,es))/n),rmse=fmt(math.sqrt(sum(e*e for e in es)/n)),bias=fmt(sum(es)/n),exact_count_accuracy_pct=fmt(100*sum(e==0 for e in es)/n))
        if all(v[4] is not None for v in valid):
            t,fp,fn=map(sum,zip(*(v[4] for v in valid)));out.update(tp=t,fp=fp,fn=fn,marker_precision_micro=fmt(t/(t+fp) if t+fp else 0),marker_recall_micro=fmt(t/(t+fn)),marker_f1_micro=fmt(2*t/(2*t+fp+fn)),marker_f1_macro=fmt(sum(2*a/(2*a+b+c) for a,b,c in (v[4] for v in valid))/n))
        times=[number(v[0][timing]) for v in valid if timing and v[0].get(timing,'')!='']
        if times:
            need(len(times)==n and min(times)>=0,'timing mismatch'); out['timing_scope']=timing
            out['mean_processing_ms' if timing=='processing_time_ms' else 'mean_recorded_stage_ms']=fmt(sum(times)/n)
    return out

def build(root,specs=SPECS,include_oracles=True,verify_git=True):
    outputs=root/'outputs'; tables={}; hashes={}
    names={s[0] for s in specs}|({'transformation_segmentation_results','filter_segmentation_results'} if verify_git else set())
    if include_oracles:names|={s[0] for s in ORACLES}
    for name in sorted(names):
        path=outputs/(name+'.csv');tables[name]=read(path);hashes[name]=digest(path)
        if name=='supplementary_method_results': need(hashes[name]=='661127aa8693db47c8e0d53bf056e59d4fce5584a701514c183f28c51872c40d','supplementary evidence changed')
        if verify_git and name!='supplementary_method_results':
            rel=path.relative_to(root).as_posix(); b=subprocess.check_output(['git','show','4d28f63:'+rel],cwd=root);need(hashlib.sha256(b).hexdigest()==hashes[name],f'historical file changed: {rel}')
    ts=catalog(tables['transformation_segmentation_results']) if 'transformation_segmentation_results' in tables else {}
    fs=catalog(tables['filter_segmentation_results']); candidates={x['candidate_id']:x for x in json.loads((root/'candidate_registry.json').read_text())['candidates']}
    out=[]
    for stem,keys,count,frames,timing in specs:
        groups=defaultdict(list)
        for r in tables[stem]:groups[tuple(r[k] for k in keys)].append(r)
        need(len(groups)==count,f'{stem}: expected {count} configurations, got {len(groups)}')
        for key,group in sorted(groups.items()):
            cfg='/'.join(key) or 'BASELINE'; phase='post_test_supplementary_development' if stem=='supplementary_method_results' else 'pre_test_development'; rr=role(stem,group[0]); i,fl,se,mo,p=describe(stem,group,ts,fs,candidates)
            row=dict(experiment_id=stem+':'+cfg,family=stem.removesuffix('_results'),source_configuration_id=cfg,experiment_phase=phase,record_role=rr,data_group='development',sequence='01',seed=31426,intensity=i,filter=fl,segmentation=se,morphology=mo,parameters_json=p,historical_selection_role='frozen_validation_candidate' if rr=='candidate_replay' else 'not_in_frozen_validation_registry',eligible_for_final_selection=rr=='candidate_replay',source_file='outputs/'+stem+'.csv',source_sha256=hashes[stem],source_rows=len(group))
            row.update(aggregate(stem,group,frames,timing));out.append(row)
    if include_oracles:
        for stem,kind,err,f1 in ORACLES:
            by_scope=defaultdict(list)
            for r in tables[stem]:by_scope[r.get('scope','development')].append(r)
            for sc,group in sorted(by_scope.items()):
                frames=[integer(r['frame']) for r in group];need(tuple(sorted(frames))==DEV,'oracle coverage');
                for r,f in zip(group,frames):scope(r,f,True)
                cfg=(kind or 'count')+'/'+sc; row=dict(experiment_id=stem+':'+cfg,family=stem,source_configuration_id=cfg,experiment_phase='pre_test_development',record_role='oracle_non_deployable',data_group='development',sequence='01',seed=31426,intensity='reference_selected',filter='reference_selected',segmentation='reference_selected',morphology='reference_selected',parameters_json=stable_json({'selection':kind or 'count','scope':sc,'per_frame_choices_in_source':True}),frames=';'.join(map(str,DEV)),frames_expected=10,frames_scored=10,frames_abstained=0,status='retrospective_only',historical_selection_role='not_in_frozen_validation_registry',eligible_for_final_selection=False,source_file='outputs/'+stem+'.csv',source_sha256=hashes[stem],source_rows=10)
                if err:
                    es=[number(r[err]) for r in group];need(min(es)>=0,'bad oracle error');row.update(mae=fmt(sum(es)/10),rmse=fmt(math.sqrt(sum(x*x for x in es)/10)),exact_count_accuracy_pct=fmt(100*sum(x==0 for x in es)/10))
                if f1:row['marker_f1_macro']=fmt(sum(number(r[f1]) for r in group)/10)
                out.append(row)
    need(len({r['experiment_id'] for r in out})==len(out),'duplicate experiment IDs')
    if verify_git:
        need(len(out)==5861,'unexpected total index coverage')
        need(sum(r['frames_abstained'] for r in out)==84,'unexpected abstentions')
        need(digest(outputs/'supplementary_method_summary.csv')=='2af534c3a428447034617e959e1ae6959f1ff4ecf55be1d145e993dad3d0f7b7','supplementary summary changed')
        base=next(r for r in out if r['family']=='baseline_development')
        need(base['reference_total']==222 and base['predicted_total']==8294 and number(base['mae'])==807.2,'original baseline mismatch')
    return out

def serialize(rows):
    buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=FIELDS,lineterminator='\n');w.writeheader();w.writerows(rows);return buf.getvalue().encode('utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    from .supplementary_method_experiments import verify_inputs
    verify_inputs(root);rows=build(root);payload=serialize(rows);path=root/'experiments.csv'
    if path.exists():need(path.read_bytes()==payload,'Existing experiments.csv differs; refusing overwrite')
    elif not args.check_only:
        with path.open('xb') as f:f.write(payload)
    for k,v in Counter(r['record_role'] for r in rows).items():print(f'{k}: {v}')
    print(f'Experiment index: PASS | Rows: {len(rows)} | Source frame records: {sum(r["source_rows"] for r in rows)} | SHA-256: {hashlib.sha256(payload).hexdigest()}')
    print('Check-only: PASS | Writes: 0' if args.check_only else 'Export: PASS | experiments.csv')
    print('Raw/reference images read: 0 | New predictions: 0')

if __name__=='__main__':main()
