"""Real archived boundary observations, exact RUA messages, and strict targets; CPU only."""
import cpu_policy
import sys,json,hashlib,base64,copy,math,random,io,time,collections,concurrent.futures
from pathlib import Path
R=cpu_policy.ROOT;N=R.parents[2];sys.path.insert(0,str(R/'harness_v21'))
import numpy as np
from PIL import Image
from tools import ToolRegistry,FLAGS,PARAMS,REQUIRED,RUA_TOOL_CALL_SCHEMA,validate_call
from calibration import CAMERAS
from contract_runtime import mg,TCP
from skills import world_grasp
from orchestrator import SYSTEM_PROMPT
from jsonschema import Draft202012Validator

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def call(tool,thought,**args):
 d=dict(thought=thought,tool=tool,**{p:None for p in PARAMS});d.update(args);validate_call(d);return d

def stdlib_validate(d):
 assert set(d)==set(RUA_TOOL_CALL_SCHEMA['required'])
 assert type(d['thought']) is str and d['tool'] in REQUIRED
 for k in PARAMS:
  v=d[k];assert (v is not None)==(k in REQUIRED[d['tool']]),(d['tool'],k)
  if v is None:continue
  if k=='arm':assert v in ('left','back')
  elif k in ('layer','dest_layer'):assert type(v) is int and v in (1,2)
  else:assert type(v) in (int,float) and math.isfinite(v)

def localize_job(ep):
 dest=R/'data/perception_v21'/f"{ep['seed']}.json"
 if dest.exists():return read(dest)
 records=[]
 reg=ToolRegistry()
 for bi,layer in [(0,2),(3,1)]:
  b=ep['boundary_candidates'][bi];p=Path(b['sample']);s=read(p)
  images={c:np.asarray(Image.open(p.parent/(c+'.png')).convert('RGB')) for c in CAMERAS}
  obs={k:np.array(v) for k,v in s['observation'].items()}
  if bi==0:reg.capture_home(obs,0)
  result=reg.start(call('localize_scene','Inspect visible source and destination.',layer=layer),obs,images,b['sim_s'])
  records.append(dict(boundary=bi,layer=layer,result=result,image_sha256={c:sha(p.parent/(c+'.png')) for c in CAMERAS}))
 out=dict(seed=ep['seed'],records=records,**FLAGS);dump(dest,out);return out

def main():
 inv=read(R/'receipts/source_inventory.json');excluded=read(R/'receipts/eval_hash_exclusions.json')
 eps=[e for e in inv['episodes'] if e['kind']=='v8' and not e['boundary_error']]
 (R/'data/perception_v21').mkdir(exist_ok=True)
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  for i,p in enumerate(pool.map(localize_job,eps)):
   if (i+1)%10==0:print('perception',i+1,len(eps),flush=True)
 eval_imgs={h for e in excluded['records'] for h in e['image_sha256']};eval_scenes={e['spec_sha256'] for e in excluded['records']}
 pins=dict(inv['input_pins']);rows=[];prov=[];accepted=[];rejected=[];all_images={};samples_cache={}
 system=SYSTEM_PROMPT+'\nRequired JSON Schema (all fields required, unused fields null):\n'+json.dumps(RUA_TOOL_CALL_SCHEMA)
 dump(R/'receipts/prompt_contract.json',dict(system_prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),effective_system_message_sha256=hashlib.sha256(system.encode()).hexdigest(),camera_order=CAMERAS,user_fields=['robot_state','task_command','tool_history','completed_transfers','active_skill_status','current_turn_feedback',*FLAGS],**FLAGS))
 (R/'harness_v21/effective_system_prompt.txt').write_text(system)
 for ep in eps:
  loc=read(R/'data/perception_v21'/f"{ep['seed']}.json")['records'];arm1=ep['first_arm'];arm2='back' if arm1=='left' else 'left'
  reason=[]
  perception_disagreement=[x['result']['target_block']['recommended_arm'] for x in loc]!=[arm1,arm2]
  if perception_disagreement:reason.append('cached_base_perception_arm_disagreement')
  boundary=[]
  for b in ep['boundary_candidates']:
   p=Path(b['sample']);s=read(p);obs={k:np.array(v) for k,v in s['observation'].items()};imgs={}
   for c in CAMERAS:
    f=p.parent/(c+'.png');h=sha(f);pins[str(f)]=h;assert h==s['images'][c]['sha256'];imgs[c]=base64.b64encode(f.read_bytes()).decode()
    assert Image.open(f).size==(320,240)
    if h in eval_imgs:reason.append('eval_image_sha256_overlap')
   boundary.append((s,obs,imgs))
  if ep['spec_sha256'] in eval_scenes:reason.append('eval_spec_sha256_overlap')
  dest=loc[0]['result']['destination'];park_xy=world_grasp(boundary[3][1],arm1)[0][:2]
  clearance=float(np.linalg.norm(park_xy-[dest['x_m'],dest['y_m']]))
  if clearance < .090:reason.append('archived_park_not_clear_of_destination_block')
  if reason:
   rejected.append(dict(seed=ep['seed'],reasons=reason,park_clearance_m=clearance));continue
  history=[];transfers=[];turn_rows=[];turn_prov=[]
  def receipt(c,bi,outcome,phase):
   s,obs,imgs=boundary[bi];a=c['arm'];seconds=s['observation_time_s']
   result=dict(outcome=outcome,phase=phase,arm=a,sim_s=seconds,gripper_width_m=float(obs['gripper_width_m'][['left','back'].index(a)]),grasp_position_world_m=world_grasp(obs,a)[0].tolist(),**FLAGS)
   history.append(dict(sim_s=seconds,tool_call=c,tool_result=result,**FLAGS));return dict(tool_call=c,tool_result=result)
  def row(turn,bi,c,feedback,kind='canonical'):
   s,obs,imgs=boundary[bi];seconds=s['observation_time_s'];rs=mg.robot_state(obs,seconds,TCP)
   assert rs==s['student_robot_state']
   state=dict(robot_state=rs,task_command=s['visible']['task_command'],tool_history=copy.deepcopy(history[-12:]),completed_transfers=copy.deepcopy(transfers),active_skill_status=None,current_turn_feedback=copy.deepcopy(feedback),**FLAGS)
   content=[dict(type='text',text=json.dumps(state,allow_nan=False))]
   for cam in CAMERAS:content.extend([dict(type='text',text=cam),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+imgs[cam]))])
   stdlib_validate(c);Draft202012Validator(RUA_TOOL_CALL_SCHEMA).validate(c)
   messages=[dict(role='system',content=system),dict(role='user',content=content),dict(role='assistant',content=json.dumps(c,allow_nan=False))]
   rid=f"rua:{ep['seed']}:{turn}:{kind}"
   turn_rows.append(dict(prompt=json.dumps(messages,allow_nan=False),episode=f"v8:{ep['seed']}",frame=turn,kind=kind,row_id=rid,privileged_hint='',**FLAGS))
   turn_prov.append(dict(row_id=rid,seed=ep['seed'],first_arm=arm1,turn=turn,kind=kind,tool=c['tool'],sample=s['_file'] if '_file' in s else ep['boundary_candidates'][bi]['sample'],sample_sha256=sha(ep['boundary_candidates'][bi]['sample']),image_sha256={cam:pins[str(Path(ep['boundary_candidates'][bi]['sample']).parent/(cam+'.png'))] for cam in CAMERAS},sim_s=seconds,sensor_feedback='reconstructed from real measured boundary; not executed by RUA tool',**FLAGS))
  c0=call('localize_scene','Localize the visible top source block and destination.',layer=2);row(0,0,c0,[])
  l0=loc[0]['result'];history.append(dict(sim_s=0.,tool_call=c0,tool_result=l0,**FLAGS));feedback=[dict(tool_call=c0,tool_result=l0)]
  t=l0['target_block'];c1=call('pick_block','Use the localized top block with its recommended arm.',arm=arm1,**{k:t[k] for k in ('x_m','y_m','z_m','yaw_deg')});row(1,0,c1,feedback)
  feedback=[receipt(c1,1,'grasp_verified_and_lifted','lift_verify')];d=l0['destination']
  c2=call('place_block','The measured jaw holds a block; place it on destination layer 1.',arm=arm1,dest_x_m=d['x_m'],dest_y_m=d['y_m'],dest_layer=1,place_yaw_deg=d['yaw_deg']+(90 if arm1=='back' else 0));row(2,1,c2,feedback)
  feedback=[receipt(c2,2,'placed_release_and_retreat','retreat_park')]
  # Release time is the next real sample after the archived release command, not a success label.
  samples=[read(p) for p in sorted(Path(ep['directory']).glob('chunks/*/sample.json'))]
  def release_s(a):
   i=next(i for i,s in enumerate(samples) if s['command']['note']==a+'_release_yaw_verified');return samples[i+1]['observation_time_s']
  transfers.append(dict(arm=arm1,dest_layer=1,release_s=release_s(arm1),**FLAGS))
  c3=call('park_arm','The first release and retreat completed; clear this arm before the second pick.',arm=arm1);row(3,2,c3,feedback)
  feedback=[receipt(c3,3,'parked_clear_185mm' if arm1=='back' else 'parked_clear_115mm','park_high')]
  c4=call('localize_scene','The first arm is parked; localize the exposed source layer 1.',layer=1);row(4,3,c4,feedback)
  l1=loc[1]['result'];history.append(dict(sim_s=boundary[3][0]['observation_time_s'],tool_call=c4,tool_result=l1,**FLAGS));feedback=feedback+[dict(tool_call=c4,tool_result=l1)]
  t=l1['target_block'];c5=call('pick_block','Use the newly localized exposed block with the other arm.',arm=arm2,**{k:t[k] for k in ('x_m','y_m','z_m','yaw_deg')});row(5,3,c5,feedback)
  feedback=[receipt(c5,4,'grasp_verified_and_lifted','lift_verify')];d=l1['destination']
  c6=call('place_block','The measured jaw holds the second block; place on destination layer 2.',arm=arm2,dest_x_m=d['x_m'],dest_y_m=d['y_m'],dest_layer=2,place_yaw_deg=d['yaw_deg']+(90 if arm2=='back' else 0));row(6,4,c6,feedback)
  feedback=[receipt(c6,5,'placed_release_and_retreat','retreat_park')];transfers.append(dict(arm=arm2,dest_layer=2,release_s=release_s(arm2),**FLAGS))
  c7=call('dwell_hold','Both release and retreat receipts are present; hold for terminal stability.',arm=arm2);row(7,5,c7,feedback)
  assert [json.loads(json.loads(r['prompt'])[-1]['content'])['tool'] for r in turn_rows]==['localize_scene','pick_block','place_block','park_arm','localize_scene','pick_block','place_block','dwell_hold']
  accepted.append(dict(**ep,park_clearance_m=clearance,v2_clearance_m=(.185 if arm1=='back' else .115),perception_arm_disagreement=perception_disagreement,perception_recommended_arms=[x['result']['target_block']['recommended_arm'] for x in loc],lift_heights_m=[world_grasp(boundary[1][1],arm1)[0][2],world_grasp(boundary[4][1],arm2)[0][2]]));rows.extend(turn_rows);prov.extend(turn_prov)
  all_images[ep['seed']]={h for p in turn_prov for h in p['image_sha256'].values()}
  if len(accepted)%10==0:print('canonical',len(accepted),'rejected',len(rejected),flush=True)
 # Keep equal arm counts, deterministic seed-grouped validation before augmentation.
 byarm={a:sorted([e for e in accepted if e['first_arm']==a],key=lambda e:hashlib.sha256(str(e['seed']).encode()).hexdigest()) for a in ('left','back')}
 count=min(map(len,byarm.values()));selected={e['seed'] for es in byarm.values() for e in es[:count]}
 for ep in accepted:
  if ep['seed'] not in selected:rejected.append(dict(seed=ep['seed'],reasons=['balance_after_integrity_exclusions']))
 val_n=max(1,round(count*.1));val={e['seed'] for es in byarm.values() for e in es[:val_n]};train=selected-val
 assert not train&val;assert not set.union(*(all_images[s] for s in train)) & set.union(*(all_images[s] for s in val))
 rows=[r for r in rows if int(r['episode'].split(':')[1]) in selected];prov=[p for p in prov if p['seed'] in selected]
 # 5% schema-error self-correction, exact error shape used by Orchestrator.predict.
 chosen=set()
 for es in byarm.values():
  chosen.update(e['seed'] for e in es[:1])
  chosen.update(e['seed'] for e in es[val_n:val_n+max(1,round(count*.05)-1)])
 for r,p in list(zip(rows,prov)):
  if p['seed'] not in chosen or p['turn']!=1:continue
  rr=copy.deepcopy(r);pp=copy.deepcopy(p);m=json.loads(rr['prompt']);u=json.loads(m[1]['content'][0]['text'])
  u['current_turn_feedback'].append(dict(error='ValueError: pick_block: layer must be null',**FLAGS));m[1]['content'][0]['text']=json.dumps(u,allow_nan=False)
  rr.update(prompt=json.dumps(m),kind='self_correction',row_id=rr['row_id'].replace('canonical','self_correction'));pp.update(kind='self_correction',row_id=rr['row_id'],synthetic_feedback=True)
  rows.append(rr);prov.append(pp)
 from datasets import Dataset,DatasetDict
 splits={sp:[r for r in rows if (int(r['episode'].split(':')[1]) in val)==(sp=='test')] for sp in ('train','test')}
 for sp,rs in splits.items():random.Random(42).shuffle(rs)
 import pyarrow as pa
 import pyarrow.parquet as pq
 ds=DatasetDict({sp:Dataset(pa.Table.from_pylist(rs),fingerprint=hashlib.sha256('\n'.join(r['row_id'] for r in rs).encode()).hexdigest()[:16]) for sp,rs in splits.items()});ds.save_to_disk(str(R/'data/rua_canonical'))
 for sp,rs in splits.items():
  with (R/'data'/f'{sp}.jsonl').open('w') as f:
   for r in rs:f.write(json.dumps(r,allow_nan=False)+'\n')
  pq.write_table(ds[sp].data.table,str(R/'data'/f'{sp}.parquet'))
 with (R/'data/row_provenance.jsonl').open('w') as f:
  for p in prov:f.write(json.dumps(p)+'\n')
 dump(R/'receipts/build_receipt.json',dict(status='canonical_built',episodes=len(selected),first_arm_each=count,train_episodes=len(train),validation_episodes=len(val),train_seeds=sorted(train),validation_seeds=sorted(val),rows={sp:len(rs) for sp,rs in splits.items()},row_kinds={sp:dict(collections.Counter(r['kind'] for r in rs)) for sp,rs in splits.items()},excluded_episodes=rejected,selected_episode_provenance=[e for e in accepted if e['seed'] in selected],schema_invalid_rows=0,unused_non_null_fields=0,park_after_first_transfer_percent=100,arm_keyed_place_yaw_percent=100,eval_seed_overlap=0,eval_scene_sha256_overlap=0,eval_image_sha256_overlap=0,train_validation_image_sha256_overlap=0,holdout_artifacts_opened=0,fresh_pool_artifacts_opened=0,recovery_rows=0,recovery_status='pending evidence decision; no fabricated recovered sensor frames',source_pins=pins,**FLAGS))
 print('BUILD',len(selected),{sp:len(rs) for sp,rs in splits.items()},flush=True)
if __name__=='__main__':main()
