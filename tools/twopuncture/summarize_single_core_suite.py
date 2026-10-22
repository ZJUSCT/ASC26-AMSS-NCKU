#!/usr/bin/env python3
"""Offline single-core CPU validation; never execute a solver or GPU query."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
from types import SimpleNamespace

from initial_data_check import INPUT,compare,digest,inspect,parse_case,write_json
from run_single_core_suite import COMMON,MINI_CHOICES,SCHEMA,SCALE_GRIDS,VARIANTS

TOLERANCES=dict(atol=1e-10,rtol=1e-8,puncture_atol=1e-9,puncture_rtol=1e-8,
                header_atol=1e-10,header_rtol=1e-10)


def require(condition,message):
    if not condition:raise ValueError(message)


def load(path):
    value=json.loads(Path(path).read_text())
    require(isinstance(value,dict),'JSON object required')
    return value


def finite(value,label):
    require(isinstance(value,(int,float)) and not isinstance(value,bool)
            and math.isfinite(value) and value>=0,'invalid '+label)
    return value


PROFILE_NAMES = ('F_of_v', 'SetMatrix_JFD', 'J_times_dv', 'Derivatives_AB3',
                 'relax (sweeps)', 'pardiso setup', 'pardiso analyze', 'pardiso factor', 'pardiso solve')

def profiles(contents, preconditioner, refresh_interval=0):
    result = {}
    for line in contents.splitlines():
        if '[Profile]' not in line:
            continue
        if re.fullmatch(r'\s*\[Profile\]\s+phase\s+seconds\s+calls\s*', line):
            continue
        match = re.fullmatch(r'\s*\[Profile\]\s+(.+?)\s+(\S+)\s*', line)
        # Most rows have calls; the aggregate "pardiso setup" does not.
        with_calls = re.fullmatch(
            r'\s*\[Profile\]\s+(.+?)\s+(\S+)\s+(\d+)(?:\s+\([^\r\n]*\))?\s*', line)
        require(match is not None or with_calls is not None, 'malformed profile row')
        if with_calls:
            name, seconds, calls = with_calls.groups()
            calls = int(calls)
        else:
            name, seconds = match.groups()
            require(name == 'pardiso setup', 'profile row lacks call count: ' + name)
            calls = None
        require(name not in result, 'duplicate profile phase: ' + name)
        result[name] = dict(seconds=finite(float(seconds), 'profile seconds'), calls=calls)
    require(set(PROFILE_NAMES).issubset(result), 'missing required profile phases')
    mini_names = {'mini setup', 'mini apply'}
    if preconditioner == 'mini':
        require(mini_names.issubset(result) and result['mini setup']['calls'] == 1
                and result['mini apply']['calls'] > 0, 'mini setup/apply profile differs')
        systems = len(re.findall(r'^\s*bicgstab:\s+itmax\s+', contents, re.M))
        refreshes = (systems-1)//refresh_interval if refresh_interval and systems else 0
        require(result['SetMatrix_JFD']['calls'] == 1+refreshes,
                'mini JFD construction count differs from refresh schedule')
        if 'mini refresh' in result or refresh_interval:
            require('mini refresh' in result and result['mini refresh']['calls'] == refreshes,
                    'mini refresh profile differs from schedule')
    else:
        require(not mini_names.intersection(result), 'non-mini run has mini profiles')
    require((result['pardiso solve']['calls'] > 0) == (preconditioner == 'pardiso'),
            'Pardiso solve count differs from selected preconditioner')
    for name in ('F_of_v', 'J_times_dv', 'Derivatives_AB3', 'SetMatrix_JFD'):
        require(result[name]['calls'] > 0, 'missing actual calls for ' + name)
    if preconditioner == 'pardiso':
        require(result['pardiso analyze']['calls'] > 0 and result['pardiso factor']['calls'] > 0,
                'Pardiso analyze/factor calls missing')
        require(not re.search(r'fall(?:ing)?\s*back|fallback|pardiso[^\r\n]*error|phase\s*(?:11|22|33)[^\r\n]*error',
                              contents, re.I), 'Pardiso fallback or phase error found')
    return result


def records(text,name):
    result=[]
    for line in text.splitlines():
        if line.startswith(name+' '):
            pairs=[p.split('=',1) for p in line[len(name)+1:].split()]
            require(all(len(p)==2 for p in pairs) and len({p[0] for p in pairs})==len(pairs),'malformed '+name)
            result.append(dict(pairs))
    return result


def one(text,name,expected):
    rows=records(text,name)
    require(len(rows)==1,'missing/duplicate '+name)
    require(all(rows[0].get(k)==str(v) for k,v in expected.items()),name+' differs')
    return rows[0]


def tail(path):return str(path).replace('\\','/').rstrip('/').split('/')[-1]


def check_cpu_jacobian(text,enabled,points,timing,required=False):
    marker=records(text,'TP_CPU_JDV_CACHE')
    prepared=records(text,'CPU_JACOBIAN_PREPARED')
    backend=records(text,'CPU_JACOBIAN_BACKEND')
    names={'CPU_Jdv_prepare','CPU_Jdv_point'}
    if required or enabled or marker:
        one(text,'TP_CPU_JDV_CACHE',dict(enabled=int(enabled)))
    if not enabled:
        require(not prepared and not backend and not names.intersection(timing),'disabled CPU J cache executed')
        return dict(enabled=False)
    options=records(text,'TP_OPTIONS')
    require(len(options)==1 and options[0].get('capabilities_cpu_jdv_cache')=='1','CPU J cache capability missing')
    systems=len(re.findall(r'^\s*bicgstab:\s+itmax\s+',text,re.M))
    require(systems>0 and len(prepared)==systems,'CPU J q must refresh for every linear system')
    for index,row in enumerate(prepared):
        require(row==dict(system=str(index+1),rows=str(points),geometry_rebuilt=str(int(index==0)),q_refreshed='1'),
                'CPU J cache refresh sequence/shape/geometry differs')
    one(text,'CPU_JACOBIAN_BACKEND',dict(backend='cpu_cached_original_formula',rows=points,nvar=1))
    require(names.issubset(timing) and timing['CPU_Jdv_prepare']['calls']==systems
            and timing['CPU_Jdv_point']['calls']==timing['J_times_dv']['calls']>0,
            'CPU J cache prepare/point counts differ')
    require(timing['CPU_Jdv_point']['seconds']<=timing['J_times_dv']['seconds']+.001,
            'CPU J point time exceeds enclosing J time')
    return dict(enabled=True,systems=systems,geometry_builds=1,q_refreshes=len(prepared),
                prepare=timing['CPU_Jdv_prepare'],point=timing['CPU_Jdv_point'])


def check_depth(text,expected,levels):
    mode=expected.get('AMSS_TP_AMG_DEPTH','legacy');limit=32 if mode=='bounded_lu' else 6
    require(mode in ('legacy','bounded_lu') and 0<len(levels)<=limit,'invalid actual hierarchy depth')
    require(not records(text,'MINIAMG_DEPTH_FAILURE'),'native reported failed hierarchy depth')
    options=records(text,'MINIAMG_DEPTH_OPTIONS')
    if not options:
        require(mode=='legacy','bounded_lu requires actual native depth marker')
        return dict(mode=mode,legacy_default_without_marker=True,levels=len(levels))
    record=one(text,'MINIAMG_DEPTH_OPTIONS',dict(mode=mode,max_levels=limit,coarse_target=512,
                                                extra_levels=max(0,len(levels)-6)))
    if mode=='bounded_lu':
        require(expected['AMSS_TP_AMG_COARSE']=='lu' and int(levels[-1]['rows'])<=512,
                'bounded_lu must use an actual <=512-row LU bottom')
        require(all(int(level['rows'])>512 for level in levels[5:-1]),
                'bounded_lu extended an already bounded legacy bottom')
    reason=record.get('stop_reason')
    if len(levels)>=6:
        require(reason==('coarse_target' if mode=='bounded_lu' else 'legacy_limit'),
                'hierarchy depth stopping reason differs')
    else:
        require(reason in ('min_coarse_size','insufficient_coarsening'),'invalid early hierarchy stop')
    return dict(mode=mode,levels=len(levels),options=record)


def check_rap(text,expected,levels,refreshes):
    mode=expected['AMSS_TP_AMG_RAP'];option=records(text,'MINIAMG_RAP_OPTIONS')
    totals=records(text,'MINIAMG_COMPLEXITY');details=records(text,'MINIAMG_COMPLEXITY_LEVEL')
    work=records(text,'MINIAMG_RAP_WORK')
    if not option:
        require(mode=='sort' and not totals and not details and not work,'SPA requires actual native RAP/complexity markers')
        return dict(mode='sort',legacy_default_without_marker=True)
    one(text,'MINIAMG_RAP_OPTIONS',dict(mode=mode,sum_order='csr_traversal' if mode=='spa' else 'value_sorted',
                                      drop_tolerance=0,column_order='sorted'))
    count=len(levels)
    require(len(totals)==1+refreshes and len(details)==count*len(totals),'complexity setup/refresh count differs')
    for batch,total in enumerate(totals):
        phase='setup' if batch==0 else 'refresh';group=details[batch*count:(batch+1)*count]
        require(total['phase']==phase and int(total['levels'])==count,'complexity phase/level count differs')
        for index,level in enumerate(group):
            require(level['phase']==phase and level['level']==str(index)
                    and int(level['rows'])==int(levels[index]['rows'])
                    and level['coarsest']==str(int(index==count-1)),'complexity level structure differs')
            require(int(level['nnz'])>=int(level['rows']) and int(level['p_nnz'])>=0 and int(level['r_nnz'])>=0,
                    'invalid complexity nonzero counts')
            if index==count-1:require(level['p_nnz']=='0' and level['r_nnz']=='0','coarsest transfer operators must be empty')
            if batch==0:require(level['nnz']==levels[index]['nnz'],'setup complexity differs from actual hierarchy')
        rows=sum(int(v['rows']) for v in group);nnz=sum(int(v['nnz']) for v in group)
        require(int(total['total_rows'])==rows and int(total['total_nnz'])==nnz
                and math.isclose(float(total['grid_complexity']),rows/int(group[0]['rows']),rel_tol=1e-13)
                and math.isclose(float(total['operator_complexity']),nnz/int(group[0]['nnz']),rel_tol=1e-13),
                'complexity aggregate differs')
    if mode=='sort':require(not work,'sort run emitted SPA work')
    else:
        require(len(work)==(count-1)*len(totals),'SPA layer work count differs')
        for batch in range(len(totals)):
            group=details[batch*count:(batch+1)*count]
            for index in range(count-1):
                actual=work[batch*(count-1)+index];fine,coarse=group[index:index+2]
                require(all(actual.get(k)==str(v) for k,v in dict(mode='spa',input_rows=fine['rows'],
                    coarse_rows=coarse['rows'],input_nnz=fine['nnz'],output_nnz=coarse['nnz'],
                    accumulator_columns=coarse['rows'],dropped=0).items())
                    and int(actual['products'])>=int(actual['output_nnz']),'SPA actual work/structure differs')
    return dict(mode=mode,options=option,complexity=totals,levels=details,work=work)


def check_monitor(monitor,run,manifest,env):
    require(monitor['returncode']==0 and monitor['errors']==[],'monitor/benchmark failed')
    require(monitor['dependencies']==manifest['dependencies'],'native dependencies changed')
    require(all(c==dict(terminated_pids=[],issues=[]) for c in monitor['cleanup'].values()),'native cleanup required')
    require(monitor['expected_environment']==env,'controller environment differs')
    expected_pid=run['pid']; identities={}; observed=0; loads=[];ticks=[];native_ticks=[];uids=set();memory=[]
    for sample in monitor['samples']:
        require(sample['errors']==[],'sampler recorded errors')
        if 'controller_affinity' in manifest:
            require(sample.get('controller_affinity')==manifest['controller_affinity'],'controller CPU affinity differs')
        require(len(sample['cpu_loadavg'])==3,'CPU load missing')
        loads.append([finite(x,'CPU load') for x in sample['cpu_loadavg']])
        counters=sample['cpu_ticks']
        require(set(counters)=={'cpu0','cpu52'} and all(len(v)>=8 and all(isinstance(x,int) and x>=0 for x in v) for v in counters.values()),
                'CPU/SMT counters missing or malformed')
        ticks.append(counters)
        for entry in sample['native']:
            proof=entry['ownership']
            uids.add(proof['uid'])
            require(proof['pid']==expected_pid and proof['launcher_pid']==monitor['launcher_pid']
                    and proof['kind']=='frozen_solver_descendant_pidfd' and proof['pidfd']>=0
                    and proof['uid']==manifest['uid'],
                    'native process identity differs')
            require(proof['executable']==manifest['executable']
                    and proof['executable_sha256']==manifest['executable_sha256'],'native executable proof differs')
            chain=proof['ancestry']
            require(len(chain)>=2 and chain[0]['pid']==expected_pid and chain[-1]['pid']==monitor['launcher_pid']
                    and proof['starttime']==chain[0]['starttime']
                    and all(a['ppid']==b['pid'] for a,b in zip(chain,chain[1:]))
                    and len({c['pid'] for c in chain})==len(chain),'native ancestry incomplete')
            for state in chain:
                require(state['pid'] not in identities or identities[state['pid']]==state['starttime'],'PID identity changed')
                identities[state['pid']]=state['starttime']
            threads=entry['thread_affinities']
            require(str(expected_pid) in threads and all(mask==[0] for mask in threads.values()),'a native thread exceeded CPU 0')
            if manifest.get('cpu_jacobian_cache_contract')==1:
                require(len(threads)==1,'new single-core candidate created multiple native threads')
            require(entry['environment']==env,'observed native environment differs')
            native_ticks.append([finite(entry['process_cpu_ticks'][k],k) for k in ('utime','stime')])
            if 'memory_kib' in entry:
                value=entry['memory_kib']
                require(set(value)=={'rss_kib','hwm_kib'} and all(type(x) is int and x>=0 for x in value.values())
                        and value['rss_kib']<=value['hwm_kib'],'invalid native RSS/high-water memory counters')
                memory.append(value)
            observed+=1
    require(observed>0,'no live verified native CPU sample; cannot claim single-core execution')
    require(bool(loads),'CPU load sampling missing')
    require(len(uids)==1,'native UID changed')
    require(all(all(b[i]>=a[i] for i in range(2)) for a,b in zip(native_ticks,native_ticks[1:])),
            'native CPU counters reversed')
    busy={}
    for cpu in ('cpu0','cpu52'):
        require(all(all(b[cpu][i]>=a[cpu][i] for i in range(8)) for a,b in zip(ticks,ticks[1:])),
                'CPU counters reversed')
        delta=[ticks[-1][cpu][i]-ticks[0][cpu][i] for i in range(8)]
        total=sum(delta);busy[cpu]=100*(total-delta[3]-delta[4])/total if total else None
    return dict(native_samples=observed,samples=len(loads),
        loadavg_min=[min(v[i] for v in loads) for i in range(3)],
        loadavg_max=[max(v[i] for v in loads) for i in range(3)],
        sampled_cpu_busy_percent=busy,
        controller_affinity=manifest.get('controller_affinity'),
        sampled_native_cpu_seconds=(sum(native_ticks[-1])-sum(native_ticks[0]))/manifest['cpu_clock_ticks'],
        memory=dict(samples=len(memory),max_sampled_rss_kib=max(v['rss_kib'] for v in memory),
                    max_observed_hwm_kib=max(v['hwm_kib'] for v in memory)) if memory else None,
        note='CPU time covers sampled native endpoints only; SMT sibling52 is not reserved. '
             'Optional memory is sampled /proc VmRSS/VmHWM, not a guaranteed final whole-run peak.')


def inspect_run(directory,monitor,manifest,require_pass=True):
    directory=Path(directory);run=load(directory/'run.json')
    variant=monitor['variant'];grid=monitor['grid'];precond,mode=VARIANTS[variant]
    require(variant in manifest['variants'] and grid in manifest['grids'],'undeclared grid/variant')
    require(monitor['schema']==SCHEMA and (not require_pass or monitor['passed'] is True),'monitor not complete')
    require(directory.name==monitor['attempt']==tail(monitor['directory'])
            ==f"{grid}_{variant}_r{monitor['repeat']}",'relocated run binding differs')
    require(run['passed'] is True and run['returncode']==0 and run['timed_out'] is False,'native/oracle run failed')
    require(finite(run['wall_seconds'],'wall')>0,'nonpositive native wall')
    require(run['executable']==manifest['executable'] and run['executable_sha256']==manifest['executable_sha256']
            and run['host']==manifest['host'],'native binary/host differs')
    require(run['cpu_affinity']==[0] and run['clean_solver_environment'] is True,'native CPU/clean environment differs')
    expected=dict(COMMON,AMSS_TP_CPU_TRANSFORM=mode,
        AMSS_TP_AMG_CPU_FUSION='1' if precond=='mini' else '0',LD_LIBRARY_PATH=':'.join(manifest['library_paths']))
    if precond=='mini':expected.update(manifest['mini_environment'])
    if variant.endswith('_jcache'):expected['AMSS_TP_CPU_JDV_CACHE']='1'
    require(run['recorded_environment']==expected,'recorded native environment differs')
    native_args=['--preconditioner='+precond,'--backend=cpu','--spectral-backend=cpu']
    require(run['command']==[manifest['executable'],*native_args] and run['solver_arguments']==native_args,
            'native command/backend differs or MPI launcher used')
    command=monitor['command']
    for flag,value in (('--exe',manifest['executable']),('--oracle',manifest['oracle']),
                       ('--output',monitor['directory']),('--threads','1'),('--cpus','0')):
        require(command.count(flag)==1 and command[command.index(flag)+1]==value,'controller command binding differs: '+flag)
    checked=inspect(directory)
    require(checked['passed'],'initial-data physical validation failed: '+str(checked['errors']))
    require(checked['case_sha256']==manifest['cases'][grid]['sha256'],'input hash differs')
    require(list(checked['ansorg']['shape'])==manifest['cases'][grid]['shape'],'grid differs')
    saved=run['validation']
    require(saved['passed'] is True and saved['case_sha256']==checked['case_sha256']
            and all(saved[k]['sha256']==checked[k]['sha256'] for k in ('ansorg','punctures')),'saved output binding differs')
    oracle=load(directory/'oracle.json');params=checked['parameters']
    require(oracle==run['oracle'] and oracle.get('oracle')=='original_TwoPunctures_F_of_v'
            and all(oracle.get(k) is True for k in ('passed','finite','residual_passed','mass_passed')),
            'original independent oracle missing/failed')
    require(oracle['grid']==list(checked['ansorg']['shape']) and oracle['points']==checked['ansorg']['count']
            and oracle['newton_tolerance']==params['Newtontol'] and oracle['adm_tolerance']==params['admtol'],
            'oracle dimensions/tolerances differ')
    residual=finite(oracle['max_abs_scaled_residual'],'original residual')
    mass=max(finite(oracle[k],k) for k in ('mass_error_plus','mass_error_minus'))
    required=params['mp']<0 or params['mm']<0
    require(residual<=params['Newtontol'] and oracle['mass_target_required'] is required
            and (not required or mass<=params['admtol']),'original residual/ADM exceeds unchanged tolerance')
    binding=run['oracle_verification']
    require(binding['returncode']==0 and binding['executable_sha256']==manifest['oracle_sha256']
            and binding['case_sha256']==checked['case_sha256'] and binding['ansorg_sha256']==checked['ansorg']['sha256'],
            'original oracle binding differs')
    text=(directory/'solver.log').read_text(errors='replace')
    require(not re.search(r'^\s*(?:CUDA_[A-Z_]+|MINIAMG_CUDA_[A-Z_]+|OFFICIAL_HYPRE_[A-Z_]+)\b',text,re.M),
            'GPU/MPI backend execution marker forbidden')
    one(text,'TP_OPTIONS',dict(preconditioner=precond,backend='cpu',spectral_backend='cpu',check_only=0,
        preconditioner_source='cli',backend_source='cli',spectral_source='cli'))
    one(text,'TP_CPU_TRANSFORM',dict(mode=mode))
    finish=records(text,'TP_CPU_REFERENCE_FINISH')
    if mode=='fftw':
        require(len(finish)==1,'FFTW lacks unique original-operator finishing check')
        record=finish[0]
        require(record.get('residual_backend')=='direct' and record.get('jacobian_backend')=='fftw'
                and int(record['max_steps'])==min(int(params['Newtonmaxit']),3),'FFTW reference finishing policy differs')
        before=finite(float(record['before']),'reference residual before finishing')
        after=finite(float(record['after']),'reference residual after finishing')
        require(record['correction']==str(int(before>params['Newtontol']))
                and after<=params['Newtontol'],'FFTW reference correction/accuracy differs')
    else:require(not finish,'direct mode unexpectedly used FFTW finishing policy')
    one(text,'TP_GPU_JDV',dict(enabled=0));one(text,'TP_INTERPOLATION',dict(mode='weights'))
    observed=checked['log']['observed_backends']
    require(observed.get('preconditioner','').startswith(precond) and observed.get('spectral_backend')=='cpu',
            'actual native preconditioner/spectral backend differs')
    interval=int(expected['AMSS_TP_AMG_REFRESH_INTERVAL'])
    timing=profiles(text,precond,interval)
    require(timing.get('PunctEval',{}).get('calls',0)>0,'weights interpolation was not executed')
    require(not {'GPU_Jdv','GPU_Jdv_prepare'}.intersection(timing),'GPU Jacobian phases forbidden')
    cpu_jacobian=check_cpu_jacobian(text,variant.endswith('_jcache'),checked['ansorg']['count'],timing,
                                   required=manifest.get('cpu_jacobian_cache_contract')==1)
    level_info=None
    if precond=='mini':
        mode_cpu=expected['AMSS_TP_AMG_CPU_MODE'];setup=expected['AMSS_TP_AMG_SETUP_MODE'];bottom=expected['AMSS_TP_AMG_COARSE']
        one(text,'MINIAMG_CPU_OPTIONS',dict(cpu_mode=mode_cpu,setup_mode=setup,coarse=bottom,max_threads=1))
        one(text,'MINIAMG_SETUP_OPTIONS',dict(setup_mode=setup,coarse=bottom,max_threads=1))
        one(text,'MINIAMG_CYCLE_OPTIONS',dict(cycles=expected['AMSS_TP_AMG_CYCLES'],zero_guess=1,backend='cpu'))
        one(text,'MINIAMG_CPU_OPTIMIZATION',dict(fusion=expected['AMSS_TP_AMG_CPU_FUSION'],profile=0))
        one(text,'TP_MINI_REFRESH',dict(interval=interval))
        policy=expected['AMSS_TP_AMG_CPU_COLOR_POLICY'];wide=policy=='wide'
        one(text,'MINIAMG_CPU_COLOR_POLICY',dict(policy=policy,min_rows=4096,
            min_rows_per_color=128 if wide else 256,min_nnz_per_color=8192 if wide else 16384))
        levels=records(text,'MINIAMG_LEVEL');require(bool(levels),'missing mini hierarchy')
        actual_multicolor=False
        for index,level in enumerate(levels):
            n=int(level['rows']);nnz=int(level['nnz'])
            require(level['level']==str(index) and n>0 and nnz>=n,'invalid mini hierarchy')
            require(n==checked['ansorg']['count'] if index==0 else n<int(levels[index-1]['rows']),
                    'mini hierarchy does not coarsen')
            last=index==len(levels)-1;colored=False
            if mode_cpu=='serial':require(level['colors']=='not_built','serial unexpectedly built colors')
            else:
                colors=int(level['colors']);require(0<colors<=n,'invalid colors')
                colored=not last and n>=4096 and n>=(128 if wide else 256)*colors and nnz>=(8192 if wide else 16384)*colors
            lu=last and bottom=='lu';require(not lu or n<=512,'coarse LU size exceeds 512')
            require(level['smoother']==('lu' if lu else 'multicolor' if colored else 'lexicographic_gs'),
                    'actual mini smoother differs')
            require(level['parallel_vectors']==str(int(not last and mode_cpu=='multicolor' and n>=4096 and nnz>=16384)),
                    'actual vector loop mode differs')
            actual_multicolor|=colored
        one(text,'MINIAMG_BACKEND',dict(backend='cpu_multicolor_gs' if actual_multicolor else 'cpu_lexicographic_gs'))
        systems=len(re.findall(r'^\s*bicgstab:\s+itmax\s+',text,re.M));matrices=records(text,'MINIAMG_MATRIX')
        require(len(matrices)==systems and systems>0,'mini system/matrix count differs')
        for index,record in enumerate(matrices):
            action='setup' if index==0 else 'refresh' if interval and index%interval==0 else 'reuse'
            require(record.get('system')==str(index+1) and record.get('action')==action,'mini refresh schedule differs')
        apply=timing['mini apply'];points=checked['ansorg']['count']
        level_info=dict(levels=levels,operator_complexity=sum(int(v['nnz']) for v in levels)/int(levels[0]['nnz']),
            total_hierarchy_rows=sum(int(v['rows']) for v in levels),
            apply_seconds_per_call=apply['seconds']/apply['calls'],
            apply_seconds_per_call_point=apply['seconds']/apply['calls']/points)
        level_info['rap']=check_rap(text,expected,levels,(systems-1)//interval if interval else 0)
        level_info['depth']=check_depth(text,expected,levels)
    else:
        require(not records(text,'MINIAMG_BACKEND') and not records(text,'MINIAMG_LEVEL'),
                'Pardiso executed mini backend')
    telemetry=check_monitor(monitor,run,manifest,expected)
    return dict(grid=grid,variant=variant,repeat=monitor['repeat'],sequence=monitor['sequence'],
        points=checked['ansorg']['count'],wall_seconds=run['wall_seconds'],residual=residual,max_adm_error=mass,
        profiles=timing,mini_hierarchy=level_info,reference_finish=finish,telemetry=telemetry,cpu_jacobian=cpu_jacobian)


def summarize(root):
    root=Path(root);result=dict(schema=SCHEMA,passed=False,performance_valid=False,errors=[],runs=[],
        comparisons=[],statistics={},caveats=[
            'CPU 0 affinity does not reserve the core; shared CPU/memory pressure can affect timings.',
            'Reported wall time is the native initial-data process; original oracle and controller overhead are excluded.',
            'Pardiso comparison uses this repository\'s per-system numeric factorization policy; alternative Pardiso reuse policies are not tested.',
            'Per-cycle near-linear cost does not establish linear end-to-end complexity or grid convergence.'])
    try:
        manifest=load(root/'suite.json');result['manifest']=manifest
        require(manifest['schema']==SCHEMA and manifest['cpu_affinity']==[0] and manifest['threads']==1,'resource/schema differs')
        require(manifest['phase'] in ('probe','formal','scaling'),'unknown suite phase')
        if 'controller_affinity' in manifest:
            affinity=manifest['controller_affinity']
            require(isinstance(affinity,list) and len(affinity)==1 and type(affinity[0]) is int
                    and affinity[0]>=0 and affinity[0] not in (0,52),'controller must avoid CPU0 and its SMT sibling52')
        require(manifest['cpu0_smt_siblings']=='0,52' and finite(manifest['cpu_clock_ticks'],'CPU clock ticks')>0,
                'CPU0/SMT topology or clock tick frequency differs')
        require(manifest['common_environment']==COMMON,'common environment differs')
        require('cpu_jacobian_cache_contract' not in manifest or manifest['cpu_jacobian_cache_contract']==1,
                'unknown CPU J cache evidence contract')
        require(all(k in MINI_CHOICES and v in MINI_CHOICES[k] for k,v in manifest['mini_environment'].items()),
                'unknown private mini options')
        require(manifest['mini_environment'].get('AMSS_TP_AMG_DEPTH')!='bounded_lu'
                or manifest['mini_environment'].get('AMSS_TP_AMG_COARSE',COMMON['AMSS_TP_AMG_COARSE'])=='lu',
                'bounded_lu depth requires coarse=lu')
        require(manifest['repeats']>0 and bool(manifest['variants']) and len(set(manifest['variants']))==len(manifest['variants'])
                and all(v in VARIANTS for v in manifest['variants']),'invalid variants/repeats')
        require(bool(manifest['grids']) and all(g in ('production',*SCALE_GRIDS) for g in manifest['grids'])
                and len(set(manifest['grids']))==len(manifest['grids']) and set(manifest['cases'])==set(manifest['grids']),
                'grid manifest differs')
        require(not (root/'.suite-lock').exists(),'suite still running')
        linked=manifest['dependencies']['linked'];dispatch=manifest['dependencies']['mkl_dispatch']
        require(linked and dispatch,'dependency freeze missing')
        require(not any(name.lower().startswith(('libmpi','libcuda','libcufft','libcublas','libcusparse',
                    'libcusolver','libcurand','libhypre')) for name in linked),'GPU/MPI/HYPRE linked dependency forbidden')
        require(all(any(name.startswith(prefix) for name in linked) for prefix in ('libfftw3.so','libmkl_rt.so')),
                'same CPU binary lacks FFTW/MKL')
        require(all(re.fullmatch(r'[0-9a-f]{64}',v['sha256']) for v in linked.values())
                and all(re.fullmatch(r'[0-9a-f]{64}',v) for v in dispatch.values()),'dependency SHA malformed')
        if manifest['phase']=='formal':require(manifest['grids']==['production'] and manifest['repeats']==5,'formal schedule differs')
        if manifest['phase']=='scaling':require(all(g in SCALE_GRIDS for g in manifest['grids']) and manifest['repeats']==3,'scaling schedule differs')
        for grid,case in manifest['cases'].items():
            path=root/'cases'/case['file'];params=parse_case(path)
            require(digest(path)==case['sha256'] and params==case['parameters'],'case artifact differs')
            require({k:v for k,v in params.items() if k not in ('nA','nB','nphi')}=={
                k:v for k,v in manifest['source_parameters'].items() if k not in ('nA','nB','nphi')},
                'scaling changed physics/tolerances')
            require(case['shape']==([50,50,26] if grid=='production' else list(SCALE_GRIDS[grid])),
                    'scaling aspect-ratio family differs')
            if grid=='production':require(case['sha256']==manifest['source_case_sha256'],'production input is not byte-identical')
        expected=[f'{g}_{v}_r{r}' for g in manifest['grids'] for r in range(1,manifest['repeats']+1)
                  for v in (manifest['variants'] if r%2 else list(reversed(manifest['variants'])))]
        completion=load(root/'completion.json')
        require(completion['completed']==expected and completion['expected']==len(expected) and completion['failures']==[],
                'incomplete/failed suite cannot be reported as complete')
        found={p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r'.+_r\d+',p.name)}
        require(found==set(expected),'missing/extra run directories')
        monitors={p.stem for p in (root/'monitor').glob('*_r*.json')}
        require(monitors==set(expected),'missing/extra attempt monitors; cannot hide an unsuccessful launch')
        for index,name in enumerate(expected):
            try:
                record=inspect_run(root/name,load(root/'monitor'/(name+'.json')),manifest)
                require(record['sequence']==index+1,'alternating execution order differs')
                result['runs'].append(record)
            except (OSError,ValueError,KeyError,TypeError,IndexError) as error:result['errors'].append(name+': '+str(error))
        for grid in manifest['grids']:
            for variant in manifest['variants']:
                group=[r for r in result['runs'] if r['grid']==grid and r['variant']==variant]
                require(len(group)==manifest['repeats'],'verified group incomplete')
                times=[r['wall_seconds'] for r in group]
                result['statistics'][grid+'/'+variant]=dict(count=len(times),seconds=times,
                    median_seconds=statistics.median(times),range_seconds=[min(times),max(times)])
            reference=next((v for v in ('pardiso_direct','pardiso_fftw','pardiso_fftw_jcache')
                            if v in manifest['variants']),None)
            require(reference in manifest['variants'],'Pardiso field reference missing')
            for repeat in range(1,manifest['repeats']+1):
                for variant in manifest['variants']:
                    if variant==reference:continue
                    checked=compare(SimpleNamespace(reference=root/f'{grid}_{reference}_r{repeat}',
                        candidate=root/f'{grid}_{variant}_r{repeat}',require_oracle=True,**TOLERANCES))
                    require(checked['passed'],'full-field/header/puncture comparison failed: '+str(checked['errors']))
                    result['comparisons'].append(dict(grid=grid,repeat=repeat,variant=variant,
                        reference=reference,field=checked['spectral_values'],header=checked['ansorg_header'],punctures=checked['puncture_parameters']))
        result['paired']=[]
        for grid in manifest['grids']:
            for mode in ('direct','fftw','fftw_jcache'):
                mini='mini_'+mode;pardiso='pardiso_'+mode
                if mini not in manifest['variants']:continue
                require(pardiso in manifest['variants'],'mini lacks matched Pardiso mode')
                a=result['statistics'][grid+'/'+mini];b=result['statistics'][grid+'/'+pardiso]
                ratios=[p/m for p,m in zip(b['seconds'],a['seconds'])]
                result['paired'].append(dict(grid=grid,transform=VARIANTS[mini][1],cpu_jdv_cache=mode.endswith('_jcache'),
                    definition='Pardiso/mini; >1 means mini faster',
                    ratios=ratios,mini_wins=sum(v>1 for v in ratios),pardiso_wins=sum(v<1 for v in ratios),
                    median_paired_ratio=statistics.median(ratios),ratio_range=[min(ratios),max(ratios)],
                    ratio_of_medians=b['median_seconds']/a['median_seconds']))
        result['cache_ablation']=[]
        for grid in manifest['grids']:
            for precond in ('mini','pardiso'):
                off=precond+'_fftw';on=off+'_jcache'
                if not {off,on}.issubset(manifest['variants']):continue
                a=result['statistics'][grid+'/'+off];b=result['statistics'][grid+'/'+on]
                ratios=[x/y for x,y in zip(a['seconds'],b['seconds'])]
                result['cache_ablation'].append(dict(grid=grid,preconditioner=precond,
                    definition='cache off/on; >1 means cache faster',ratios=ratios,
                    cache_wins=sum(v>1 for v in ratios),ratio_of_medians=a['median_seconds']/b['median_seconds']))
        result['passed']=not result['errors'];result['performance_valid']=result['passed']
    except (OSError,ValueError,KeyError,TypeError,IndexError,ZeroDivisionError) as error:result['errors'].append(str(error))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():parser.error('use a new summary output path')
    result=summarize(args.root);write_json(args.output,result)
    print(json.dumps(dict(passed=result['passed'],errors=result['errors'])))
    raise SystemExit(0 if result['passed'] else 1)
