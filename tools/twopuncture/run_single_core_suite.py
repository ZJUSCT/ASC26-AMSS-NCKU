#!/usr/bin/env python3
"""CPU-only direct/FFTW initial-data comparisons; never launch MPI or evolution."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from initial_data_check import INPUT, check_native, digest, parse_case, write_json
from profile_process_ownership import ProfileProcessOwnership

SCHEMA='single_core_fftw_v1'
VARIANTS={name:(precond,mode) for precond in ('mini','pardiso') for mode in ('direct','fftw')
          for name in (precond+'_'+mode,)}
DEFAULT_VARIANTS=list(VARIANTS)
VARIANTS.update({p+'_fftw_jcache':(p,'fftw') for p in ('mini','pardiso')})
SCALE_GRIDS={'32x32x16':(32,32,16),'40x40x20':(40,40,20),
             '48x48x24':(48,48,24),'64x64x32':(64,64,32)}
COMMON=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    MKL_NUM_THREADS='1',OMP_PROC_BIND='FALSE',OMP_PLACES='cores',OMP_DYNAMIC='FALSE',OMP_THREAD_LIMIT='1',
    OMP_MAX_ACTIVE_LEVELS='1',MKL_THREADING_LAYER='GNU',MKL_INTERFACE_LAYER='LP64',MKL_DYNAMIC='FALSE',
    AMSS_TP_GPU_JDV='0',AMSS_TP_INTERPOLATION='weights',AMSS_TP_AMG_CPU_MODE='serial',
    AMSS_TP_AMG_SETUP_MODE='omp',AMSS_TP_AMG_COARSE='lu',AMSS_TP_AMG_CPU_PROFILE='0',
    AMSS_TP_AMG_CYCLES='2',AMSS_TP_AMG_CPU_COLOR_POLICY='conservative',AMSS_TP_AMG_REFRESH_INTERVAL='0',
    AMSS_TP_AMG_RAP='sort')
PREFIXES=('AMSS_TP_','TP_','OMP_','MKL_','CUDA_','HYPRE_','GOMP_','OMPI_','PMI_','PMIX_',
          'UCX_','CUBLAS_','CUSPARSE_','NVIDIA_')
MINI_CHOICES=dict(AMSS_TP_AMG_CPU_MODE={'serial','multicolor'},AMSS_TP_AMG_SETUP_MODE={'legacy','omp'},
    AMSS_TP_AMG_COARSE={'gs','lu'},AMSS_TP_AMG_CYCLES={'1','2','4'},
    AMSS_TP_AMG_CPU_COLOR_POLICY={'conservative','wide'},AMSS_TP_AMG_CPU_FUSION={'0','1'},
    AMSS_TP_AMG_REFRESH_INTERVAL={'0','1','4','8'},AMSS_TP_AMG_RAP={'sort','spa'},
    AMSS_TP_AMG_DEPTH={'legacy','bounded_lu'})


def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def environment(variant,libraries,mini_environment=None):
    env={k:v for k,v in os.environ.items() if not k.startswith(PREFIXES+('LD_',))
         and k!='OPENBLAS_NUM_THREADS'}
    precond,mode=VARIANTS[variant]
    env.update(COMMON,LD_LIBRARY_PATH=':'.join(map(str,libraries)),
        AMSS_TP_CPU_TRANSFORM=mode,AMSS_TP_AMG_CPU_FUSION='1' if precond=='mini' else '0')
    if precond=='mini':env.update(mini_environment or {})
    if variant.endswith('_jcache'):env['AMSS_TP_CPU_JDV_CACHE']='1'
    return env


def selected_environment(env):
    return {k:v for k,v in env.items() if k.startswith(PREFIXES)
            or k in ('LD_LIBRARY_PATH','OPENBLAS_NUM_THREADS')}


def dependencies(exe,env,libraries):
    result=subprocess.run(['ldd',str(exe)],env=env,capture_output=True,text=True,check=True,timeout=60)
    records={}
    for line in result.stdout.splitlines():
        match=re.fullmatch(r'\s*(\S+)\s+=>\s+(/\S+)\s+\(0x[0-9a-fA-F]+\)\s*',line)
        direct=re.fullmatch(r'\s*(/\S+)\s+\(0x[0-9a-fA-F]+\)\s*',line)
        if match:name,path=match.groups()
        elif direct:path=direct[1];name=Path(path).name
        elif re.fullmatch(r'\s*linux-vdso\.so\.\d+\s+\(0x[0-9a-fA-F]+\)\s*',line):continue
        else:raise ValueError('unresolved/unrecognized dependency: '+line)
        path=Path(path).resolve(strict=True)
        records[name]=dict(path=str(path),sha256=digest(path))
    if any(name.lower().startswith(('libmpi','libcuda','libcufft','libcublas','libcusparse',
            'libcusolver','libcurand','libhypre')) for name in records):
        raise ValueError('CPU-only build must not link MPI, CUDA or HYPRE')
    if not all(any(name.startswith(prefix) for name in records) for prefix in ('libfftw3.so','libmkl_rt.so')):
        raise ValueError('same native binary must link serial FFTW and MKL')
    dispatch={}
    for library in libraries:
        for path in Path(library).glob('libmkl*.so*'):
            actual=path.resolve(strict=True)
            if actual.is_file() and str(actual) not in dispatch:dispatch[str(actual)]=digest(actual)
    if not dispatch:raise ValueError('explicit MKL dispatch library directory required')
    return dict(linked=records,mkl_dispatch=dispatch)


def prepare_cases(source,directory,names):
    directory.mkdir(exist_ok=False)
    base=parse_case(source); text=source.read_text()
    records={}
    for name in names:
        grid=tuple(int(base[k]) for k in ('nA','nB','nphi')) if name=='production' else SCALE_GRIDS[name]
        if name=='production' and grid!=(50,50,26):raise ValueError('production case must remain 50x50x26')
        path=directory/(name+'.par')
        if name=='production':shutil.copyfile(source,path)
        else:
            changed=text
            for key,value in zip(('nA','nB','nphi'),grid):
                changed,count=re.subn(r'(?m)^(\s*ABE::'+key+r'\s*=\s*)[^\s#]+',
                    lambda m:m[1]+str(value),changed)
                if count!=1:raise ValueError('missing/duplicate dimension '+key)
            path.write_text(changed)
        params=parse_case(path)
        if {k:v for k,v in params.items() if k not in ('nA','nB','nphi')}!={
                k:v for k,v in base.items() if k not in ('nA','nB','nphi')}:
            raise ValueError('scaling case changed physical parameters/tolerances')
        records[name]=dict(file=path.name,shape=list(grid),points=math.prod(grid),sha256=digest(path),parameters=params)
    return records


def cpu_ticks():
    counters={}
    for line in Path('/proc/stat').read_text().splitlines():
        values=line.split()
        if values and values[0] in ('cpu0','cpu52'):counters[values[0]]=[int(v) for v in values[1:]]
    if set(counters)!={'cpu0','cpu52'}:raise ValueError('CPU0/SMT sibling52 counters unavailable')
    return counters


def memory_status(text):
    """Return optional Linux process memory counters, always in KiB."""
    values={key:int(value) for key,value in re.findall(r'^(VmRSS|VmHWM):\s+(\d+)\s+kB\s*$',text,re.M)}
    # An exiting process can lose its mm between the ownership check and read.
    # Missing counters never substitute for a successful native observation.
    return dict(rss_kib=values['VmRSS'],hwm_kib=values['VmHWM']) if len(values)==2 else None


def native_sample(process,owner,oracle_owner,exe,oracle):
    record=dict(utc=utc(),monotonic_seconds=time.monotonic(),cpu_loadavg=list(os.getloadavg()),
                cpu_ticks=cpu_ticks(),controller_affinity=sorted(os.sched_getaffinity(0)),native=[],oracle=[],errors=[])
    children=Path(f'/proc/{process.pid}/task/{process.pid}/children')
    try:pids=[int(x) for x in children.read_text().split()]
    except FileNotFoundError:return record
    for pid in pids:
        try:actual=os.readlink(f'/proc/{pid}/exe')
        except FileNotFoundError:continue
        target=owner if actual==str(exe) else oracle_owner if actual==str(oracle) else None
        if target is None:
            # Before exec, the child may briefly still be Python. It is never
            # counted as a solver observation and cannot satisfy completion.
            continue
        proof=target.check(pid,process)
        if proof is None:
            if not Path(f'/proc/{pid}').exists():continue
            raise ValueError('unverified owned native child '+str(pid))
        try:
            threads={}
            for item in Path(f'/proc/{pid}/task').iterdir():
                try:threads[item.name]=sorted(os.sched_getaffinity(int(item.name)))
                except ProcessLookupError:continue
            data=Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
            env={}
            for item in data:
                key,sep,value=item.partition(b'=')
                if sep:env[key.decode()]=value.decode(errors='replace')
            stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            if int(stat[19])!=proof['starttime']:raise ValueError('native identity changed during CPU accounting')
            memory=memory_status(Path(f'/proc/{pid}/status').read_text())
        except (FileNotFoundError,ProcessLookupError):continue
        if str(pid) not in threads:continue
        entry=dict(ownership=proof,thread_affinities=threads,environment=selected_environment(env),
                   process_cpu_ticks=dict(utime=int(stat[11]),stime=int(stat[12])))
        if memory is not None:entry['memory_kib']=memory
        if any(cpus!=[0] for cpus in threads.values()):raise ValueError('native thread exceeded CPU 0 affinity')
        if env.get('CUDA_VISIBLE_DEVICES')!='' or any(env.get(k)!='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):
            raise ValueError('native child GPU visibility/thread count differs')
        record['native' if target is owner else 'oracle'].append(entry)
    return record


def pause_launcher(process,fd):
    """Prevent the owned benchmark from spawning an oracle during final cleanup."""
    if process is None or process.poll() is not None:return False
    try:
        if fd is None:process.send_signal(signal.SIGSTOP)
        else:signal.pidfd_send_signal(fd,signal.SIGSTOP,None,0)
    except ProcessLookupError:return False
    deadline=time.monotonic()+1
    while process.poll() is None:
        try:state=Path(f'/proc/{process.pid}/stat').read_text().rsplit(')',1)[1].split()[0]
        except FileNotFoundError:state=None
        if state in ('T','t'):return True
        if time.monotonic()>=deadline:raise TimeoutError('owned benchmark did not stop before child cleanup')
        time.sleep(.01)
    return False


def terminate(process,fd,resume=False):
    if process is None:return
    if process.poll() is None:
        if fd is None:
            # pidfd_open failed before the first observation. Popen still owns
            # this unreaped direct child; never signal an inferred process group.
            process.terminate()
            if resume:
                try:process.send_signal(signal.SIGCONT)
                except ProcessLookupError:pass
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill();process.wait(timeout=5)
            return
        try:signal.pidfd_send_signal(fd,signal.SIGTERM,None,0)
        except ProcessLookupError:pass
        if resume:
            try:signal.pidfd_send_signal(fd,signal.SIGCONT,None,0)
            except ProcessLookupError:pass
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:signal.pidfd_send_signal(fd,signal.SIGKILL,None,0)
            except ProcessLookupError:pass
            process.wait(timeout=5)


def run_attempt(args,root,grid,variant,repeat,sequence,manifest):
    name=f'{grid}_{variant}_r{repeat}'
    directory=root/name
    # benchmark.py owns this new native output directory, so monitor evidence
    # lives alongside it and survives a launch failure before its creation.
    monitor_path=root/'monitor'/f'{name}.json'
    config=environment(variant,args.library_path,manifest['mini_environment'])
    native=[f'--preconditioner={VARIANTS[variant][0]}','--backend=cpu','--spectral-backend=cpu']
    command=[sys.executable,str(Path(__file__).with_name('benchmark.py')),
        '--exe',str(args.exe),'--oracle',str(args.oracle),'--case',str(root/'cases'/manifest['cases'][grid]['file']),
        '--output',str(directory),'--threads','1','--cpus','0','--timeout',str(args.timeout)]
    for key,value in selected_environment(config).items():command+=['--env',key+'='+value]
    command+=['--solver-arg='+value for value in native]
    report=dict(schema=SCHEMA,attempt=name,directory=str(directory),grid=grid,variant=variant,repeat=repeat,
        sequence=sequence,command=command,expected_environment=selected_environment(config),
        started_utc=utc(),samples=[],passed=False,errors=[],returncode=None)
    process=owner=oracle_owner=None;launcherfd=None
    write_json(monitor_path,report)
    try:
        report['dependencies']=dependencies(args.exe,config,args.library_path)
        if report['dependencies']!=manifest['dependencies']:raise ValueError('dynamic libraries changed')
        owner=ProfileProcessOwnership(args.exe,manifest['executable_sha256'])
        oracle_owner=ProfileProcessOwnership(args.oracle,manifest['oracle_sha256'])
        with (root/'monitor'/f'{name}.log').open('wb') as output:
            process=subprocess.Popen(command,env=config,stdin=subprocess.DEVNULL,stdout=output,
                                     stderr=subprocess.STDOUT,start_new_session=True,shell=False)
            report['launcher_pid']=process.pid
            launcherfd=os.pidfd_open(process.pid,0)
            started=time.monotonic()
            while process.poll() is None:
                if time.monotonic()-started>args.timeout+90:raise TimeoutError('benchmark/oracle controller timed out')
                report['samples'].append(native_sample(process,owner,oracle_owner,args.exe,args.oracle))
                write_json(monitor_path,report)
                time.sleep(.2)
            report['returncode']=process.returncode
            if process.returncode!=0:raise ValueError('benchmark or independent oracle failed')
    except (OSError,ValueError,KeyError,subprocess.SubprocessError,InterruptedError,KeyboardInterrupt) as error:
        report['errors'].append(type(error).__name__+': '+str(error))
    finally:
        # Freeze the owned launcher before enumerating children. Otherwise a
        # native solve can finish here and benchmark.py can spawn an oracle
        # after enumeration but before termination, leaving it untracked.
        resume=False;report['launcher_paused_for_cleanup']=False
        if process is not None and process.poll() is None:
            resume=True
            try:report['launcher_paused_for_cleanup']=pause_launcher(process,launcherfd)
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                report['errors'].append('launcher pause: '+type(error).__name__+': '+str(error))
        # Capture an oracle/native child that started after the last sample,
        # using exact executable/UID/ancestry checks, before stopping the parent.
        if process is not None and process.poll() is None:
            try:
                children=Path(f'/proc/{process.pid}/task/{process.pid}/children').read_text().split()
                for pid in children:
                    for target in (owner,oracle_owner):
                        if target:target.check(int(pid),process)
            except (OSError,ValueError):pass
        report['cleanup']={}
        for label,item in (('native',owner),('oracle',oracle_owner)):
            try:cleanup=item.cleanup() if item else dict(terminated_pids=[],issues=[])
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                cleanup=dict(terminated_pids=[],issues=[type(error).__name__+': '+str(error)])
            report['cleanup'][label]=cleanup
            if cleanup['terminated_pids'] or cleanup['issues']:report['errors'].append(label+' needed cleanup: '+str(cleanup))
        try:terminate(process,launcherfd,resume=resume)
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            report['errors'].append('launcher cleanup: '+type(error).__name__+': '+str(error))
        if launcherfd is not None:
            try:os.close(launcherfd)
            except OSError as error:report['errors'].append('launcher pidfd close: '+str(error))
        report['finished_utc']=utc()
        write_json(monitor_path,report)
    if not report['errors']:
        try:
            from summarize_single_core_suite import inspect_run
            inspect_run(directory,report,manifest,require_pass=False)
            report['passed']=True
        except (OSError,ValueError,KeyError,TypeError) as error:report['errors'].append('strict validation: '+str(error))
    write_json(monitor_path,report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('exe','oracle','case','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--library-path',type=Path,action='append',required=True)
    parser.add_argument('--phase',choices=('probe','formal','scaling'),required=True)
    parser.add_argument('--variants',nargs='+',choices=VARIANTS,default=DEFAULT_VARIANTS)
    parser.add_argument('--grids',nargs='+',choices=['production',*SCALE_GRIDS],default=['production'])
    parser.add_argument('--repeats',type=int)
    parser.add_argument('--timeout',type=float,default=1800)
    parser.add_argument('--mini-env',action='append',default=[],metavar='NAME=VALUE',
        help='bounded private mini options only; fixed for every mini run in this suite')
    args=parser.parse_args()
    mini_environment={}
    for token in args.mini_env:
        key,sep,value=token.partition('=')
        if not sep or key not in MINI_CHOICES or value not in MINI_CHOICES[key] or key in mini_environment:
            parser.error('invalid/duplicate private mini option: '+token)
        mini_environment[key]=value
    if mini_environment.get('AMSS_TP_AMG_DEPTH')=='bounded_lu' and mini_environment.get(
            'AMSS_TP_AMG_COARSE',COMMON['AMSS_TP_AMG_COARSE'])!='lu':
        parser.error('bounded_lu depth requires coarse=lu')
    if os.name!='posix':parser.error('Linux required; offline summarizer is portable')
    args.repeats=args.repeats if args.repeats is not None else {'probe':1,'formal':5,'scaling':3}[args.phase]
    if args.repeats<1 or not math.isfinite(args.timeout) or args.timeout<=0:parser.error('invalid repeats/timeout')
    if len(set(args.variants))!=len(args.variants) or len(set(args.grids))!=len(args.grids):parser.error('duplicate variants/grids')
    if args.phase=='formal' and (args.grids!=['production'] or args.repeats!=5):parser.error('formal means production grid/five rounds')
    if args.phase=='scaling' and ('production' in args.grids or args.repeats!=3):parser.error('scaling requires fixed-ratio grids/three rounds')
    for variant in args.variants:
        if variant.startswith('mini_') and variant.replace('mini_','pardiso_',1) not in args.variants:
            parser.error('each mini mode requires matched Pardiso mode')
    args.exe=check_native(args.exe)
    args.oracle=args.oracle.resolve(strict=True);args.case=args.case.resolve(strict=True)
    args.library_path=[p.resolve(strict=True) for p in args.library_path]
    allowed=set(os.sched_getaffinity(0))-{0,52}
    if not allowed:parser.error('controller needs an allowed CPU other than native CPU0 or its SMT sibling52')
    controller_affinity=[1 if 1 in allowed else min(allowed)]
    os.sched_setaffinity(0,controller_affinity)
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False);(root/'monitor').mkdir()
    manifest=dict(schema=SCHEMA,phase=args.phase,created_utc=utc(),host=os.uname().nodename,
        uid=os.getuid(),
        executable=str(args.exe),executable_sha256=digest(args.exe),oracle=str(args.oracle),oracle_sha256=digest(args.oracle),
        source_case_sha256=digest(args.case),source_parameters=parse_case(args.case),
        variants=args.variants,grids=args.grids,repeats=args.repeats,cpu_affinity=[0],threads=1,
        controller_affinity=controller_affinity,
        common_environment=COMMON,mini_environment=mini_environment,library_paths=list(map(str,args.library_path)),
        cpu_jacobian_cache_contract=1,
        cpu_clock_ticks=os.sysconf('SC_CLK_TCK'),
        cpu0_smt_siblings=Path('/sys/devices/system/cpu/cpu0/topology/thread_siblings_list').read_text().strip(),
        timing_scope='native initial-data wall from benchmark.py; dependency hashes, monitor launcher and oracle excluded')
    manifest['cases']=prepare_cases(args.case,root/'cases',args.grids)
    manifest['dependencies']=dependencies(args.exe,environment(args.variants[0],args.library_path),args.library_path)
    write_json(root/'suite.json',manifest);(root/'.suite-lock').write_text(str(os.getpid()))
    completed=[];failures=[]
    try:
        for grid in args.grids:
            for repeat in range(1,args.repeats+1):
                for variant in (args.variants if repeat%2 else list(reversed(args.variants))):
                    report=run_attempt(args,root,grid,variant,repeat,len(completed)+1,manifest)
                    completed.append(report['attempt'])
                    print(json.dumps(dict(attempt=report['attempt'],passed=report['passed'],errors=report['errors'])),flush=True)
                    if not report['passed']:
                        failures.append(report['attempt']);return 1
    finally:
        write_json(root/'completion.json',dict(completed=completed,failures=failures,
            expected=len(args.grids)*len(args.variants)*args.repeats,finished_utc=utc()))
        (root/'.suite-lock').unlink()
    return 0


if __name__=='__main__':
    def interrupted(signum,_frame):
        for name in ('SIGTERM','SIGHUP'):
            if hasattr(signal,name):signal.signal(getattr(signal,name),signal.SIG_IGN)
        raise InterruptedError('controller signal '+str(signum))
    for name in ('SIGTERM','SIGHUP'):
        if hasattr(signal,name):signal.signal(getattr(signal,name),interrupted)
    raise SystemExit(main())
