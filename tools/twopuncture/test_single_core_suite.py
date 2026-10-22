"""Portable offline single-core evidence contracts; no executable is launched."""
import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import initial_data_check as physical
import run_single_core_suite as runner
import summarize_single_core_suite as summary


class SingleCoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'relocated';self.root.mkdir();(self.root/'cases').mkdir();(self.root/'monitor').mkdir()
        self.variant_names=['mini_direct','pardiso_direct','mini_fftw','pardiso_fftw']
        params=dict.fromkeys(physical.REQUIRED,0.0)
        params.update(mp=.5,mm=.5,b=3,Mp=.5,Mm=.5,Newtontol=5e-12,admtol=1e-8,Newtonmaxit=5,nA=32,nB=32,nphi=16)
        path=self.root/'cases/32x32x16.par';path.write_text('\n'.join(f'ABE::{k} = {v}' for k,v in params.items()))
        self.manifest=dict(schema=runner.SCHEMA,phase='probe',host='fixture',uid=42,executable='/frozen/TwoPunctureABE',
            executable_sha256='a'*64,oracle='/frozen/residual_oracle',oracle_sha256='b'*64,
            source_case_sha256=physical.digest(path),source_parameters=params,variants=self.variant_names,
            grids=['32x32x16'],repeats=1,cpu_affinity=[0],threads=1,common_environment=runner.COMMON,
            cpu_clock_ticks=100,cpu0_smt_siblings='0,52',
            mini_environment={},library_paths=['/frozen/lib'],dependencies=dict(
                linked={'libfftw3.so.3':dict(path='/frozen/lib/libfftw3.so.3',sha256='c'*64),
                        'libmkl_rt.so.3':dict(path='/frozen/lib/libmkl_rt.so.3',sha256='d'*64)},
                mkl_dispatch={'/frozen/lib/libmkl_rt.so.3':'d'*64}),
            cases={'32x32x16':dict(file=path.name,shape=[32,32,16],points=16384,
                                  sha256=physical.digest(path),parameters=params)})
        self.names=[]
        for i,variant in enumerate(self.variant_names):self.make_run(variant,i+1,path)
        physical.write_json(self.root/'suite.json',self.manifest)
        physical.write_json(self.root/'completion.json',dict(completed=self.names,failures=[],expected=4))

    def make_run(self,variant,sequence,case):
        name='32x32x16_'+variant+'_r1';self.names.append(name)
        directory=self.root/name;directory.mkdir();(directory/physical.INPUT).write_bytes(case.read_bytes())
        (directory/'Ansorg.psid').write_text('\n'.join(k+' = 0.5' for k in physical.HEADER_KEYS)+'\ndata 32 32 16\n'+'0.0\n'*16384)
        (directory/'puncture_parameters_new.txt').write_text('0.5 0.5 1.0\n'*8)
        precond,mode=runner.VARIANTS[variant];env=dict(runner.COMMON,
            AMSS_TP_CPU_TRANSFORM=mode,AMSS_TP_AMG_CPU_FUSION='1' if precond=='mini' else '0',LD_LIBRARY_PATH='/frozen/lib')
        cached=variant.endswith('_jcache')
        if cached:env['AMSS_TP_CPU_JDV_CACHE']='1'
        lines=[f'TP_OPTIONS preconditioner={precond} backend=cpu spectral_backend=cpu check_only=0 preconditioner_source=cli backend_source=cli spectral_source=cli',
            f'TP_CPU_TRANSFORM mode={mode}','TP_GPU_JDV enabled=0','TP_INTERPOLATION mode=weights',
            '[TwoPunctures] preconditioner='+precond,'[TwoPunctures] spectral_backend=cpu',
            'Newton: it=1 |F|=1e-13','bicgstab: itmax 10','Initial data is successfully produced']
        lines[0]+=' capabilities_cpu_jdv_cache=1'
        lines.append('TP_CPU_JDV_CACHE enabled='+str(int(cached)))
        if cached:lines.extend([
            'CPU_JACOBIAN_PREPARED system=1 rows=16384 geometry_rebuilt=1 q_refreshed=1',
            'CPU_JACOBIAN_BACKEND backend=cpu_cached_original_formula rows=16384 nvar=1',
            '[Profile] CPU_Jdv_prepare 0.001 1','[Profile] CPU_Jdv_point 0.0001 1'])
        if mode=='fftw':lines+=['TP_CPU_REFERENCE_FINISH residual_backend=direct jacobian_backend=fftw before=1e-11 after=1e-13 correction=1 max_steps=3']
        for key,calls in [('F_of_v',1),('SetMatrix_JFD',1),('J_times_dv',1),('Derivatives_AB3',1),('PunctEval',1),('relax (sweeps)',0),
                ('pardiso analyze',int(precond=='pardiso')),('pardiso factor',int(precond=='pardiso')),('pardiso solve',int(precond=='pardiso'))]:
            lines.append(f'[Profile] {key} 0.001 {calls}')
        lines.append('[Profile] pardiso setup 0.001')
        if precond=='mini':lines.extend([
            '[Profile] mini setup 0.001 1','[Profile] mini apply 0.001 1','[Profile] mini refresh 0.000 0',
            'MINIAMG_CPU_OPTIONS cpu_mode=serial setup_mode=omp coarse=lu max_threads=1',
            'MINIAMG_SETUP_OPTIONS setup_mode=omp coarse=lu max_threads=1',
            'MINIAMG_CYCLE_OPTIONS cycles=2 zero_guess=1 backend=cpu','MINIAMG_CPU_OPTIMIZATION fusion=1 profile=0',
            'TP_MINI_REFRESH interval=0','MINIAMG_CPU_COLOR_POLICY policy=conservative min_rows=4096 min_rows_per_color=256 min_nnz_per_color=16384',
            'MINIAMG_LEVEL level=0 rows=16384 nnz=32768 colors=not_built smoother=lexicographic_gs parallel_vectors=0',
            'MINIAMG_LEVEL level=1 rows=8 nnz=16 colors=not_built smoother=lu parallel_vectors=0',
            'MINIAMG_BACKEND backend=cpu_lexicographic_gs','MINIAMG_MATRIX system=1 action=setup'])
        (directory/'solver.log').write_text('\n'.join(lines)+'\n')
        oracle=dict(oracle='original_TwoPunctures_F_of_v',passed=True,finite=True,residual_passed=True,mass_passed=True,
            grid=[32,32,16],points=16384,newton_tolerance=5e-12,adm_tolerance=1e-8,
            max_abs_scaled_residual=1e-13,mass_error_plus=0.,mass_error_minus=0.,mass_target_required=False)
        physical.write_json(directory/'oracle.json',oracle)
        native_args=['--preconditioner='+precond,'--backend=cpu','--spectral-backend=cpu']
        pid=200+sequence;launcher=100+sequence
        run=dict(passed=True,returncode=0,timed_out=False,wall_seconds=10.+sequence,
            executable=self.manifest['executable'],executable_sha256='a'*64,host='fixture',cpu_affinity=[0],
            clean_solver_environment=True,recorded_environment=env,command=[self.manifest['executable'],*native_args],
            solver_arguments=native_args,oracle=oracle,pid=pid,validation=physical.inspect(directory),
            oracle_verification=dict(returncode=0,executable_sha256='b'*64,case_sha256=physical.digest(case),
                ansorg_sha256=physical.digest(directory/'Ansorg.psid')))
        self.assertTrue(run['validation']['passed'],run['validation']['errors'])
        physical.write_json(directory/'run.json',run)
        proof=dict(kind='frozen_solver_descendant_pidfd',pid=pid,launcher_pid=launcher,pidfd=8,uid=42,starttime=1000+pid,
            executable=self.manifest['executable'],executable_sha256='a'*64,
            ancestry=[dict(pid=pid,ppid=launcher,starttime=1000+pid),dict(pid=launcher,ppid=1,starttime=1000+launcher)])
        original='/remote/evidence/'+name
        monitor=dict(schema=runner.SCHEMA,attempt=name,directory=original,grid='32x32x16',variant=variant,repeat=1,sequence=sequence,
            command=['python','benchmark.py','--exe',self.manifest['executable'],'--oracle',self.manifest['oracle'],
                     '--output',original,'--threads','1','--cpus','0'],expected_environment=env,passed=True,errors=[],returncode=0,
            dependencies=self.manifest['dependencies'],launcher_pid=launcher,
            cleanup={k:dict(terminated_pids=[],issues=[]) for k in ('native','oracle')},
            samples=[dict(utc='2026-10-22T12:00:00+00:00',cpu_loadavg=[1,2,3],errors=[],oracle=[],
                cpu_ticks={'cpu0':[1,0,1,10,0,0,0,0,0,0],'cpu52':[1,0,1,10,0,0,0,0,0,0]},
                native=[dict(ownership=proof,thread_affinities={str(pid):[0]},environment=env,
                             process_cpu_ticks=dict(utime=10,stime=1))])])
        physical.write_json(self.root/'monitor'/(name+'.json'),monitor)

    def change_log(self,variant,old,new):
        path=self.root/f'32x32x16_{variant}_r1/solver.log';path.write_text(path.read_text().replace(old,new))

    def test_complete_relocated_four_way_suite(self):
        result=summary.summarize(self.root)
        self.assertTrue(result['passed'],result['errors']);self.assertTrue(result['performance_valid'])
        self.assertEqual(len(result['paired']),2)

    def add_cache_runs(self):
        self.variant_names.extend(['mini_fftw_jcache','pardiso_fftw_jcache'])
        for i,variant in enumerate(self.variant_names[4:],5):
            self.make_run(variant,i,self.root/'cases/32x32x16.par')
        self.manifest['cpu_jacobian_cache_contract']=1
        physical.write_json(self.root/'suite.json',self.manifest)
        physical.write_json(self.root/'completion.json',dict(completed=self.names,failures=[],expected=6))

    def test_cache_ablation_and_matching_pardiso_use_shared_public_switch(self):
        self.add_cache_runs()
        result=summary.summarize(self.root)
        self.assertTrue(result['passed'],result['errors'])
        self.assertEqual(len(result['paired']),3)
        self.assertEqual(len(result['cache_ablation']),2)
        self.assertTrue(result['paired'][-1]['cpu_jdv_cache'])
        for precond in ('mini','pardiso'):
            with patch.dict(os.environ,{'AMSS_TP_CPU_JDV_CACHE':'bad'},clear=True):
                off=runner.environment(precond+'_fftw',[])
                on=runner.environment(precond+'_fftw_jcache',[])
            self.assertNotIn('AMSS_TP_CPU_JDV_CACHE',off)
            self.assertEqual(on['AMSS_TP_CPU_JDV_CACHE'],'1')
        self.assertNotIn('AMSS_TP_CPU_JDV_CACHE',runner.MINI_CHOICES)

    def test_legacy_cache_absent_marker_remains_readable(self):
        for variant in self.variant_names:
            self.change_log(variant,'TP_CPU_JDV_CACHE enabled=0','REMOVED_CACHE_MARKER')
        result=summary.summarize(self.root)
        self.assertTrue(result['passed'],result['errors'])
        self.manifest['cpu_jacobian_cache_contract']=1
        physical.write_json(self.root/'suite.json',self.manifest)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_cache_enabled_marker_cannot_replace_actual_refresh(self):
        self.add_cache_runs()
        self.change_log('mini_fftw_jcache','q_refreshed=1','q_refreshed=0')
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_cache_requires_each_system_refresh_and_exact_call_counts(self):
        text=('TP_OPTIONS capabilities_cpu_jdv_cache=1\nTP_CPU_JDV_CACHE enabled=1\n'
              'bicgstab: itmax 10\nbicgstab: itmax 10\n'
              'CPU_JACOBIAN_PREPARED system=1 rows=100 geometry_rebuilt=1 q_refreshed=1\n'
              'CPU_JACOBIAN_PREPARED system=2 rows=100 geometry_rebuilt=0 q_refreshed=1\n'
              'CPU_JACOBIAN_BACKEND backend=cpu_cached_original_formula rows=100 nvar=1\n')
        timing={'CPU_Jdv_prepare':dict(seconds=.1,calls=2),'CPU_Jdv_point':dict(seconds=.2,calls=6),
                'J_times_dv':dict(seconds=.4,calls=6)}
        self.assertEqual(summary.check_cpu_jacobian(text,True,100,timing)['q_refreshes'],2)
        for old,new in [('system=2','system=1'),('geometry_rebuilt=0','geometry_rebuilt=1'),
                        ('rows=100','rows=99'),('q_refreshed=1','q_refreshed=0'),
                        ('capabilities_cpu_jdv_cache=1','capabilities_cpu_jdv_cache=0')]:
            with self.subTest(old=old):
                with self.assertRaises(ValueError):summary.check_cpu_jacobian(text.replace(old,new),True,100,timing)
        for key,field,value in [('CPU_Jdv_prepare','calls',1),('CPU_Jdv_point','calls',5),
                                ('CPU_Jdv_point','seconds',1)]:
            broken=copy.deepcopy(timing);broken[key][field]=value
            with self.assertRaises(ValueError):summary.check_cpu_jacobian(text,True,100,broken)
        with self.assertRaises(ValueError):summary.check_cpu_jacobian(text+'bicgstab: itmax 10\n',True,100,timing)

    def test_disabled_cache_cannot_silently_execute(self):
        self.change_log('mini_fftw','TP_CPU_JDV_CACHE enabled=0',
                        'TP_CPU_JDV_CACHE enabled=0\nCPU_JACOBIAN_PREPARED system=1 rows=16384 geometry_rebuilt=1 q_refreshed=1')
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_new_contract_rejects_multiple_threads_even_on_same_cpu(self):
        self.add_cache_runs()
        path=self.root/'monitor/32x32x16_mini_fftw_jcache_r1.json';record=summary.load(path)
        record['samples'][0]['native'][0]['thread_affinities']['999']=[0]
        physical.write_json(path,record)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_unfinished_repeat_cannot_pass_as_subset(self):
        manifest=copy.deepcopy(self.manifest);manifest['repeats']=2
        physical.write_json(self.root/'suite.json',manifest)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_original_residual_failure_not_accepted_from_component_accuracy(self):
        directory=self.root/'32x32x16_mini_fftw_r1';oracle=summary.load(directory/'oracle.json')
        oracle['max_abs_scaled_residual']=1.06549e-11
        physical.write_json(directory/'oracle.json',oracle)
        run=summary.load(directory/'run.json');run['oracle']=oracle
        physical.write_json(directory/'run.json',run)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_missing_fftw_reference_finish_rejected(self):
        self.change_log('mini_fftw','TP_CPU_REFERENCE_FINISH','REMOVED_REFERENCE_FINISH')
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_reference_finish_zero_correction_is_valid_below_tolerance(self):
        self.change_log('mini_fftw','before=1e-11 after=1e-13 correction=1','before=1e-13 after=1e-13 correction=0')
        result=summary.summarize(self.root);self.assertTrue(result['passed'],result['errors'])

    def test_reference_finish_above_tolerance_rejected(self):
        self.change_log('mini_fftw','after=1e-13','after=1e-11')
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_wrong_transform_marker_rejected(self):
        self.change_log('mini_fftw','TP_CPU_TRANSFORM mode=fftw','TP_CPU_TRANSFORM mode=direct')
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_gpu_execution_marker_rejected(self):
        self.change_log('mini_direct','TP_GPU_JDV enabled=0','TP_GPU_JDV enabled=0\nCUDA_SPECTRAL_DEVICES devices=1')
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_actual_thread_outside_cpu_zero_rejected(self):
        path=self.root/'monitor/32x32x16_mini_direct_r1.json';record=summary.load(path)
        record['samples'][0]['native'][0]['thread_affinities']['999']=[1]
        physical.write_json(path,record)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_visible_gpu_even_without_cuda_marker_rejected(self):
        path=self.root/'monitor/32x32x16_mini_direct_r1.json';record=summary.load(path)
        record['samples'][0]['native'][0]['environment']['CUDA_VISIBLE_DEVICES']='0'
        physical.write_json(path,record)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_missing_actual_native_observation_rejected(self):
        path=self.root/'monitor/32x32x16_mini_direct_r1.json';record=summary.load(path)
        record['samples'][0]['native']=[];physical.write_json(path,record)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_wrong_dependency_hash_rejected(self):
        path=self.root/'monitor/32x32x16_mini_direct_r1.json';record=summary.load(path)
        record['dependencies']['linked']['libfftw3.so.3']['sha256']='e'*64
        physical.write_json(path,record)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_private_mini_options_do_not_change_common_pardiso(self):
        override=dict(AMSS_TP_AMG_CYCLES='1',AMSS_TP_AMG_DEPTH='bounded_lu')
        with patch.dict(os.environ,dict(AMSS_TP_GPU_JDV='1',GOMP_CPU_AFFINITY='2-3',
                AMSS_TP_AMG_DEPTH='invalid',LD_PRELOAD='unexpected.so',OMPI_MCA_btl='self'),clear=True):
            mini=runner.environment('mini_fftw',[Path('/lib')],override)
            pardiso=runner.environment('pardiso_fftw',[Path('/lib')],override)
        self.assertEqual(mini['AMSS_TP_AMG_CYCLES'],'1');self.assertEqual(pardiso['AMSS_TP_AMG_CYCLES'],'2')
        self.assertEqual(mini['AMSS_TP_GPU_JDV'],'0');self.assertNotIn('GOMP_CPU_AFFINITY',mini)
        self.assertEqual(mini['AMSS_TP_AMG_DEPTH'],'bounded_lu');self.assertNotIn('AMSS_TP_AMG_DEPTH',pardiso)
        self.assertNotIn('LD_PRELOAD',mini);self.assertNotIn('OMPI_MCA_btl',mini)

    def test_fixed_four_cycles_requires_actual_marker_and_preserves_default(self):
        self.assertEqual(runner.COMMON['AMSS_TP_AMG_CYCLES'],'2')
        self.assertEqual(runner.MINI_CHOICES['AMSS_TP_AMG_CYCLES'],{'1','2','4'})
        override=dict(AMSS_TP_AMG_CYCLES='4')
        self.assertEqual(runner.environment('mini_fftw',[],override)['AMSS_TP_AMG_CYCLES'],'4')
        self.assertEqual(runner.environment('pardiso_fftw',[],override)['AMSS_TP_AMG_CYCLES'],'2')
        manifest=copy.deepcopy(self.manifest);manifest['mini_environment']=override
        physical.write_json(self.root/'suite.json',manifest)
        for variant in ('mini_direct','mini_fftw'):
            name='32x32x16_'+variant+'_r1'
            path=self.root/name/'run.json';run=summary.load(path)
            run['recorded_environment']['AMSS_TP_AMG_CYCLES']='4';physical.write_json(path,run)
            path=self.root/'monitor'/(name+'.json');monitor=summary.load(path)
            monitor['expected_environment']['AMSS_TP_AMG_CYCLES']='4'
            for sample in monitor['samples']:
                for entry in sample['native']:entry['environment']['AMSS_TP_AMG_CYCLES']='4'
            physical.write_json(path,monitor)
            self.change_log(variant,'MINIAMG_CYCLE_OPTIONS cycles=2','MINIAMG_CYCLE_OPTIONS cycles=4')
        result=summary.summarize(self.root);self.assertTrue(result['passed'],result['errors'])
        self.change_log('mini_fftw','MINIAMG_CYCLE_OPTIONS cycles=4','MINIAMG_CYCLE_OPTIONS cycles=2')
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_grid_generator_preserves_physics_and_tolerances(self):
        source=self.root/'cases/32x32x16.par';target=self.root/'generated'
        records=runner.prepare_cases(source,target,['40x40x20','48x48x24'])
        self.assertEqual(records['40x40x20']['shape'],[40,40,20])
        self.assertEqual(records['48x48x24']['parameters']['Newtontol'],5e-12)
        self.assertEqual(records['48x48x24']['parameters']['b'],3)

    def test_spa_requires_actual_mode_and_work(self):
        levels=[dict(level='0',rows='16384',nnz='32768'),dict(level='1',rows='8',nnz='16')]
        env={'AMSS_TP_AMG_RAP':'spa'}
        text=('MINIAMG_RAP_OPTIONS mode=spa sum_order=csr_traversal drop_tolerance=0 column_order=sorted\n'
              'MINIAMG_COMPLEXITY_LEVEL phase=setup level=0 rows=16384 nnz=32768 p_nnz=16384 r_nnz=16384 coarsest=0\n'
              'MINIAMG_COMPLEXITY_LEVEL phase=setup level=1 rows=8 nnz=16 p_nnz=0 r_nnz=0 coarsest=1\n'
              'MINIAMG_COMPLEXITY phase=setup levels=2 total_rows=16392 total_nnz=32784 grid_complexity=1.00048828125 operator_complexity=1.00048828125\n'
              'MINIAMG_RAP_WORK mode=spa input_rows=16384 coarse_rows=8 input_nnz=32768 products=100000 output_nnz=16 accumulator_columns=8 dropped=0\n')
        self.assertEqual(summary.check_rap(text,env,levels,0)['mode'],'spa')
        with self.assertRaises(ValueError):summary.check_rap('',env,levels,0)
        with self.assertRaises(ValueError):summary.check_rap(text.replace('dropped=0','dropped=1'),env,levels,0)
        with self.assertRaises(ValueError):summary.check_rap(text.replace('output_nnz=16','output_nnz=17'),env,levels,0)

    def test_cpu_only_dependency_contract_rejects_cuda(self):
        manifest=copy.deepcopy(self.manifest)
        manifest['dependencies']['linked']['libcudart.so.13']=dict(path='/cuda/libcudart.so.13',sha256='e'*64)
        physical.write_json(self.root/'suite.json',manifest)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_cpu_sibling_activity_is_reported_without_exclusivity_claim(self):
        path=self.root/'monitor/32x32x16_mini_direct_r1.json';record=summary.load(path)
        second=copy.deepcopy(record['samples'][0])
        second['cpu_ticks']['cpu0'][0]+=100;second['cpu_ticks']['cpu52'][0]+=100
        second['native'][0]['process_cpu_ticks']['utime']+=50
        record['samples'].append(second);physical.write_json(path,record)
        result=summary.summarize(self.root)
        self.assertTrue(result['passed'],result['errors'])
        self.assertEqual(result['runs'][0]['telemetry']['sampled_cpu_busy_percent']['cpu52'],100)
        self.assertEqual(result['runs'][0]['telemetry']['sampled_native_cpu_seconds'],.5)

    def test_bounded_depth_requires_real_marker_and_valid_extension(self):
        expected=dict(AMSS_TP_AMG_DEPTH='bounded_lu',AMSS_TP_AMG_COARSE='lu')
        levels=[dict(rows=str(n)) for n in (131072,40000,12000,4000,1500,568,280)]
        marker='MINIAMG_DEPTH_OPTIONS mode=bounded_lu max_levels=32 coarse_target=512 extra_levels=1 stop_reason=coarse_target\n'
        self.assertEqual(summary.check_depth(marker,expected,levels)['levels'],7)
        for bad in ('',marker.replace('extra_levels=1','extra_levels=0'),
                marker.replace('stop_reason=coarse_target','stop_reason=level_limit'),
                marker+'MINIAMG_DEPTH_FAILURE mode=bounded_lu rows=568\n'):
            with self.subTest(marker=bad):
                with self.assertRaises(ValueError):summary.check_depth(bad,expected,levels)
        with self.assertRaises(ValueError):summary.check_depth(marker,expected,[*levels[:5],dict(rows='500'),levels[-1]])
        with self.assertRaises(ValueError):summary.check_depth(marker,dict(expected,AMSS_TP_AMG_COARSE='gs'),levels)

    def test_legacy_depth_compatibility_and_bounds(self):
        levels=[dict(rows=str(n)) for n in (65000,20000,6000,2000,700,300)]
        expected={'AMSS_TP_AMG_COARSE':'lu'}
        self.assertTrue(summary.check_depth('',expected,levels)['legacy_default_without_marker'])
        marker='MINIAMG_DEPTH_OPTIONS mode=legacy max_levels=6 coarse_target=512 extra_levels=0 stop_reason=legacy_limit\n'
        self.assertEqual(summary.check_depth(marker,expected,levels)['mode'],'legacy')
        with self.assertRaises(ValueError):summary.check_depth('',expected,levels+[dict(rows='100')])
        with self.assertRaises(ValueError):summary.check_depth(marker.replace('max_levels=6','max_levels=32'),expected,levels)

    def test_bounded_depth_early_stop_and_unknown_option(self):
        expected=dict(AMSS_TP_AMG_DEPTH='bounded_lu',AMSS_TP_AMG_COARSE='lu')
        marker='MINIAMG_DEPTH_OPTIONS mode=bounded_lu max_levels=32 coarse_target=512 extra_levels=0 stop_reason=min_coarse_size\n'
        self.assertEqual(summary.check_depth(marker,expected,[dict(rows='1')])['levels'],1)
        manifest=copy.deepcopy(self.manifest);manifest['mini_environment']['AMSS_TP_AMG_DEPTH']='unbounded'
        physical.write_json(self.root/'suite.json',manifest)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_optional_native_memory_is_reported_and_bad_counters_rejected(self):
        self.assertEqual(runner.memory_status('VmRSS:\t123 kB\nVmHWM: 456 kB\n'),dict(rss_kib=123,hwm_kib=456))
        self.assertIsNone(runner.memory_status('Name: exited\n'))
        path=self.root/'monitor/32x32x16_mini_direct_r1.json';record=summary.load(path)
        entry=record['samples'][0]['native'][0];entry['memory_kib']=dict(rss_kib=123,hwm_kib=456)
        physical.write_json(path,record);result=summary.summarize(self.root)
        self.assertTrue(result['passed'],result['errors'])
        self.assertEqual(result['runs'][0]['telemetry']['memory']['max_observed_hwm_kib'],456)
        entry['memory_kib']['rss_kib']=500;physical.write_json(path,record)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_failure_manifest_and_active_lock_never_pass(self):
        (self.root/'.suite-lock').write_text('123')
        self.assertFalse(summary.summarize(self.root)['passed']);(self.root/'.suite-lock').unlink()
        physical.write_json(self.root/'completion.json',dict(completed=self.names,failures=[self.names[0]],expected=4))
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_popen_failure_preserves_attempt(self):
        args=SimpleNamespace(exe=Path('/frozen/TwoPunctureABE'),oracle=Path('/frozen/residual_oracle'),
            library_path=[Path('/frozen/lib')],timeout=1)
        owner=Mock();owner.cleanup.return_value=dict(terminated_pids=[],issues=[])
        with patch.object(runner,'dependencies',return_value=self.manifest['dependencies']), \
                patch.object(runner,'ProfileProcessOwnership',return_value=owner), \
                patch.object(runner.subprocess,'Popen',side_effect=OSError('fixture launch failure')):
            result=runner.run_attempt(args,self.root,'32x32x16','mini_fftw',2,5,self.manifest)
        self.assertFalse(result['passed']);self.assertIn('launch failure',str(result['errors']))
        saved=summary.load(self.root/'monitor/32x32x16_mini_fftw_r2.json')
        self.assertFalse(saved['passed']);self.assertIn('finished_utc',saved)

    def test_launcher_cleanup_failure_still_preserves_failed_attempt(self):
        args=SimpleNamespace(exe=Path('/frozen/TwoPunctureABE'),oracle=Path('/frozen/residual_oracle'),
            library_path=[Path('/frozen/lib')],timeout=1)
        owner=Mock();owner.cleanup.side_effect=OSError('fixture cleanup failure')
        with patch.object(runner,'dependencies',return_value=self.manifest['dependencies']), \
                patch.object(runner,'ProfileProcessOwnership',return_value=owner), \
                patch.object(runner.subprocess,'Popen',side_effect=OSError('fixture launch failure')), \
                patch.object(runner,'terminate',side_effect=OSError('fixture launcher cleanup failure')):
            result=runner.run_attempt(args,self.root,'32x32x16','mini_fftw',2,5,self.manifest)
        self.assertFalse(result['passed']);self.assertIn('launcher cleanup failure',str(result['errors']))
        self.assertIn('finished_utc',summary.load(self.root/'monitor/32x32x16_mini_fftw_r2.json'))

    def test_pidfd_unavailable_fallback_kills_only_owned_popen_on_timeout(self):
        process=Mock();process.poll.return_value=None
        process.wait.side_effect=[runner.subprocess.TimeoutExpired('fixture',5),0]
        runner.terminate(process,None)
        process.terminate.assert_called_once_with();process.kill.assert_called_once_with()

    def test_cleanup_pauses_launcher_before_final_child_capture(self):
        args=SimpleNamespace(exe=Path('/frozen/TwoPunctureABE'),oracle=Path('/frozen/residual_oracle'),
            library_path=[Path('/frozen/lib')],timeout=1)
        process=Mock(pid=700,returncode=None);process.poll.side_effect=lambda:process.returncode
        events=[];owners=[]
        for label in ('native','oracle'):
            owner=Mock()
            owner.check.side_effect=lambda *args,label=label:events.append('check_'+label)
            owner.cleanup.side_effect=lambda label=label:(events.append('cleanup_'+label) or dict(terminated_pids=[],issues=[]))
            owners.append(owner)
        def stop(*args,**kwargs):events.append('pause');return True
        def end(*args,**kwargs):events.append('terminate');self.assertTrue(kwargs['resume']);process.returncode=-15
        with patch.object(runner,'dependencies',return_value=self.manifest['dependencies']), \
                patch.object(runner,'ProfileProcessOwnership',side_effect=owners), \
                patch.object(runner.subprocess,'Popen',return_value=process), \
                patch.object(runner.os,'pidfd_open',return_value=8,create=True), \
                patch.object(runner.os,'close'), \
                patch.object(runner,'native_sample',side_effect=InterruptedError('fixture interrupt')), \
                patch.object(runner,'pause_launcher',side_effect=stop), \
                patch.object(runner,'terminate',side_effect=end), \
                patch.object(Path,'read_text',return_value='987'):
            result=runner.run_attempt(args,self.root,'32x32x16','mini_fftw',2,5,self.manifest)
        self.assertFalse(result['passed']);self.assertTrue(result['launcher_paused_for_cleanup'])
        self.assertEqual(events,['pause','check_native','check_oracle','cleanup_native','cleanup_oracle','terminate'])
        self.assertIn('finished_utc',summary.load(self.root/'monitor/32x32x16_mini_fftw_r2.json'))

    def test_pidfd_pause_and_pending_termination_target_only_owned_launcher(self):
        process=Mock(pid=700);process.poll.return_value=None
        signals=SimpleNamespace(SIGSTOP=19,SIGTERM=15,SIGCONT=18,SIGKILL=9,pidfd_send_signal=Mock())
        with patch.object(runner,'signal',signals),patch.object(Path,'read_text',return_value='700 (fixture) T 1 1'):
            self.assertTrue(runner.pause_launcher(process,8))
            runner.terminate(process,8,resume=True)
        self.assertEqual([call.args for call in signals.pidfd_send_signal.call_args_list],
                         [(8,19,None,0),(8,15,None,0),(8,18,None,0)])
        process.kill.assert_not_called();process.terminate.assert_not_called()

    def test_controller_is_separate_from_native_cpu_budget(self):
        manifest=copy.deepcopy(self.manifest);manifest['controller_affinity']=[1]
        physical.write_json(self.root/'suite.json',manifest)
        for name in self.names:
            path=self.root/'monitor'/(name+'.json');record=summary.load(path)
            for sample in record['samples']:sample['controller_affinity']=[1]
            physical.write_json(path,record)
        result=summary.summarize(self.root);self.assertTrue(result['passed'],result['errors'])
        self.assertEqual(result['runs'][0]['telemetry']['controller_affinity'],[1])
        manifest['controller_affinity']=[52];physical.write_json(self.root/'suite.json',manifest)
        self.assertFalse(summary.summarize(self.root)['passed'])

    def test_empty_suite_and_unreported_failed_launch_are_rejected(self):
        physical.write_json(self.root/'monitor/unreported_mini_fftw_r1.json',dict(passed=False))
        self.assertFalse(summary.summarize(self.root)['passed'])
        manifest=copy.deepcopy(self.manifest);manifest['grids']=[];manifest['cases']={}
        physical.write_json(self.root/'suite.json',manifest)
        physical.write_json(self.root/'completion.json',dict(completed=[],failures=[],expected=0))
        self.assertFalse(summary.summarize(self.root)['passed'])


if __name__=='__main__':unittest.main(verbosity=2)
