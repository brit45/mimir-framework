"""Launcher affinity tests with synthetic cpusets and an isolated executable."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('cpu_topology', ROOT/'scripts/modules/cpu_topology.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TopologyTest(unittest.TestCase):
    def test_synthetic_cpuset_order_and_unknown(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for cpu in range(12):
                base = root/('cpu'+str(cpu));(base/'topology').mkdir(parents=True)
                for field,value in [('physical_package_id',0),('die_id',0),('core_id',cpu//2)]:
                    (base/'topology'/field).write_text(str(value))
                cache=base/'cache/index3';cache.mkdir(parents=True)
                for field,value in [('level','3'),('type','Unified'),('shared_cpu_list','0-5' if cpu<6 else '6-11')]:
                    (cache/field).write_text(value)
            result=module.discover(range(12),root)
            self.assertEqual(result['physical'],6)
            self.assertEqual(result['ordered'],[0,2,4,6,8,10,1,3,5,7,9,11])
            self.assertEqual(result['cache_core_counts'],[3])
            self.assertEqual(module.discover({1,2,3,6},root)['ordered'],[1,2,6,3])
            self.assertEqual(module.discover({20,21},root)['physical'],0)

    def launcher(self, **variables):
        with tempfile.TemporaryDirectory() as name:
            probe=Path(name)/'probe'
            probe.write_text('#!/usr/bin/env python3\nimport os,json\nprint(json.dumps({k:v for k,v in os.environ.items() if k.startswith(("OMP_","GOMP_","MIMIR_CPU_"))}))\n')
            probe.chmod(0o755)
            environment={k:v for k,v in os.environ.items() if not k.startswith(('OMP_','GOMP_','MIMIR_CPU_'))}
            environment.update(variables)
            environment['MIMIR_EXECUTABLE']=str(probe)
            result=subprocess.run(['bash',str(ROOT/'run_mimir.sh')],env=environment,text=True,capture_output=True,check=True)
            return json.loads(result.stdout.splitlines()[-1])

    def test_defaults_are_consistent_and_passive(self):
        result=self.launcher(OMP_NUM_THREADS='6')
        self.assertEqual(result['OMP_PROC_BIND'],'close')
        self.assertTrue(result['OMP_PLACES'])
        self.assertNotIn('GOMP_CPU_AFFINITY',result)
        self.assertEqual(result['OMP_WAIT_POLICY'],'passive')
        self.assertEqual(result['OMP_NUM_THREADS'],'6')

    def test_user_affinity_and_wait_are_authoritative(self):
        result=self.launcher(OMP_NUM_THREADS='3',OMP_PROC_BIND='false',OMP_PLACES='{0}',OMP_WAIT_POLICY='active',GOMP_CPU_AFFINITY='0')
        self.assertEqual(result['OMP_PROC_BIND'],'false')
        self.assertEqual(result['OMP_PLACES'],'{0}')
        self.assertEqual(result['GOMP_CPU_AFFINITY'],'0')
        self.assertEqual(result['OMP_WAIT_POLICY'],'active')
        result=self.launcher(GOMP_CPU_AFFINITY='0')
        self.assertNotIn('OMP_PROC_BIND',result)
        self.assertNotIn('OMP_PLACES',result)

    def test_auto_binding_can_be_disabled_and_mpi_keeps_rank_placement(self):
        for variables in [{'MIMIR_CPU_AFFINITY':'none'},{'OMPI_COMM_WORLD_SIZE':'2'}]:
            result=self.launcher(**variables)
            self.assertNotIn('OMP_PROC_BIND',result)
            self.assertNotIn('OMP_PLACES',result)
            self.assertNotIn('GOMP_CPU_AFFINITY',result)


if __name__=='__main__':unittest.main()
