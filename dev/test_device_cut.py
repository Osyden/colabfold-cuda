#!/usr/bin/env python3
"""Unit tests for dev/device_cut.py."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_cut
import host_cut


class DeviceCutTest(unittest.TestCase):
    def test_strips_global_and_pure_device_keeps_host_and_hd(self):
        src = (
            '#define MY_HD __host__ __device__\n'
            '#define MY_DEV __device__ __forceinline__\n'
            '__global__ void __launch_bounds__(256, 2)\n'
            'guardedK(int n)\n'
            '#if LF_OWN(1)\n'
            '{\n'
            '  int x = n + 1;\n'
            '  (void)x;\n'
            '}\n'
            '#else\n'
            ';\n'
            '#endif\n'
            '\n'
            '__global__ void directK(float* p) {\n'
            '  p[0] = 1.0f;\n'
            '}\n'
            '\n'
            'static MY_DEV float pureDev(float x) {\n'
            '  return x * 2.0f;\n'
            '}\n'
            '\n'
            'MY_HD inline int bothSides(int x) {\n'
            '  return x + 3;\n'
            '}\n'
            '\n'
            '__device__ constexpr int devConstexpr(int x) {\n'
            '  return x + 4;\n'
            '}\n'
            '\n'
            '__device__ auto devAuto(int x) {\n'
            '  return x + 5;\n'
            '}\n'
            '\n'
            '__device__ int devVarInit = 42;\n'
            '\n'
            'inline void hostLauncher(float* p) {\n'
            '  directK<<<1, 1>>>(p);\n'
            '}\n'
        )
        dev = host_cut.device_macros([src])
        host = device_cut.host_macros([src])
        self.assertIn('MY_DEV', dev)
        self.assertIn('MY_HD', dev)
        self.assertIn('MY_HD', host)
        out = device_cut.cut_device(src, dev, host)
        self.assertEqual(out.count('\n'), src.count('\n'))
        self.assertNotIn('int x = n + 1;', out)
        self.assertNotIn('p[0] = 1.0f;', out)
        self.assertNotIn('return x * 2.0f;', out)
        self.assertIn('return x + 3;', out)
        self.assertIn('return x + 4;', out)
        self.assertIn('return x + 5;', out)
        self.assertIn('devVarInit = 42;', out)
        self.assertIn('directK<<<1, 1>>>(p);', out)

    def test_keeps_raw_string_with_fake_define_intact(self):
        src = (
            '__device__ const char* rawDoc() {\n'
            '  return R"(\n'
            '#define NOT_A_MACRO 1\n'
            ')";\n'
            '}\n'
        )
        out = device_cut.cut_device(src, {'__device__', '__global__'}, {'__host__'})
        self.assertEqual(out, src)

    def test_macro_terminated_probe_does_not_bleed_into_next_host_function(self):
        src = (
            '#define LF_PROBE_FN __global__\n'
            '#define LF_PROBE_BODY ;\n'
            'LF_PROBE_FN void fp8ProbeK() LF_PROBE_BODY\n'
            'inline bool fp8Tensor() {\n'
            '  return true;\n'
            '}\n'
        )
        dev = host_cut.device_macros([src])
        host = device_cut.host_macros([src])
        out = device_cut.cut_device(src, dev, host)
        self.assertEqual(out, src)

    def test_main_writes_manifest_line_directive_and_preserves_mtime(self):
        with tempfile.TemporaryDirectory() as td:
            repo = os.path.join(td, 'repo')
            out = os.path.join(td, 'dcut')
            os.makedirs(os.path.join(repo, 'af3', 'src'))
            cu = os.path.join(repo, 'af3', 'src', 'af3.cu')
            hdr = os.path.join(repo, 'af3', 'src', 'k.cuh')
            with open(hdr, 'w') as f:
                f.write('__global__ void k() {\n  int a = 1;\n  (void)a;\n}\ninline void hostFn() { k<<<1,1>>>(); }\n')
            with open(cu, 'w') as f:
                f.write('#include "k.cuh"\nint main() { hostFn(); return 0; }\n')
            device_cut.main(repo, out)
            self.assertTrue(os.path.isfile(os.path.join(out, '.device-cut-files.json')))
            cut_hdr = os.path.join(out, 'af3', 'src', 'k.cuh')
            with open(hdr) as f:
                orig_lines = f.read().count('\n')
            with open(cut_hdr) as f:
                text = f.read()
            self.assertEqual(text.count('\n'), orig_lines)
            self.assertNotIn('int a = 1;', text)
            self.assertIn('hostFn()', text)
            # Re-running after an edit inside the kernel body leaves the cut header byte-identical if line count matches.
            os.utime(cut_hdr, (1_000_000, 1_000_000))
            with open(hdr, 'w') as f:
                f.write('__global__ void k() {\n  int a = 2;\n  (void)a;\n}\ninline void hostFn() { k<<<1,1>>>(); }\n')
            device_cut.main(repo, out)
            self.assertEqual(int(os.path.getmtime(cut_hdr)), 1_000_000)

    def test_conditional_params_and_dual_head_brace_default(self):
        src = (
            '__global__ void condParamK(int a\n'
            '#if FLAG_A && \\\n'
            '    FLAG_B\n'
            ', int b = 0\n'
            '#endif\n'
            ') {\n'
            '  int x = a + 1;\n'
            '  (void)x;\n'
            '}\n'
            '__global__ void\n'
            '#if OPT\n'
            'splitParenK(int a,\n'
            '#else\n'
            'splitParenK(float a,\n'
            '#endif\n'
            '            int b) {\n'
            '  int y = b + 2;\n'
            '  (void)y;\n'
            '}\n'
            '#if FLAG\n'
            'inline void dualHost(int a, const F& f = {}, int b = 0) {\n'
            '#else\n'
            'inline void dualHost(int a, const F& f = {}) {\n'
            '#endif\n'
            '  call(a);\n'
            '}\n'
            '__device__ int afterDual(int z) {\n'
            '  return z * 7;\n'
            '}\n'
        )
        out = device_cut.cut_device(src, {'__device__', '__global__'}, {'__host__'})
        self.assertEqual(out.count('\n'), src.count('\n'))
        self.assertNotIn('int x = a + 1;', out)
        self.assertIn('int y = b + 2;', out)
        self.assertIn('call(a);', out)
        self.assertNotIn('return z * 7;', out)

    def test_warm_cache_skips_unchanged_and_rebuilds_edited(self):
        with tempfile.TemporaryDirectory() as td:
            repo = os.path.join(td, 'repo')
            out = os.path.join(td, 'dcut')
            os.makedirs(os.path.join(repo, 'af3', 'src'))
            hdr = os.path.join(repo, 'af3', 'src', 'k.cuh')
            with open(hdr, 'w') as f:
                f.write('__global__ void k() {\n  int a = 1;\n}\n')
            device_cut.main(repo, out)
            cut_hdr = os.path.join(out, 'af3', 'src', 'k.cuh')
            self.assertTrue(os.path.isfile(os.path.join(out, '.device-cut-cache.json')))
            os.utime(cut_hdr, (2_000_000, 2_000_000))
            device_cut.main(repo, out)
            self.assertEqual(int(os.path.getmtime(cut_hdr)), 2_000_000)
            with open(hdr, 'w') as f:
                f.write('inline void h() { f(); }\n')
            device_cut.main(repo, out)
            with open(cut_hdr) as f:
                self.assertIn('inline void h()', f.read())

    def test_nested_launch_bounds_array_ref_template_ops_and_cond_head(self):
        src = (
            'template <int R, int C, int MINB = (C <= 128 && (R == 4 || R == 5)) ? 2 : 1>\n'
            '__global__ void __launch_bounds__(R * 128 + ((R == 5 || (C == 64 && MINB == 2)) ? 128 : 32), MINB)\n'
            'nestedLbK(int n) {\n'
            '  int body1 = n + 1;\n'
            '  (void)body1;\n'
            '}\n'
            'template <int SD>\n'
            '__device__ __forceinline__ void wgmmaHelper(float (&d)[128], uint64_t da) {\n'
            '  d[0] += (float)da;\n'
            '}\n'
            '#if OPT\n'
            'template <int C, bool X = false>\n'
            '__global__ void __launch_bounds__(256, X ? 2 : 1) condHeadK(int n)\n'
            '#else\n'
            'template <int C>\n'
            '__global__ void __launch_bounds__(256, 1) condHeadK(int n)\n'
            '#endif\n'
            '#if LF_OWN(1)\n'
            '{\n'
            '  int body2 = n + 2;\n'
            '  (void)body2;\n'
            '}\n'
            '#else\n'
            ';\n'
            '#endif\n'
        )
        out = device_cut.cut_device(src, {'__device__', '__global__'}, {'__host__'})
        self.assertEqual(out.count('\n'), src.count('\n'))
        self.assertNotIn('int body1', out)
        self.assertNotIn('d[0] +=', out)
        self.assertNotIn('int body2', out)


if __name__ == '__main__':
    unittest.main()
