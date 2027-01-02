#!/usr/bin/env python3
"""Small source-only fixtures for dev/host_cut.py. No CUDA tools needed."""
from pathlib import Path
import os
import re
import tempfile
import unittest

import host_cut

_INC_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"', re.M)
_KSHARD_RE = re.compile(r'/src/kshard\d+_tu\.cu$')


def _strip_non_code(text):
    """Replace comments, literals, and preprocessor directives with spaces."""
    out, i, last, n = [], 0, 0, len(text)
    search = host_cut._DIR_SCAN_RE.search
    while i < n:
        m = search(text, i)
        if m is None:
            break
        i = m.start()
        j = host_cut.skip(text, i)
        if j:
            out.append(text[last:i])
            out.append(' ')
            i = last = j
            continue
        i += 1
    out.append(text[last:])
    return ''.join(out)


def _cut_inline_templates(text, device):
    """Return {(namespace, name)} of inline/static template host functions cut by host_cut.cut()."""
    found = set()
    i = start = brace_depth = 0
    n = len(text)
    ns_stack, ns_depths = [], []
    search = host_cut._CUT_RE.search
    while i < n:
        m = search(text, i)
        if m is None:
            break
        i = m.start()
        j = host_cut.skip(text, i)
        if j:
            if text[i] == '#' and not text.startswith('#if LF_BODY_', i):
                start = j
            i = j
            continue
        c = text[i]
        if c == '(':
            e = host_cut.closing(text, i, '(', ')')
            i = n if e < 0 else e + 1
            continue
        if c == ';':
            start = i + 1
            i += 1
            continue
        if c == '}':
            if ns_depths and ns_depths[-1] == brace_depth:
                ns_depths.pop()
                ns_stack.pop()
            brace_depth -= 1
            start = i + 1
            i += 1
            continue
        if c != '{':
            i += 1
            continue
        head = host_cut.strip_head(text[start:i])
        nm = re.match(r'^(?:inline\s+)?namespace(?:\s+(\w+))?\s*$', head)
        if nm or head == 'extern "C"':
            brace_depth += 1
            if nm and nm.group(1):
                ns_stack.append(nm.group(1))
                ns_depths.append(brace_depth)
            i += 1
            start = i
            continue
        e = host_cut.closing(text, i)
        if e < 0:
            break
        body = text[i:e + 1]
        small = (body.count('\n') < host_cut.SHORT and re.match(r'(static\s+)?template\b', head)
                 or '\n' not in body and '(' not in body)
        if host_cut.host_function(head, device) and not small and host_cut.declaration(body) is not None:
            end_m = re.search(r'\)\s*(?:const|noexcept)?\s*$', head)
            if end_m:
                depth, p = 0, end_m.start()
                while p >= 0:
                    if head[p] == ')':
                        depth += 1
                    elif head[p] == '(':
                        depth -= 1
                        if depth == 0:
                            break
                    p -= 1
                prefix = head[:p] if p > 0 else ''
                words = set(re.findall(r'\w+', prefix))
                if 'template' in words and (words & {'inline', 'static'}):
                    name_m = re.search(r'(\w+)\s*(?:<[^<>]*>)?\s*$', prefix)
                    if name_m:
                        found.add(('::'.join(ns_stack), name_m.group(1)))
        i = start = e + 1
    return found


def find_uncut_h_cut_template_calls(root):
    """Find <port>/src/*.h files reachable from a kshard that call an inline/static template cut from a .cuh."""
    jobs = host_cut.collect_files(str(root))
    files = {}
    for rel in jobs:
        p = rel.replace(os.sep, '/')
        with open(os.path.join(root, rel), encoding='utf-8', errors='surrogateescape') as f:
            files[p] = f.read()
    device = host_cut.device_macros(files.values())
    cut_cache, code_cache, ids_cache = {}, {}, {}
    hits, seen = [], set()
    for ks in sorted(p for p in files if _KSHARD_RE.search(p)):
        reach, q = set(), [ks]
        while q:
            cur = q.pop()
            if cur in reach or cur not in files:
                continue
            reach.add(cur)
            d = os.path.dirname(cur)
            for inc in _INC_RE.findall(files[cur]):
                tgt = os.path.normpath(os.path.join(d, inc)).replace(os.sep, '/')
                if tgt in files and tgt not in reach:
                    q.append(tgt)
        tmpls = {}
        for p in sorted(reach):
            if p.endswith('.cuh'):
                if p not in cut_cache:
                    cut_cache[p] = _cut_inline_templates(files[p], device)
                for key in cut_cache[p]:
                    tmpls.setdefault(key, p)
        if not tmpls:
            continue
        for p in sorted(reach):
            if not (p.endswith('.h') and '/src/' in p and p.split('/')[0] in host_cut.PORTS):
                continue
            if p not in code_cache:
                code = _strip_non_code(files[p])
                code_cache[p] = code
                ids_cache[p] = set(re.findall(r'\w+', code))
            code, ids = code_cache[p], ids_cache[p]
            for (ns, fn), cp in sorted(tmpls.items()):
                if fn not in ids or (p, ns, fn) in seen:
                    continue
                if ns:
                    matched = bool(re.search(rf'\b{re.escape(ns)}::{re.escape(fn)}\s*(?:<|\()', code))
                    if not matched and re.search(rf'\bnamespace\s+{re.escape(ns.split("::")[-1])}\b', code):
                        matched = bool(re.search(rf'(?<!::)(?<!\.)(?<!->)\b{re.escape(fn)}\s*(?:<|\()', code))
                else:
                    matched = bool(re.search(rf'(?<!::)(?<!\.)(?<!->)\b{re.escape(fn)}\s*(?:<|\()', code))
                if matched:
                    seen.add((p, ns, fn))
                    hits.append((p, f'{ns}::{fn}' if ns else fn, cp))
    return hits


class CutTests(unittest.TestCase):
    def cut(self, text, *headers):
        result = host_cut.cut(text, host_cut.device_macros([text, *headers]))
        self.assertEqual(text.count('\n'), result.count('\n'))
        return result

    def test_brace_in_one_branch(self):
        src = ('#if A\ninline void f(int* p, int n) {\n#else\ninline void f(int* p) {\n#endif\n#if A\n  if (!p) {\n    p = get();\n#else\n'
               '  p = get();\n#endif\n    use(p);\n#if A\n  }\n#endif\n  for (int i = 0; i < 4; i++) {\n    use(p + i);\n  }\n}\nint after;\n')
        got = self.cut(src)
        self.assertNotIn('use', got)
        self.assertNotIn('for', got)
        self.assertEqual([l for l in got.split('\n') if l.strip()],
                         ['#if A', 'inline void f(int* p, int n) ;', '#else', 'inline void f(int* p) ;', '#endif', 'int after;'])

    def test_only_definition_stays(self):
        src = '#if LF_KSHARD == 6\nconst float* table() { return symbol(T); }\n#else\nconst float* table();\n#endif\n'
        self.assertEqual(self.cut(src), src)

    def test_one_line_without_a_call_stays(self):
        src = 'inline FILE* err() { return stderr; }\ninline int two() { return one() + one(); }\n'
        self.assertEqual(self.cut(src), src[:src.index('inline int two')] + 'inline int two() ;\n')

    def test_device_aliases_across_headers(self):
        header = ('#define ATTR DEV\n#define DEV __device__\n'
                  '#define GL(x) __global__ \\\n __launch_bounds__(x)\n'
                  '#define EXPORT GL\n#define CYCLE D\n#define D CYCLE\n')
        src = ('ATTR inline int add(int a) { return a + 1; }\n'
               'EXPORT(32) void copy(int* p) { *p = add(1); }\n'
               'inline int host(int a) { return add(a); }\n')
        self.assertEqual(self.cut(src, header), src[:src.index('inline int host')] + 'inline int host(int a) ;\n')

    def test_multiline_host_body_and_namespace(self):
        src = ('namespace demo {\n'
               'inline void host(int i = int{0}) {\n'
               '  const char *s = R"tag(})tag"; /* { */\n'
               '  if (i) { /* } */ }\n'
               '}\n'
               '__global__ void kernel() { }\n}\n')
        changed = self.cut(src)
        self.assertIn('inline void host(int i = int{0}) ;\n', changed)
        self.assertNotIn('R"tag', changed)
        self.assertEqual(src.splitlines()[5:], changed.splitlines()[5:])

    def test_keep_required_definitions(self):
        src = ('constexpr int n() { return 1; }\n'
               'auto deduced() { return n(); }\n'
               'struct A { int g() { return 1; } int f(); };\n'
               'int A::f() { return n(); }\n'
               'template <class T> T small(T x) { return x; }\n'
               '__host__ __device__ inline void both() { }\n')
        self.assertEqual(src, self.cut(src))

    def test_body_defines_and_conditional_includes(self):
        src = ('inline void host() {\n#if USE\n#define TILE 4\n#else\n'
               '#define TILE 8\n#endif\n int unused = TILE;\n}\n')
        changed = self.cut(src)
        self.assertIn('#if USE\n#define TILE 4\n#else\n#define TILE 8\n#endif', changed)
        self.assertNotIn('unused', changed)
        inc = 'inline void host() {\n#include "macros.inc"\n}\n'
        self.assertEqual(inc, self.cut(inc))
        dual = ('#if USE\ninline void first() {\n#else\ninline void second() {\n#endif\n'
                '#define TILE 8\n}\n')
        self.assertEqual(dual, self.cut(dual))

    def test_copy_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'cut'
            source = root / 'driver.cu'
            source.write_text('driver')
            with self.assertRaises(ValueError):
                host_cut.prepare_copy(root, root, ['driver.cu'])
            with self.assertRaises(ValueError):
                host_cut.prepare_copy(out, root, ['driver.cu'])
            self.assertEqual(source.read_text(), 'driver')
            out.mkdir()
            note = out / 'note.txt'
            note.write_text('keep')
            with self.assertRaises(ValueError):
                host_cut.prepare_copy(root, out, ['driver.cu'])
            self.assertEqual(note.read_text(), 'keep')

    def test_forget_only_previous_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'cut'
            host_cut.prepare_copy(root, out, ['old.cuh', 'driver.cu'])
            for name in ['old.cuh', 'driver.cu', 'extra.h']:
                (out / name).write_text(name)
            host_cut.prepare_copy(root, out, ['driver.cu'])
            self.assertFalse((out / 'old.cuh').exists())
            self.assertEqual((out / 'driver.cu').read_text(), 'driver.cu')
            self.assertEqual((out / 'extra.h').read_text(), 'extra.h')
            with self.assertRaises(ValueError):
                host_cut.prepare_copy(root, out, ['driver.cu', 'extra.h'])

    def test_changed_text_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'test.cuh'
            dst = Path(tmp) / 'out/test.cuh'
            src.write_text('inline void host() { f(1); }\n')
            job = (str(src), str(dst), {'__global__', '__device__'})
            host_cut.one(job)
            before = dst.stat()
            src.write_text('inline void host() { f(2); }\n')
            host_cut.one(job)
            self.assertEqual(dst.read_text(), 'inline void host() ;\n')
            self.assertEqual((before.st_ino, before.st_mtime_ns),
                             (dst.stat().st_ino, dst.stat().st_mtime_ns))
            src.write_text('__global__ void kernel() { int x = 2; }\n')
            host_cut.one(job)
            self.assertEqual(dst.read_text(), src.read_text())

    def test_cut_host_with_conditional_params(self):
        src = (
            'inline bool foo(int a\n'
            '#if FLAG_A && \\\n'
            '    FLAG_B\n'
            ', int b = 0\n'
            '#else\n'
            ', int c = 1\n'
            '#endif\n'
            ') {\n'
            '  call(a);\n'
            '  return true;\n'
            '}\n'
        )
        out = self.cut(src)
        self.assertNotIn('call(a)', out)
        self.assertIn('#if FLAG_A && \\\n    FLAG_B\n, int b = 0\n#else\n, int c = 1\n#endif\n) ;', out)
        # Conditional __device__ macro inside header must still exclude the cut.
        dev = (
            'inline void bar(int a\n'
            '#if USE_DEV\n'
            ', __device__ int* p\n'
            '#endif\n'
            ') {\n'
            '  call(a);\n'
            '}\n'
        )
        self.assertEqual(dev, self.cut(dev))

    def test_half_guard_and_forms(self):
        src = (
            '__global__ void plainK(int n)\n#if LF_OWN(0)\n{ int x = n; }\n#else\n;\n#endif\n'
            'template <int T> __global__ void tmplK(int n) { int x = T + n; }\n'
            'static __global__ void touchK() {}\n'
        )
        out = host_cut.cut(src, {'__global__', '__device__'}, half_guard=True)
        self.assertIn('#if !defined(LF_KSHARD_HALF) || LF_KSHARD_HALF == 1\n{ int x = n; }\n#else\n;\n#endif', out)
        self.assertNotIn('LF_KSHARD_HALF == 1\n{ int x = T + n; }', out)
        self.assertNotIn('LF_KSHARD_HALF == 1\n{}', out)
        inc = '// header\n' + ''.join(f'template __global__ void k<{i}>();\n' for i in range(5))
        s2 = host_cut.split_kshard_forms(inc, 2)
        self.assertIn('#if !defined(LF_KSHARD_HALF)\n' + inc.rstrip('\n') + '\n#elif LF_KSHARD_HALF == 1', s2)
        self.assertIn('#elif LF_KSHARD_HALF == 2', s2)
        # Partition is disjoint and covers every form (1 in unhalved branch + 1 in h1/h2).
        for i in range(5):
            self.assertEqual(s2.count(f'void k<{i}>();'), 2)
        # Balanced #if ... #endif blocks stay intact inside one half; stray directives bail out.
        guarded = '// header\n#if FLAG\ntemplate __global__ void k<0>();\n#endif\ntemplate __global__ void k<1>();\n'
        sg = host_cut.split_kshard_forms(guarded, 2)
        self.assertIn('#elif LF_KSHARD_HALF == 1', sg)
        self.assertIn('#elif LF_KSHARD_HALF == 2', sg)
        self.assertEqual(sg.count('void k<0>();'), 2)
        self.assertEqual(sg.count('void k<1>();'), 2)
        self.assertEqual(sg.count('#if FLAG'), 2)
        unbalanced = '// header\n#if FLAG\ntemplate __global__ void k<0>();\ntemplate __global__ void k<1>();\n'
        self.assertEqual(host_cut.split_kshard_forms(unbalanced, 2), unbalanced)

    def test_cut_after_conditional_open_paren(self):
        src = (
            '__global__ void\n'
            '#if OPT\n'
            'kern(int a,\n'
            '#else\n'
            'kern(float a,\n'
            '#endif\n'
            '     int b) { int x = b; }\n'
            'inline void hostAfter() {\n'
            '  call(1);\n'
            '}\n'
        )
        out = self.cut(src)
        self.assertIn('int x = b;', out)
        self.assertNotIn('call(1)', out)

    def test_head_in_both_branches_with_brace_default(self):
        src = ('#if FLAG\ninline void foo(int a, const F& f = {}, int b = 0) {\n#else\n'
               'inline void foo(int a, const F& f = {}) {\n#endif\n  call(a);\n}\ninline void after() { other(); }\n')
        out = self.cut(src)
        self.assertTrue(out.startswith(src[:src.index('inline void after')]))      # left whole, both heads
        self.assertNotIn('other()', out)

    def test_warm_cache_skips_unchanged_and_rebuilds_edited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            out = Path(tmp) / 'cut'
            (root / 'af3' / 'src').mkdir(parents=True)
            hdr = root / 'af3' / 'src' / 'h.cuh'
            hdr.write_text('inline void h() {\n  f(1);\n}\n')
            host_cut.main(str(root), str(out))
            cut_hdr = out / 'af3' / 'src' / 'h.cuh'
            self.assertTrue((out / '.host-cut-cache.json').is_file())
            self.assertNotIn('f(1)', cut_hdr.read_text())
            before = cut_hdr.stat()
            host_cut.main(str(root), str(out))
            self.assertEqual((before.st_ino, before.st_mtime_ns),
                             (cut_hdr.stat().st_ino, cut_hdr.stat().st_mtime_ns))
            hdr.write_text('__global__ void k() {\n  g(2);\n}\n')
            host_cut.main(str(root), str(out))
            self.assertIn('g(2)', cut_hdr.read_text())

    def test_uncut_h_calling_cut_inline_template_is_detected(self):
        long_body = '{\n' + '  sink(i);\n' * host_cut.SHORT + '}\n'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            src = root / 'af3' / 'src'
            src.mkdir(parents=True)
            (src / 'helper.cuh').write_text(
                f'namespace mj {{\ntemplate <class Fn>\ninline void forRanges(int i, Fn&& f) {long_body}}}\n'
                f'namespace ptc {{\ntemplate <bool P = false>\nconst int* kMajor(int i) {long_body}}}\n'
            )
            (src / 'bad_host.h').write_text(
                '#include "helper.cuh"\ninline void caller(int n) { mj::forRanges(n, []{}); }\n'
            )
            (src / 'ok_host.h').write_text(
                '#include "helper.cuh"\ninline void callerOk(int n) { (void)ptc::kMajor(n); }\n'
            )
            (src / 'kshard1_tu.cu').write_text('#include "bad_host.h"\n#include "ok_host.h"\n')
            hits = find_uncut_h_cut_template_calls(root)
            self.assertEqual(hits, [('af3/src/bad_host.h', 'mj::forRanges', 'af3/src/helper.cuh')])
            # Renaming the host header to .cuh lets host_cut.py strip the caller too.
            (src / 'bad_host.h').rename(src / 'bad_host.cuh')
            (src / 'kshard1_tu.cu').write_text('#include "bad_host.cuh"\n#include "ok_host.h"\n')
            self.assertEqual(find_uncut_h_cut_template_calls(root), [])

    def test_repo_no_uncut_h_calls_cut_inline_template(self):
        repo = Path(__file__).resolve().parent.parent
        hits = find_uncut_h_cut_template_calls(repo)
        self.assertEqual(
            hits, [],
            'Uncut .h reachable from a kshard calls a cut inline/static template (rename to .cuh): '
            + ', '.join(f'{h} -> {sym} ({cuh})' for h, sym, cuh in hits),
        )


if __name__ == '__main__':
    unittest.main()
