# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
from concurrent.futures import Future
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(_REPO_ROOT), str(_REPO_ROOT / "xllm")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from compiler.tilelang.common.manifest import KernelAbi, KernelAbiParameter, KernelVariantManifest  # noqa: E402
from compiler.tilelang.common.spec import DispatchField, KernelSpec, TilelangKernel  # noqa: E402
from compiler.tilelang.targets.ascend import fast_cache, kernel_family_builder  # noqa: E402
from compiler.tilelang.targets.ascend.kernel_registry import RegisteredKernelFamily  # noqa: E402
from compiler.tilelang.targets.ascend.toolchain import AscendBuildContext  # noqa: E402

from scripts.build_support import utils as build_utils  # noqa: E402


def _make_fake_repo(root: Path) -> Path:
    tl_dir = root / "xllm" / "compiler" / "tilelang" / "targets" / "ascend" / "aot"
    tl_dir.mkdir(parents=True, exist_ok=True)
    (tl_dir / "sample_kernel.py").write_text("KERNEL_VERSION = 1\n", encoding="utf-8")
    pycache = tl_dir / "__pycache__"
    pycache.mkdir(exist_ok=True)
    (pycache / "sample_kernel.cpython-312.pyc").write_bytes(b"ignored")

    impl_dir = root / "xllm" / "python" / "kernels_npu" / "tilelang"
    impl_dir.mkdir(parents=True, exist_ok=True)
    (impl_dir / "sample_kernel.py").write_text("IMPL_VERSION = 1\n", encoding="utf-8")
    return root


def _populate_fake_output(
    output_root: Path,
    family: str = "demo_kernel",
    *,
    source_text: str = "// generated kernel\n",
    binary_bytes: bytes = b"\x7fELFfake-object-bytes",
) -> Path:
    resolved_root = output_root.resolve()
    fam_dir = resolved_root / "targets" / "ascend" / family
    vdir = fam_dir / "fp16_bs1"
    vdir.mkdir(parents=True, exist_ok=True)
    gen_src = vdir / f"{family}_fp16_bs1_kernel.cpp"
    comp_bin = vdir / f"{family}_fp16_bs1_kernel.o"
    gen_src.write_text(source_text, encoding="utf-8")
    comp_bin.write_bytes(binary_bytes)
    (fam_dir / "variants.inc").write_text("// variants\n", encoding="utf-8")
    (fam_dir / "registry.inc").write_text("// registry\n", encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "target": "ascend",
        "kernel_name": family,
        "output_dir": str(fam_dir),
        "variants_inc": str(fam_dir / "variants.inc"),
        "registry_inc": str(fam_dir / "registry.inc"),
        "dispatch_schema": [],
        "kernel_abi": {"entry": "demo"},
        "variants": [
            {
                "variant_key": "fp16_bs1",
                "generated_source": str(gen_src),
                "compiled_binary": str(comp_bin),
                "entry_symbol": "demo_fp16_bs1",
                "cache_key": "deadbeef",
            }
        ],
    }
    (fam_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return fam_dir


def _make_fake_family(
    worktree: Path,
    name: str,
    dep_text: str,
    *,
    variant_keys: tuple[str, ...] = ("bs1",),
) -> RegisteredKernelFamily:
    aot_file = worktree / "xllm" / "compiler" / "tilelang" / "targets" / "ascend" / "aot" / f"{name}.py"
    impl_file = worktree / "xllm" / "python" / "kernels_npu" / "tilelang" / f"{name}.py"
    aot_file.parent.mkdir(parents=True, exist_ok=True)
    impl_file.parent.mkdir(parents=True, exist_ok=True)
    aot_file.write_text(f"# aot wrapper for {name}\n", encoding="utf-8")
    impl_file.write_text(dep_text, encoding="utf-8")

    impl_mod = ModuleType(f"fake_impl_{name}")
    impl_mod.__file__ = str(impl_file)
    aot_mod = ModuleType(f"fake_aot_{name}")
    aot_mod.__file__ = str(aot_file)
    aot_mod.DEPENDENCY_MODULES = (impl_mod,)

    class _DummyKernel(TilelangKernel):
        KERNEL_NAME = name
        DISPATCH_SCHEMA = [DispatchField("bs", "int32")]

    schema = [DispatchField("bs", "int32")]
    spec_pairs = []
    for idx, vkey in enumerate(variant_keys, start=1):
        spec = KernelSpec(variant_key=vkey, specialization={"bs": idx}, kernel_name=name, target="ascend")
        compile_spec = spec.to_compile_spec(module_name=name, dispatch_schema=schema)
        spec_pairs.append((compile_spec, spec))
    return RegisteredKernelFamily(
        module=aot_mod,
        kernel_cls=_DummyKernel,
        module_name=name,
        kernel_name=name,
        dispatch_schema=schema,
        spec_pairs=spec_pairs,
    )


def _make_fake_context(bisheng_path: Path) -> AscendBuildContext:
    return AscendBuildContext(
        device="a3",
        bisheng_arch="dav-2201",
        bisheng_executable=str(bisheng_path),
        bisheng_compile_flags=("--npu-arch=dav-2201", "-O2"),
        toolchain_options={"bisheng_arch": "dav-2201", "device": "a3"},
        fingerprint={
            "target": "ascend",
            "tl_root": "/opt/tilelang",
            "npu_home_path": "/opt/cann",
            "bisheng_executable": str(bisheng_path),
            "bisheng_arch": "dav-2201",
            "device": "a3",
        },
        include_dirs=["/opt/cann/include"],
    )


def test_resolve_tilelang_cache_dir_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    explicit = tmp_path / "explicit-cache"
    monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", str(explicit))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("CCACHE_DIR", raising=False)
    assert fast_cache.resolve_tilelang_cache_dir() == explicit.resolve()

    for disabled in ("", "0", "false", "FALSE", "none", "off"):
        monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", disabled)
        assert fast_cache.resolve_tilelang_cache_dir() is None

    monkeypatch.delenv("XLLM_TILELANG_CACHE_DIR", raising=False)
    xdg_dir = tmp_path / "xdg-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    # CCACHE_DIR (e.g. /ccache in containers) must never redirect cache to /tilelang-cache.
    monkeypatch.setenv("CCACHE_DIR", "/ccache")
    assert fast_cache.resolve_tilelang_cache_dir() == (xdg_dir / "xllm" / "tilelang").resolve()

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert fast_cache.resolve_tilelang_cache_dir() == (Path.home() / ".cache" / "xllm" / "tilelang").resolve()


def test_find_bisheng_checks_cann_ccec_compiler_subdirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cann_root = tmp_path / "cann"
    bisheng = cann_root / "compiler" / "ccec_compiler" / "bin" / "bisheng"
    bisheng.parent.mkdir(parents=True)
    bisheng.write_bytes(b"#!/bin/sh\n")

    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "NPU_HOME_PATH", "NPU_TOOLKIT_HOME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NPU_TOOLKIT_HOME", str(cann_root))
    with mock.patch.object(fast_cache.shutil, "which", return_value=None):
        assert fast_cache._find_bisheng_path() == bisheng.resolve()


def test_fingerprint_tracks_sources_impls_device_kernels_and_toolchain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo = _make_fake_repo(tmp_path / "repo")
    tl_install = tmp_path / "tilelang_pkg"
    tl_lib = tl_install / "lib" / "libtilelang.so"
    tl_lib.parent.mkdir(parents=True)
    tl_lib.write_bytes(b"v1-tilelang-so")
    tl_header = tl_install / "src" / "tl_templates" / "ascend" / "common.h"
    tl_header.parent.mkdir(parents=True)
    tl_header.write_text("#define TL_VER 1\n", encoding="utf-8")

    cann_root = tmp_path / "cann"
    cann_ver = cann_root / "compiler" / "version.info"
    cann_ver.parent.mkdir(parents=True)
    cann_ver.write_text("Version=9.1.0\n", encoding="utf-8")

    bisheng = tmp_path / "bisheng"
    bisheng.write_bytes(b"v1-bisheng")

    for key in ("ASCEND_TOOLKIT_HOME", "NPU_HOME_PATH", "NPU_TOOLKIT_HOME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ASCEND_HOME_PATH", str(cann_root))
    monkeypatch.setenv("TL_ROOT", str(tl_install))
    with mock.patch.object(fast_cache, "_find_bisheng_path", return_value=bisheng):
        fp_a3 = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3")
        fp_a3_upper = fast_cache.compute_tilelang_tree_fingerprint(repo, " A3 ")
        assert fp_a3 == fp_a3_upper

        # Changing __pycache__ does not change fingerprint.
        (repo / "xllm/compiler/tilelang/targets/ascend/aot/__pycache__/extra.py").write_text("x", encoding="utf-8")
        assert fast_cache.compute_tilelang_tree_fingerprint(repo, "a3") == fp_a3

        # Device and kernel subsets change fingerprint; [] must not alias None ("*").
        assert fast_cache.compute_tilelang_tree_fingerprint(repo, "a2") != fp_a3
        assert fast_cache.compute_tilelang_tree_fingerprint(repo, "a3", []) != fp_a3
        fp_sub_1 = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3", ["k2", "k1"])
        fp_sub_2 = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3", ["k1", "k2", "k1"])
        assert fp_sub_1 == fp_sub_2
        assert fp_sub_1 != fp_a3

        # Toolchain env changes invalidate fingerprint.
        monkeypatch.setenv("NPU_HOME_PATH", "/opt/cann-next")
        assert fast_cache.compute_tilelang_tree_fingerprint(repo, "a3") != fp_a3
        monkeypatch.delenv("NPU_HOME_PATH", raising=False)
        assert fast_cache.compute_tilelang_tree_fingerprint(repo, "a3") == fp_a3

        # In-place updates to libtilelang.so, common.h, version.info, or bisheng invalidate fingerprint.
        tl_lib.write_bytes(b"v2-tilelang-so-upgraded")
        fp_after_tl = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3")
        assert fp_after_tl != fp_a3

        tl_header.write_text("#define TL_VER 2\n// patched header\n", encoding="utf-8")
        fp_after_hdr = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3")
        assert fp_after_hdr != fp_after_tl

        cann_ver.write_text("Version=9.2.0\n", encoding="utf-8")
        fp_after_cann_ver = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3")
        assert fp_after_cann_ver != fp_after_hdr

        bisheng.write_bytes(b"v2-bisheng-upgraded")
        fp_after_bisheng = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3")
        assert fp_after_bisheng != fp_after_cann_ver

        # Modifying AOT wrapper source invalidates fingerprint.
        (repo / "xllm/compiler/tilelang/targets/ascend/aot/sample_kernel.py").write_text(
            "KERNEL_VERSION = 2\n", encoding="utf-8"
        )
        fp_after_aot = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3")
        assert fp_after_aot != fp_after_bisheng

        # Modifying real kernel implementation under xllm/python/kernels_npu/tilelang invalidates fingerprint.
        (repo / "xllm/python/kernels_npu/tilelang/sample_kernel.py").write_text("IMPL_VERSION = 2\n", encoding="utf-8")
        fp_after_impl = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3")
        assert fp_after_impl != fp_after_aot


def test_all_registered_aot_imports_covered_by_fingerprint_roots() -> None:
    aot_dir = _REPO_ROOT / "xllm" / "compiler" / "tilelang" / "targets" / "ascend" / "aot"
    covered_roots = [(_REPO_ROOT / root).resolve() for root in fast_cache.TILELANG_FINGERPRINT_SOURCE_ROOTS]
    aot_files = sorted(p for p in aot_dir.glob("*.py") if p.name not in ("__init__.py", "utils.py"))
    assert aot_files, "Expected Ascend TileLang AOT modules to exist"

    for aot_file in aot_files:
        tree = ast.parse(aot_file.read_text(encoding="utf-8"), filename=str(aot_file))
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.startswith("xllm."):
                imported_modules.append(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("xllm."):
                        imported_modules.append(alias.name)
        for mod_name in imported_modules:
            mod_parts = mod_name.split(".")
            candidate_pkg = _REPO_ROOT.joinpath(*mod_parts)
            candidate_file = candidate_pkg.with_suffix(".py")
            target = candidate_file if candidate_file.is_file() else candidate_pkg
            assert target.exists(), f"Import {mod_name!r} in {aot_file.name} does not resolve in repo"
            assert any(target.resolve().is_relative_to(root) for root in covered_roots), (
                f"AOT module {aot_file.name} imports {mod_name!r} outside TILELANG_FINGERPRINT_SOURCE_ROOTS"
            )


def test_bundle_cache_save_restore_rewrite_isolation_and_mtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo = _make_fake_repo(tmp_path / "repo")
    cache_dir = tmp_path / "shared_cache"
    monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", str(cache_dir))

    out1 = tmp_path / "build_a"
    out2 = tmp_path / "build_b"
    with mock.patch.object(fast_cache, "_find_bisheng_path", return_value=None):
        hit, fp = fast_cache.try_fast_restore_tilelang(repo, out1, "a3")
        assert not hit

        # Empty families list must not poison bundle cache.
        fast_cache.save_tilelang_bundle_cache(out1, fp, [])
        assert not (cache_dir / "bundles" / fp / "bundle_meta.json").exists()

        _populate_fake_output(out1, "demo_kernel")
        fast_cache.save_tilelang_bundle_cache(out1, fp, ["demo_kernel"])

        # In-place stamp hit.
        hit_inplace, fp2 = fast_cache.try_fast_restore_tilelang(repo, out1, "a3")
        assert hit_inplace and fp2 == fp

        # force=True always bypasses cache.
        hit_force, _ = fast_cache.try_fast_restore_tilelang(repo, out1, "a3", force=True)
        assert not hit_force

        # Clean second build directory restores from shared bundle and rewrites manifest paths.
        hit_cross, fp3 = fast_cache.try_fast_restore_tilelang(repo, out2, "a3")
        assert hit_cross and fp3 == fp

        restored_manifest = json.loads((out2 / "targets/ascend/demo_kernel/manifest.json").read_text(encoding="utf-8"))
        assert restored_manifest["output_dir"] == str((out2 / "targets/ascend/demo_kernel").resolve())
        variant = restored_manifest["variants"][0]
        assert Path(variant["compiled_binary"]).read_bytes() == b"\x7fELFfake-object-bytes"
        assert Path(variant["generated_source"]).read_text(encoding="utf-8") == "// generated kernel\n"
        assert str(out1.resolve()) not in json.dumps(restored_manifest)

        # Restored files must not share inodes with cache (mutating output does not corrupt cache).
        Path(variant["generated_source"]).write_text("// mutated\n", encoding="utf-8")
        out3 = tmp_path / "build_c"
        hit_third, _ = fast_cache.try_fast_restore_tilelang(repo, out3, "a3")
        assert hit_third
        assert (out3 / "targets/ascend/demo_kernel/fp16_bs1/demo_kernel_fp16_bs1_kernel.cpp").read_text(
            encoding="utf-8"
        ) == "// generated kernel\n"

        # Rolling back to an older cached bundle in an existing build dir must bump mtime
        # so Ninja relinks, rather than preserving the older cache mtime via copy2.
        cached_obj = (
            cache_dir / "bundles" / fp / "ascend" / "demo_kernel" / "fp16_bs1" / "demo_kernel_fp16_bs1_kernel.o"
        )
        os.utime(cached_obj, (1_000_000_000, 1_000_000_000))
        dst_obj = Path(variant["compiled_binary"])
        dst_obj.write_bytes(b"\x7fELFnewer-branch-b-bytes")
        os.utime(dst_obj, (1_500_000_000, 1_500_000_000))
        (out2 / "targets" / "ascend" / ".bundle_stamp.json").unlink()

        hit_rollback, _ = fast_cache.try_fast_restore_tilelang(repo, out2, "a3")
        assert hit_rollback
        assert dst_obj.read_bytes() == b"\x7fELFfake-object-bytes"
        restored_mtime = dst_obj.stat().st_mtime
        assert restored_mtime > 1_500_000_000

        # Restoring identical content must NOT spuriously bump mtime.
        (out2 / "targets" / "ascend" / ".bundle_stamp.json").unlink()
        hit_noop, _ = fast_cache.try_fast_restore_tilelang(repo, out2, "a3")
        assert hit_noop
        assert dst_obj.stat().st_mtime == restored_mtime

        # Manifest pointing outside ascend_dir must fail _verify_output_tree and recover cleanly.
        mpath = out2 / "targets/ascend/demo_kernel/manifest.json"
        poisoned = json.loads(mpath.read_text(encoding="utf-8"))
        poisoned["variants"][0]["compiled_binary"] = str(
            (out1 / "targets/ascend/demo_kernel/fp16_bs1/demo_kernel_fp16_bs1_kernel.o").resolve()
        )
        mpath.write_text(json.dumps(poisoned), encoding="utf-8")
        assert not fast_cache._verify_output_tree(out2 / "targets" / "ascend", ["demo_kernel"])
        hit_recover, _ = fast_cache.try_fast_restore_tilelang(repo, out2, "a3")
        assert hit_recover
        recovered_manifest = json.loads(mpath.read_text(encoding="utf-8"))
        assert recovered_manifest["variants"][0]["compiled_binary"] == str(dst_obj.resolve())

        # Truncated (0-byte) binary in output tree fails in-place verify; truncated binary in
        # shared bundle fails bundle restore without polluting target build dir.
        dst_obj.write_bytes(b"")
        assert not fast_cache._verify_output_tree(out2 / "targets" / "ascend", ["demo_kernel"])
        cached_obj.write_bytes(b"")
        out_trunc = tmp_path / "build_trunc"
        hit_trunc, _ = fast_cache.try_fast_restore_tilelang(repo, out_trunc, "a3")
        assert not hit_trunc
        assert not (out_trunc / "targets/ascend/demo_kernel").exists()


def test_save_bundle_cache_recovers_stale_incomplete_dir_and_prunes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "shared_cache"
    monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("XLLM_TILELANG_MAX_BUNDLES", "2")

    out = tmp_path / "build_out"
    _populate_fake_output(out, "demo_kernel")

    # Pre-seed an incomplete non-empty bundle directory without bundle_meta.json.
    fp1 = "1" * 64
    stale_bundle = cache_dir / "bundles" / fp1
    stale_bundle.mkdir(parents=True)
    (stale_bundle / "leftover_junk").write_text("partial", encoding="utf-8")

    # Must replace the incomplete directory atomically and publish a valid bundle_meta.json.
    fast_cache.save_tilelang_bundle_cache(out, fp1, ["demo_kernel"])
    assert (stale_bundle / "bundle_meta.json").is_file()
    assert not (stale_bundle / "leftover_junk").exists()

    # Publishing two newer bundles with MAX_BUNDLES=2 must prune the oldest bundle.
    os.utime(stale_bundle / "bundle_meta.json", (1_000_000_000, 1_000_000_000))
    fp2 = "2" * 64
    fast_cache.save_tilelang_bundle_cache(out, fp2, ["demo_kernel"])
    os.utime(cache_dir / "bundles" / fp2 / "bundle_meta.json", (1_500_000_000, 1_500_000_000))
    fp3 = "3" * 64
    fast_cache.save_tilelang_bundle_cache(out, fp3, ["demo_kernel"])

    remaining = sorted(p.name for p in (cache_dir / "bundles").iterdir() if p.is_dir() and not p.name.startswith("."))
    assert remaining == [fp2, fp3]


def test_save_bundle_cache_unwritable_dir_warns_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    out = tmp_path / "build_out"
    _populate_fake_output(out, "demo_kernel")
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("blocks mkdir even under root", encoding="utf-8")
    monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", str(blocker))

    # Must record local stamp and warn on shared cache failure instead of raising OSError.
    fast_cache.save_tilelang_bundle_cache(out, "a" * 64, ["demo_kernel"])
    assert (out / "targets" / "ascend" / ".bundle_stamp.json").is_file()


def test_setup_maybe_compile_tilelang_short_circuits_on_fast_cache_hit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    setup_spec = importlib.util.spec_from_file_location("_test_xllm_setup", _REPO_ROOT / "setup.py")
    assert setup_spec is not None and setup_spec.loader is not None
    setup_mod = importlib.util.module_from_spec(setup_spec)
    setup_spec.loader.exec_module(setup_mod)

    repo = _make_fake_repo(tmp_path / "repo")
    # Copy real fast_cache.py into fake repo so setup.py's spec_from_file_location executes it.
    fc_dst = repo / "xllm" / "compiler" / "tilelang" / "targets" / "ascend" / "fast_cache.py"
    fc_dst.parent.mkdir(parents=True, exist_ok=True)
    fc_dst.write_text(
        (_REPO_ROOT / "xllm" / "compiler" / "tilelang" / "targets" / "ascend" / "fast_cache.py").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )

    cache_dir = tmp_path / "shared_cache"
    monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", str(cache_dir))
    seed_out = tmp_path / "seed_out"
    _populate_fake_output(seed_out, "demo_kernel")
    with mock.patch.object(fast_cache, "_find_bisheng_path", return_value=None):
        fp = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3")
        fast_cache.save_tilelang_bundle_cache(seed_out, fp, ["demo_kernel"])

    cmake_dir = tmp_path / "cmake_build"
    with (
        mock.patch.object(setup_mod, "get_ascend_platform", return_value="a3"),
        mock.patch.object(setup_mod, "get_cmake_dir", return_value=str(cmake_dir)),
        mock.patch.object(setup_mod, "get_base_dir", return_value=str(repo)),
        mock.patch.object(setup_mod.subprocess, "check_call") as check_call_mock,
        mock.patch.object(shutil := fast_cache.shutil, "which", return_value=None),
    ):
        assert shutil is not None
        for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "NPU_HOME_PATH", "NPU_TOOLKIT_HOME", "TL_ROOT"):
            monkeypatch.delenv(key, raising=False)
        # Re-seed with identical clean env so setup's loaded fast_cache computes matching fp.
        fp_clean = fast_cache.compute_tilelang_tree_fingerprint(repo, "a3")
        fast_cache.save_tilelang_bundle_cache(seed_out, fp_clean, ["demo_kernel"])

        setup_mod._maybe_compile_tilelang_kernels("npu", jobs=4)
        check_call_mock.assert_not_called()

    restored_manifest = (
        cmake_dir / "xllm" / "compiler" / "tilelang" / "targets" / "ascend" / "demo_kernel" / "manifest.json"
    )
    assert restored_manifest.is_file()


def test_rewrite_manifest_paths_respects_directory_boundaries() -> None:
    data = {
        "output_dir": "/tmp/out/targets/ascend/k",
        "variants_inc": "/tmp/out/targets/ascend/k/variants.inc",
        "registry_inc": "/tmp/out_other/keep/registry.inc",
        "variants": [
            {
                "generated_source": "/tmp/out/targets/ascend/k/v/k.cpp",
                "compiled_binary": "/tmp/out_other/v/k.o",
            }
        ],
    }
    rewritten = fast_cache._rewrite_manifest_paths(data, "/tmp/out", "/tmp/new_out")
    assert rewritten["output_dir"] == "/tmp/new_out/targets/ascend/k"
    assert rewritten["variants_inc"] == "/tmp/new_out/targets/ascend/k/variants.inc"
    assert rewritten["registry_inc"] == "/tmp/out_other/keep/registry.inc"
    assert rewritten["variants"][0]["generated_source"] == "/tmp/new_out/targets/ascend/k/v/k.cpp"
    assert rewritten["variants"][0]["compiled_binary"] == "/tmp/out_other/v/k.o"


def test_build_kernel_families_flat_pool_l2_cross_worktree_toolchain_and_force(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "shared_cache"
    monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", str(cache_dir))

    bisheng = tmp_path / "bisheng"
    bisheng.write_bytes(b"bisheng-v1")
    ctx = _make_fake_context(bisheng)

    wt_a = tmp_path / "worktree_a"
    wt_b = tmp_path / "worktree_b"
    fam_a1 = _make_fake_family(wt_a, "fam_one", "V = 1\n")
    fam_a2 = _make_fake_family(wt_a, "fam_two", "V = 1\n")
    fam_b1 = _make_fake_family(wt_b, "fam_one", "V = 2  # edited in wt_b\n")
    fam_b2 = _make_fake_family(wt_b, "fam_two", "V = 1\n")

    built_variants: list[str] = []
    pool_creations = 0

    class _SyncFakeExecutor:
        def __init__(self, max_workers: int, mp_context: object = None) -> None:
            nonlocal pool_creations
            pool_creations += 1
            self.max_workers = max_workers

        def submit(self, fn: object, wargs: kernel_family_builder._VariantWorkerArgs) -> Future:
            built_variants.append(wargs.plan.compile_spec.kernel_name)
            plan = wargs.plan
            src = f'extern "C" void {wargs.entry_symbol}(int x) {{}}\n'
            plan.generated_source.write_text(src, encoding="utf-8")
            plan.compiled_binary.write_bytes(f"OBJ-{plan.compile_spec.kernel_name}".encode())
            manifest = KernelVariantManifest(
                variant_key=plan.compile_spec.variant_key,
                specialization=dict(plan.compile_spec.specialization),
                dispatch_values=dict(plan.compile_spec.dispatch_values),
                generated_source=str(plan.generated_source),
                compiled_binary=str(plan.compiled_binary),
                entry_symbol=wargs.entry_symbol,
                cache_key=plan.cache_key,
                toolchain_options=dict(wargs.toolchain_options),
                fingerprint=dict(wargs.fingerprint),
                compile_definitions=[],
            )
            abi = KernelAbi(return_type="void", parameters=[KernelAbiParameter(cpp_type="int", name="x")])
            fut: Future = Future()
            fut.set_result(kernel_family_builder._VariantBuildResult(manifest=manifest, kernel_abi=abi))
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            return None

    with (
        mock.patch.object(kernel_family_builder, "ProcessPoolExecutor", _SyncFakeExecutor),
        mock.patch.object(fast_cache, "_find_bisheng_path", return_value=bisheng),
        mock.patch.object(fast_cache, "_resolve_tilelang_install_root", return_value=None),
    ):
        # 1. Cold build in worktree_a compiles both families in a single flat pool.
        with mock.patch.object(kernel_family_builder, "repo_root", return_value=wt_a):
            manifests_a = kernel_family_builder.build_kernel_families([fam_a1, fam_a2], tmp_path / "out_a", ctx, jobs=4)
        assert len(manifests_a) == 2
        assert pool_creations == 1
        assert sorted(built_variants) == ["fam_one", "fam_two"]

        # 2. Build in worktree_b (different absolute path!) where only fam_one changed:
        #    fam_two MUST hit L2 shared variant cache across worktrees (0 worker runs).
        built_variants.clear()
        with mock.patch.object(kernel_family_builder, "repo_root", return_value=wt_b):
            manifests_b = kernel_family_builder.build_kernel_families([fam_b1, fam_b2], tmp_path / "out_b", ctx, jobs=4)
        assert len(manifests_b) == 2
        assert built_variants == ["fam_one"]
        assert Path(manifests_b[1].variants[0].compiled_binary).read_bytes() == b"OBJ-fam_two"

        # 3. In-place bisheng upgrade must invalidate L2 shared variant cache.
        built_variants.clear()
        bisheng.write_bytes(b"bisheng-v2-upgraded")
        with mock.patch.object(kernel_family_builder, "repo_root", return_value=wt_b):
            kernel_family_builder.build_kernel_families([fam_b2], tmp_path / "out_b2", ctx, jobs=4)
        assert built_variants == ["fam_two"]

        # 4. Truncated (0-byte) L2 entry must be rejected and repaired on rebuild.
        built_variants.clear()
        v_obj_matches = list((cache_dir / "variants" / "fam_two" / "bs1").glob("*/fam_two_bs1_kernel.o"))
        assert v_obj_matches
        newest_cached_obj = max(v_obj_matches, key=lambda p: p.stat().st_mtime_ns)
        newest_cached_obj.write_bytes(b"")
        with mock.patch.object(kernel_family_builder, "repo_root", return_value=wt_b):
            kernel_family_builder.build_kernel_families([fam_b2], tmp_path / "out_b_trunc", ctx, jobs=4)
        assert built_variants == ["fam_two"]
        assert newest_cached_obj.read_bytes() == b"OBJ-fam_two"

        # 5. --force must bypass AND repair a corrupted L2 shared variant cache entry.
        built_variants.clear()
        newest_cached_obj.write_bytes(b"CORRUPT-BYTES")
        with mock.patch.object(kernel_family_builder, "repo_root", return_value=wt_b):
            kernel_family_builder.build_kernel_families([fam_b2], tmp_path / "out_b3", ctx, force=True, jobs=4)
        assert built_variants == ["fam_two"]
        assert newest_cached_obj.read_bytes() == b"OBJ-fam_two"

        # Subsequent non-force clean build restores the repaired L2 entry cleanly.
        built_variants.clear()
        with mock.patch.object(kernel_family_builder, "repo_root", return_value=wt_b):
            manifests_repaired = kernel_family_builder.build_kernel_families([fam_b2], tmp_path / "out_b4", ctx, jobs=4)
        assert built_variants == []
        assert Path(manifests_repaired[0].variants[0].compiled_binary).read_bytes() == b"OBJ-fam_two"


def test_build_kernel_families_persists_completed_family_before_peer_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", "0")
    bisheng = tmp_path / "bisheng"
    bisheng.write_bytes(b"bisheng-v1")
    ctx = _make_fake_context(bisheng)

    wt = tmp_path / "wt"
    fam_ok = _make_fake_family(wt, "ok_fam", "V = 1\n")
    fam_fail = _make_fake_family(wt, "fail_fam", "V = 1\n")
    out_dir = tmp_path / "out"

    class _PartialFailExecutor:
        def __init__(self, max_workers: int, mp_context: object = None) -> None:
            pass

        def submit(self, fn: object, wargs: kernel_family_builder._VariantWorkerArgs) -> Future:
            fut: Future = Future()
            if wargs.plan.compile_spec.kernel_name == "ok_fam":
                plan = wargs.plan
                plan.generated_source.write_text(
                    f'extern "C" void {wargs.entry_symbol}(int x) {{}}\n', encoding="utf-8"
                )
                plan.compiled_binary.write_bytes(b"OBJ-OK")
                manifest = KernelVariantManifest(
                    variant_key=plan.compile_spec.variant_key,
                    specialization=dict(plan.compile_spec.specialization),
                    dispatch_values=dict(plan.compile_spec.dispatch_values),
                    generated_source=str(plan.generated_source),
                    compiled_binary=str(plan.compiled_binary),
                    entry_symbol=wargs.entry_symbol,
                    cache_key=plan.cache_key,
                    toolchain_options=dict(wargs.toolchain_options),
                    fingerprint=dict(wargs.fingerprint),
                    compile_definitions=[],
                )
                abi = KernelAbi(return_type="void", parameters=[KernelAbiParameter(cpp_type="int", name="x")])
                fut.set_result(kernel_family_builder._VariantBuildResult(manifest=manifest, kernel_abi=abi))
            else:
                fut.set_exception(RuntimeError("fail_fam boom"))
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            return None

    def _ordered_as_completed(futs):
        return list(futs)

    with (
        mock.patch.object(kernel_family_builder, "ProcessPoolExecutor", _PartialFailExecutor),
        mock.patch.object(kernel_family_builder, "as_completed", _ordered_as_completed),
        mock.patch.object(kernel_family_builder, "repo_root", return_value=wt),
        mock.patch.object(fast_cache, "_find_bisheng_path", return_value=bisheng),
        mock.patch.object(fast_cache, "_resolve_tilelang_install_root", return_value=None),
        pytest.raises(RuntimeError, match="Ascend variant build failed"),
    ):
        kernel_family_builder.build_kernel_families([fam_ok, fam_fail], out_dir, ctx, jobs=2)

    # ok_fam finished before fail_fam raised, so its manifest & .inc files must already be on disk.
    ok_dir = out_dir / "targets" / "ascend" / "ok_fam"
    assert (ok_dir / "manifest.json").is_file()
    assert (ok_dir / "variants.inc").is_file()
    assert (ok_dir / "registry.inc").is_file()


def test_family_abi_mismatch_raises_consistently_across_all_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    abi_int = KernelAbi(return_type="void", parameters=[KernelAbiParameter(cpp_type="int", name="x")])
    abi_float = KernelAbi(return_type="void", parameters=[KernelAbiParameter(cpp_type="float", name="x")])
    assert kernel_family_builder._merge_family_kernel_abi(None, abi_int, "v1") == abi_int
    assert kernel_family_builder._merge_family_kernel_abi(abi_int, abi_int, "v2") == abi_int
    with pytest.raises(ValueError, match="same exported C ABI.*'v2'"):
        kernel_family_builder._merge_family_kernel_abi(abi_int, abi_float, "v2")

    # End-to-end check across mixed L2 shared cache restore + worker completion.
    cache_dir = tmp_path / "shared_cache"
    monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", str(cache_dir))
    bisheng = tmp_path / "bisheng"
    bisheng.write_bytes(b"bisheng-v1")
    ctx = _make_fake_context(bisheng)
    wt = tmp_path / "wt"
    fam = _make_fake_family(wt, "abi_fam", "V = 1\n", variant_keys=("v1", "v2"))

    class _MismatchExecutor:
        def __init__(self, max_workers: int, mp_context: object = None) -> None:
            pass

        def submit(self, fn: object, wargs: kernel_family_builder._VariantWorkerArgs) -> Future:
            plan = wargs.plan
            param_ty = "int" if plan.compile_spec.variant_key == "v1" else "float"
            plan.generated_source.write_text(
                f'extern "C" void {wargs.entry_symbol}({param_ty} x) {{}}\n', encoding="utf-8"
            )
            plan.compiled_binary.write_bytes(b"OBJ")
            manifest = KernelVariantManifest(
                variant_key=plan.compile_spec.variant_key,
                specialization=dict(plan.compile_spec.specialization),
                dispatch_values=dict(plan.compile_spec.dispatch_values),
                generated_source=str(plan.generated_source),
                compiled_binary=str(plan.compiled_binary),
                entry_symbol=wargs.entry_symbol,
                cache_key=plan.cache_key,
                toolchain_options=dict(wargs.toolchain_options),
                fingerprint=dict(wargs.fingerprint),
                compile_definitions=[],
            )
            abi = KernelAbi(return_type="void", parameters=[KernelAbiParameter(cpp_type=param_ty, name="x")])
            fut: Future = Future()
            fut.set_result(kernel_family_builder._VariantBuildResult(manifest=manifest, kernel_abi=abi))
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            return None

    with (
        mock.patch.object(kernel_family_builder, "ProcessPoolExecutor", _MismatchExecutor),
        mock.patch.object(kernel_family_builder, "repo_root", return_value=wt),
        mock.patch.object(fast_cache, "_find_bisheng_path", return_value=bisheng),
        mock.patch.object(fast_cache, "_resolve_tilelang_install_root", return_value=None),
        pytest.raises(ValueError, match="same exported C ABI"),
    ):
        kernel_family_builder.build_kernel_families([fam], tmp_path / "out", ctx, jobs=2)


def test_build_kernel_families_fast_fail_cancels_pending_futures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XLLM_TILELANG_CACHE_DIR", "0")
    bisheng = tmp_path / "bisheng"
    bisheng.write_bytes(b"bisheng-v1")
    ctx = _make_fake_context(bisheng)

    wt = tmp_path / "wt"
    fam1 = _make_fake_family(wt, "fail_fam", "V = 1\n")
    fam2 = _make_fake_family(wt, "pending_fam", "V = 1\n")

    shutdown_calls: list[tuple[bool, bool]] = []
    submitted_futures: list[Future] = []

    class _CancelTrackingExecutor:
        def __init__(self, max_workers: int, mp_context: object = None) -> None:
            pass

        def submit(self, fn: object, wargs: kernel_family_builder._VariantWorkerArgs) -> Future:
            fut: Future = Future()
            if not submitted_futures:
                fut.set_exception(RuntimeError("boom in first variant"))
            submitted_futures.append(fut)
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))

    with (
        mock.patch.object(kernel_family_builder, "ProcessPoolExecutor", _CancelTrackingExecutor),
        mock.patch.object(kernel_family_builder, "repo_root", return_value=wt),
        mock.patch.object(fast_cache, "_find_bisheng_path", return_value=bisheng),
        mock.patch.object(fast_cache, "_resolve_tilelang_install_root", return_value=None),
        pytest.raises(RuntimeError, match="Ascend variant build failed"),
    ):
        kernel_family_builder.build_kernel_families([fam1, fam2], tmp_path / "out", ctx, jobs=2)

    assert len(submitted_futures) == 2
    assert submitted_futures[1].cancelled()
    assert shutdown_calls == [(True, True)]


def test_default_and_env_tilelang_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    assert kernel_family_builder.default_tilelang_jobs(2) == 1
    assert kernel_family_builder.default_tilelang_jobs(8) == 2
    assert kernel_family_builder.default_tilelang_jobs(16) == 4
    assert kernel_family_builder.default_tilelang_jobs(64) == 8
    assert kernel_family_builder.default_tilelang_jobs(128) == 16
    assert kernel_family_builder.default_tilelang_jobs(192) == 24
    assert kernel_family_builder.default_tilelang_jobs(640) == 32

    monkeypatch.setenv("XLLM_TILELANG_JOBS", "48")
    assert kernel_family_builder._resolve_tilelang_jobs(None) == 48
    assert kernel_family_builder._resolve_tilelang_jobs(12) == 12

    monkeypatch.setenv("XLLM_TILELANG_JOBS", "0")
    with pytest.raises(ValueError):
        kernel_family_builder._resolve_tilelang_jobs(None)

    monkeypatch.delenv("XLLM_TILELANG_JOBS", raising=False)
    with pytest.raises(ValueError):
        kernel_family_builder._resolve_tilelang_jobs(0)


@pytest.mark.parametrize(
    ("soc", "expected"),
    [
        ("Ascend910B4", "a2"),
        ("Ascend910_9391", "a3"),
        ("Ascend910C", "a3"),
        ("Ascend950PR_9599", "a5"),
    ],
)
def test_get_ascend_platform_uses_soc_version_without_acl(
    monkeypatch: pytest.MonkeyPatch,
    soc: str,
    expected: str,
) -> None:
    if hasattr(build_utils.get_ascend_platform, "_cached_platform"):
        delattr(build_utils.get_ascend_platform, "_cached_platform")
    monkeypatch.setenv("SOC_VERSION", soc)
    monkeypatch.setitem(sys.modules, "acl", None)
    with mock.patch.object(build_utils, "set_npu_envs"):
        assert build_utils.get_ascend_platform() == expected
    if hasattr(build_utils.get_ascend_platform, "_cached_platform"):
        delattr(build_utils.get_ascend_platform, "_cached_platform")
