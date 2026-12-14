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

import hashlib
import importlib.metadata
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from scripts.logger import logger

TILELANG_FINGERPRINT_SOURCE_ROOTS: tuple[Path, ...] = (
    Path("xllm") / "compiler" / "tilelang",
    Path("xllm") / "python" / "kernels_npu" / "tilelang",
)

_BISHENG_SUBPATHS: tuple[tuple[str, ...], ...] = (
    ("bin", "bisheng"),
    ("compiler", "ccec_compiler", "bin", "bisheng"),
    ("tools", "ccec_compiler", "bin", "bisheng"),
)

_TILELANG_KEY_FILES: tuple[tuple[str, ...], ...] = (
    ("lib", "libtilelang.so"),
    ("lib", "libtilelang_module.so"),
    ("lib", "libtvm.so"),
    ("src", "tl_templates", "ascend", "common.h"),
    ("3rdparty", "catlass", "include", "catlass", "catlass.hpp"),
)

_DEFAULT_MAX_BUNDLES = 8


def resolve_tilelang_cache_dir() -> Path | None:
    """Resolve persistent cross-build TileLang cache dir, or None if disabled."""
    raw = os.environ.get("XLLM_TILELANG_CACHE_DIR")
    if raw is not None:
        val = raw.strip()
        if not val or val.lower() in ("0", "false", "none", "off"):
            return None
        return Path(val).expanduser().resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return (Path(xdg_cache).expanduser().resolve() / "xllm" / "tilelang").resolve()
    return (Path.home() / ".cache" / "xllm" / "tilelang").resolve()


def _resolve_max_bundles() -> int:
    raw = os.environ.get("XLLM_TILELANG_MAX_BUNDLES", "").strip()
    if not raw:
        return _DEFAULT_MAX_BUNDLES
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Ignoring invalid XLLM_TILELANG_MAX_BUNDLES=%r; using default %d", raw, _DEFAULT_MAX_BUNDLES)
        return _DEFAULT_MAX_BUNDLES


def _find_bisheng_path() -> Path | None:
    found = shutil.which("bisheng")
    if found:
        return Path(found).resolve()
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "NPU_HOME_PATH", "NPU_TOOLKIT_HOME"):
        base = os.environ.get(env_key, "").strip()
        if not base:
            continue
        base_path = Path(base)
        for subpath in _BISHENG_SUBPATHS:
            cand = base_path.joinpath(*subpath)
            if cand.is_file():
                return cand.resolve()
    return None


def _installed_tilelang_version() -> str:
    try:
        return importlib.metadata.version("tilelang")
    except importlib.metadata.PackageNotFoundError:
        return ""
    except Exception:
        return ""


def _resolve_tilelang_install_root() -> Path | None:
    env_root = os.environ.get("TL_ROOT", "").strip()
    if env_root:
        cand = Path(env_root).expanduser()
        if cand.exists():
            return cand.resolve()
        return cand
    try:
        files = importlib.metadata.files("tilelang")
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None
    if files is None:
        return None
    for file in files:
        if str(file) == "tilelang/__init__.py":
            try:
                return Path(file.locate()).resolve().parent
            except OSError:
                return None
    return None


def compute_toolchain_binary_fingerprint() -> str:
    """Deterministic SHA256 over Ascend/TileLang toolchain env, metadata, and key binary/header stats.

    Note: System CANN/catlass include trees contain thousands of headers and are not walked
    recursively to keep in-place cache hits sub-50ms; use ``--force`` after hand-patching
    installed system headers in place.
    """
    h = hashlib.sha256()
    seen_cann_versions: set[Path] = set()
    for env_key in (
        "ASCEND_HOME_PATH",
        "ASCEND_TOOLKIT_HOME",
        "NPU_HOME_PATH",
        "NPU_TOOLKIT_HOME",
        "TL_ROOT",
    ):
        val = os.environ.get(env_key, "")
        h.update(f"{env_key}={val}\n".encode())
        if env_key != "TL_ROOT" and val.strip():
            ver_file = Path(val.strip()) / "compiler" / "version.info"
            if ver_file.is_file():
                resolved_ver = ver_file.resolve()
                if resolved_ver not in seen_cann_versions:
                    seen_cann_versions.add(resolved_ver)
                    h.update(f"cann_version={resolved_ver}\n".encode())
                    h.update(resolved_ver.read_bytes())
                    h.update(b"\0")
    h.update(f"tilelang_version={_installed_tilelang_version()}\n".encode())
    tl_install_root = _resolve_tilelang_install_root()
    if tl_install_root is not None:
        h.update(f"tilelang_root={tl_install_root}\n".encode())
        for subpath in _TILELANG_KEY_FILES:
            key_path = tl_install_root.joinpath(*subpath)
            if key_path.is_file():
                st = key_path.stat()
                rel_key = "/".join(subpath)
                h.update(f"tl_file={rel_key}|size={st.st_size}|mtime_ns={st.st_mtime_ns}\n".encode())
    bisheng = _find_bisheng_path()
    if bisheng is not None and bisheng.is_file():
        st = bisheng.stat()
        h.update(f"bisheng={bisheng}|size={st.st_size}|mtime_ns={st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def compute_tilelang_tree_fingerprint(
    repo_root: Path,
    device: str,
    kernel_names: list[str] | None = None,
) -> str:
    """Fast deterministic SHA256 over TileLang sources, toolchain metadata, and target device."""
    h = hashlib.sha256()
    normalized_device = device.strip().lower()
    if kernel_names is None:
        kernels_part = "*"
    else:
        kernels_part = ",".join(sorted(set(kernel_names)))
    h.update(f"schema=2|device={normalized_device}|kernels={kernels_part}\n".encode())
    h.update(f"toolchain={compute_toolchain_binary_fingerprint()}\n".encode())
    resolved_repo_root = Path(repo_root).resolve()
    for rel_root in TILELANG_FINGERPRINT_SOURCE_ROOTS:
        src_root = resolved_repo_root / rel_root
        if not src_root.is_dir():
            continue
        for py_file in sorted(src_root.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(resolved_repo_root).as_posix()
            h.update(f"file={rel}\n".encode())
            h.update(py_file.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def _files_have_identical_content(src: Path, dst: Path) -> bool:
    if not dst.is_file():
        return False
    try:
        if src.stat().st_size != dst.stat().st_size:
            return False
        with src.open("rb") as f_src, dst.open("rb") as f_dst:
            while True:
                chunk_src = f_src.read(65536)
                chunk_dst = f_dst.read(65536)
                if chunk_src != chunk_dst:
                    return False
                if not chunk_src:
                    return True
    except OSError:
        return False


def copy_file_atomic(src: Path, dst: Path) -> None:
    """Copy a file to dst atomically without sharing inodes or preserving stale mtimes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp_path)
        shutil.copymode(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def restore_file_if_changed(src: Path, dst: Path) -> bool:
    """Restore cached file into a build directory with a fresh mtime only when content differs.

    Preserving a stale cache mtime (via copy2) breaks Ninja incremental relinking when
    switching back to an older commit in an existing build tree. Skipping identical writes
    avoids spurious rebuilds when nothing changed.
    """
    if _files_have_identical_content(src, dst):
        return False
    copy_file_atomic(src, dst)
    return True


def _write_text_atomic(dst: Path, content: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _rewrite_manifest_paths(data: dict[str, Any], old_root: str, new_root: str) -> dict[str, Any]:
    old_prefix = old_root.rstrip("/\\")
    new_prefix = new_root.rstrip("/\\")

    def _rw(val: str) -> str:
        if val == old_prefix:
            return new_prefix
        if val.startswith(old_prefix + "/") or val.startswith(old_prefix + "\\"):
            return new_prefix + val[len(old_prefix) :]
        return val

    out = dict(data)
    out["output_dir"] = _rw(out["output_dir"])
    out["variants_inc"] = _rw(out["variants_inc"])
    if out.get("registry_inc"):
        out["registry_inc"] = _rw(out["registry_inc"])
    new_variants = []
    for variant in out.get("variants", []):
        nv = dict(variant)
        nv["generated_source"] = _rw(nv["generated_source"])
        nv["compiled_binary"] = _rw(nv["compiled_binary"])
        new_variants.append(nv)
    out["variants"] = new_variants
    return out


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _verify_output_tree(ascend_dir: Path, expected_families: list[str]) -> bool:
    if not expected_families:
        return False
    for fam in expected_families:
        fdir = (ascend_dir / fam).resolve()
        mpath = fdir / "manifest.json"
        if (
            not _is_nonempty_file(mpath)
            or not _is_nonempty_file(fdir / "variants.inc")
            or not _is_nonempty_file(fdir / "registry.inc")
        ):
            return False
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            return False
        if manifest.get("schema_version") != 2:
            return False
        for key in ("output_dir", "variants_inc", "registry_inc"):
            val = manifest.get(key)
            if not isinstance(val, str) or not val:
                return False
            p = Path(val)
            if not _path_is_within(p, fdir):
                return False
            if key != "output_dir" and not _is_nonempty_file(p):
                return False
        variants = manifest.get("variants", [])
        if not isinstance(variants, list) or not variants:
            return False
        for variant in variants:
            if not isinstance(variant, dict):
                return False
            comp_bin = variant.get("compiled_binary")
            gen_src = variant.get("generated_source")
            if not isinstance(comp_bin, str) or not isinstance(gen_src, str):
                return False
            comp_path = Path(comp_bin)
            src_path = Path(gen_src)
            if not (
                _is_nonempty_file(comp_path)
                and _is_nonempty_file(src_path)
                and _path_is_within(comp_path, fdir)
                and _path_is_within(src_path, fdir)
            ):
                return False
    return True


def _verify_cached_file_size(path: Path, rel_key: str, expected_sizes: dict[str, int] | None) -> bool:
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
    except OSError:
        return False
    if size <= 0:
        return False
    if expected_sizes is not None:
        expected = expected_sizes.get(rel_key)
        if not isinstance(expected, int) or size != expected:
            return False
    return True


def _move_aside_and_remove(target_dir: Path, parent_dir: Path, prefix: str) -> None:
    stale_dir = parent_dir / f".stale-{prefix}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        os.replace(target_dir, stale_dir)
        shutil.rmtree(stale_dir, ignore_errors=True)
    except OSError:
        pass


def _prune_old_bundles(bundles_root: Path, *, keep_fingerprint: str) -> None:
    max_bundles = _resolve_max_bundles()
    if max_bundles <= 0:
        return
    try:
        entries: list[tuple[int, Path]] = []
        for child in bundles_root.iterdir():
            if child.name.startswith(".") or not child.is_dir():
                continue
            meta_file = child / "bundle_meta.json"
            mtime_ns = meta_file.stat().st_mtime_ns if meta_file.is_file() else child.stat().st_mtime_ns
            entries.append((mtime_ns, child))
        if len(entries) <= max_bundles:
            return
        entries.sort(key=lambda item: item[0], reverse=True)
        pruned = 0
        kept = 0
        for _, child in entries:
            if child.name == keep_fingerprint or kept < max_bundles:
                kept += 1
                continue
            _move_aside_and_remove(child, bundles_root, child.name[:12])
            pruned += 1
        if pruned:
            logger.info("Pruned %d old TileLang bundle cache(s) under %s (limit=%d)", pruned, bundles_root, max_bundles)
    except Exception as exc:
        logger.debug("Skipping TileLang bundle cache pruning under %s: %s", bundles_root, exc)


def try_fast_restore_tilelang(
    repo_root: Path,
    output_root: Path,
    device: str,
    kernel_names: list[str] | None = None,
    force: bool = False,
) -> tuple[bool, str]:
    """Return (hit, fingerprint). Checks in-place stamp first, then shared cross-build bundle cache."""
    resolved_output_root = Path(output_root).resolve()
    fp = compute_tilelang_tree_fingerprint(Path(repo_root).resolve(), device, kernel_names)
    if force:
        return False, fp

    ascend_dir = resolved_output_root / "targets" / "ascend"
    stamp_path = ascend_dir / ".bundle_stamp.json"
    if stamp_path.is_file():
        try:
            stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
            if (
                stamp.get("fingerprint") == fp
                and stamp.get("output_root") == str(resolved_output_root)
                and _verify_output_tree(ascend_dir, stamp.get("families", []))
            ):
                return True, fp
        except Exception as exc:
            logger.debug("Ignoring unreadable TileLang bundle stamp %s: %s", stamp_path, exc)

    cache_dir = resolve_tilelang_cache_dir()
    if cache_dir is None:
        return False, fp

    bundle_dir = cache_dir / "bundles" / fp
    bundle_meta_path = bundle_dir / "bundle_meta.json"
    if not bundle_meta_path.is_file():
        return False, fp

    try:
        meta = json.loads(bundle_meta_path.read_text(encoding="utf-8"))
        families: list[str] = meta["families"]
        if not families:
            return False, fp
        cached_root: str = meta["cached_root"]
        raw_sizes = meta.get("file_sizes")
        expected_sizes: dict[str, int] | None = raw_sizes if isinstance(raw_sizes, dict) else None
        target_root_str = str(resolved_output_root)

        # Pre-validate bundle integrity before mutating the build tree.
        family_manifests: list[tuple[str, dict[str, Any]]] = []
        for fam in families:
            src_fam = bundle_dir / "ascend" / fam
            for fname in ("variants.inc", "registry.inc", "manifest.json"):
                if not _verify_cached_file_size(src_fam / fname, f"{fam}/{fname}", expected_sizes):
                    return False, fp
            mdata = json.loads((src_fam / "manifest.json").read_text(encoding="utf-8"))
            variants = mdata.get("variants", [])
            if not isinstance(variants, list) or not variants:
                return False, fp
            for variant in variants:
                vkey = variant["variant_key"]
                src_vdir = src_fam / vkey
                for fn in (Path(variant["generated_source"]).name, Path(variant["compiled_binary"]).name):
                    if not _verify_cached_file_size(src_vdir / fn, f"{fam}/{vkey}/{fn}", expected_sizes):
                        return False, fp
            family_manifests.append((fam, mdata))

        ascend_dir.mkdir(parents=True, exist_ok=True)
        for fam, mdata in family_manifests:
            src_fam = bundle_dir / "ascend" / fam
            dst_fam = ascend_dir / fam
            dst_fam.mkdir(parents=True, exist_ok=True)
            for fname in ("variants.inc", "registry.inc"):
                restore_file_if_changed(src_fam / fname, dst_fam / fname)
            for variant in mdata.get("variants", []):
                vkey = variant["variant_key"]
                src_vdir = src_fam / vkey
                dst_vdir = dst_fam / vkey
                dst_vdir.mkdir(parents=True, exist_ok=True)
                for fn in (Path(variant["generated_source"]).name, Path(variant["compiled_binary"]).name):
                    restore_file_if_changed(src_vdir / fn, dst_vdir / fn)
            rewritten = _rewrite_manifest_paths(mdata, cached_root, target_root_str)
            m_text = json.dumps(rewritten, indent=2, sort_keys=True) + "\n"
            m_dst = dst_fam / "manifest.json"
            if not (m_dst.is_file() and m_dst.read_text(encoding="utf-8") == m_text):
                _write_text_atomic(m_dst, m_text)

        if _verify_output_tree(ascend_dir, families):
            _write_text_atomic(
                stamp_path,
                json.dumps({"fingerprint": fp, "output_root": target_root_str, "families": families}, indent=2) + "\n",
            )
            return True, fp
    except Exception as exc:
        logger.warning("Failed to restore TileLang bundle cache %s; falling back to build: %s", fp[:12], exc)
        return False, fp

    return False, fp


def save_tilelang_bundle_cache(
    output_root: Path,
    fingerprint: str,
    families: list[str],
    force: bool = False,
) -> None:
    """Record in-place stamp and populate shared cross-build bundle cache atomically."""
    if not families:
        return

    resolved_output_root = Path(output_root).resolve()
    ascend_dir = resolved_output_root / "targets" / "ascend"
    stamp_path = ascend_dir / ".bundle_stamp.json"
    stamp_data = {"fingerprint": fingerprint, "output_root": str(resolved_output_root), "families": families}
    _write_text_atomic(stamp_path, json.dumps(stamp_data, indent=2) + "\n")

    cache_dir = resolve_tilelang_cache_dir()
    if cache_dir is None:
        return

    tmp_dir: Path | None = None
    try:
        bundles_root = cache_dir / "bundles"
        bundles_root.mkdir(parents=True, exist_ok=True)
        final_dir = bundles_root / fingerprint
        if not force and (final_dir / "bundle_meta.json").is_file():
            return

        tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp-{fingerprint[:12]}-", dir=bundles_root))
        file_sizes: dict[str, int] = {}
        for fam in families:
            src_fam = ascend_dir / fam
            dst_fam = tmp_dir / "ascend" / fam
            dst_fam.mkdir(parents=True, exist_ok=True)
            for fname in ("variants.inc", "registry.inc", "manifest.json"):
                dst_file = dst_fam / fname
                copy_file_atomic(src_fam / fname, dst_file)
                file_sizes[f"{fam}/{fname}"] = dst_file.stat().st_size
            mdata = json.loads((src_fam / "manifest.json").read_text(encoding="utf-8"))
            for variant in mdata.get("variants", []):
                vkey = variant["variant_key"]
                for p_str in (variant["generated_source"], variant["compiled_binary"]):
                    sp = Path(p_str)
                    dst_file = dst_fam / vkey / sp.name
                    copy_file_atomic(sp, dst_file)
                    file_sizes[f"{fam}/{vkey}/{sp.name}"] = dst_file.stat().st_size
        meta = {
            "fingerprint": fingerprint,
            "cached_root": str(resolved_output_root),
            "families": families,
            "file_sizes": file_sizes,
        }
        _write_text_atomic(tmp_dir / "bundle_meta.json", json.dumps(meta, indent=2) + "\n")
        if final_dir.exists() and (force or not (final_dir / "bundle_meta.json").is_file()):
            _move_aside_and_remove(final_dir, bundles_root, fingerprint[:12])
        try:
            os.replace(tmp_dir, final_dir)
            tmp_dir = None
        except OSError:
            # Another concurrent process may have raced to create final_dir; if it left
            # an incomplete non-empty directory without bundle_meta.json, move it aside once.
            if not (final_dir / "bundle_meta.json").is_file():
                _move_aside_and_remove(final_dir, bundles_root, fingerprint[:12])
                os.replace(tmp_dir, final_dir)
                tmp_dir = None
            else:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                tmp_dir = None
        _prune_old_bundles(bundles_root, keep_fingerprint=fingerprint)
    except Exception as exc:
        logger.warning("Failed to save TileLang bundle cache %s: %s", fingerprint[:12], exc)
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
