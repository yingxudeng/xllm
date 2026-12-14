from __future__ import annotations

import hashlib
import importlib
import json
import multiprocessing
import os
import shutil
import tempfile
import uuid
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from scripts.logger import logger

from ...common.manifest import KernelAbi, KernelFamilyManifest, KernelVariantManifest
from ...common.spec import DispatchField, KernelCompileSpec, KernelSpec, TilelangKernel
from ...common.toolchain import repo_root, run_checked, sha256_file
from . import abi_entry, kernel_registry, toolchain
from .aot import utils as aot_utils
from .aot.utils import render_family_registry_inc, render_family_variants_inc
from .fast_cache import (
    compute_toolchain_binary_fingerprint,
    copy_file_atomic,
    resolve_tilelang_cache_dir,
    restore_file_if_changed,
)
from .kernel_registry import RegisteredKernelFamily
from .toolchain import AscendBuildContext

# TileLang variant compilation is much heavier than ordinary C++ compilation:
# each worker may lower Python/TVM IR and launch bisheng.  Keep the automatic
# default conservative on large hosts so shared machines are not saturated
# (capped at 32 by default; override via --tilelang-jobs or XLLM_TILELANG_JOBS).
_DEFAULT_TILELANG_JOB_LIMITS = (
    (4, 1),
    (8, 2),
    (16, 4),
    (64, 8),
    (128, 16),
)
_DEFAULT_TILELANG_JOBS_FOR_LARGE_HOST = 32


def default_tilelang_jobs(cpu_count: int | None = None) -> int:
    cpus = cpu_count or os.cpu_count() or 1
    for max_cpus, jobs in _DEFAULT_TILELANG_JOB_LIMITS:
        if cpus <= max_cpus:
            return jobs
    return min(_DEFAULT_TILELANG_JOBS_FOR_LARGE_HOST, max(16, cpus // 8))


def _resolve_tilelang_jobs(jobs: int | str | None) -> int:
    if jobs is None:
        env_jobs = os.environ.get("XLLM_TILELANG_JOBS", "").strip()
        if env_jobs:
            jobs = env_jobs
        else:
            return default_tilelang_jobs()
    resolved_jobs = int(jobs)
    if resolved_jobs < 1:
        raise ValueError(f"TileLang jobs must be positive, got: {jobs}")
    return resolved_jobs


@dataclass(frozen=True)
class _VariantBuildPlan:
    compile_spec: KernelCompileSpec
    kernel_spec: KernelSpec
    generated_source: Path
    compiled_binary: Path
    cache_key: str


@dataclass(frozen=True)
class _VariantBuildResult:
    manifest: KernelVariantManifest
    kernel_abi: KernelAbi


@dataclass(frozen=True)
class _VariantWorkerArgs:
    kernel_cls_module: str
    kernel_cls_name: str
    plan: _VariantBuildPlan
    entry_symbol: str
    bisheng_executable: str
    bisheng_compile_flags: tuple[str, ...]
    include_dirs: tuple[str, ...]
    toolchain_options: dict
    fingerprint: dict
    compile_cwd: str


def _variant_entry_symbol(spec: KernelCompileSpec) -> str:
    kernel_entry_name = spec.entry_name or spec.kernel_name
    return f"{kernel_entry_name}__{spec.variant_key}_call"


def _write_text_if_changed(path: Path, content: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _merge_family_kernel_abi(
    current: KernelAbi | None,
    incoming: KernelAbi,
    variant_key: str,
) -> KernelAbi:
    if current is None:
        return incoming
    if incoming != current:
        raise ValueError(
            "All variants in a TileLang kernel must share the same exported "
            f"C ABI. Mismatch found in variant {variant_key!r}."
        )
    return current


def _run_variant_worker(args: _VariantWorkerArgs) -> _VariantBuildResult:
    mod = importlib.import_module(args.kernel_cls_module)
    kernel_cls = getattr(mod, args.kernel_cls_name)

    plan = args.plan
    compile_spec = plan.compile_spec
    kernel_spec = plan.kernel_spec

    source = kernel_cls.generate_source(**compile_spec.specialization)
    rendered_source = abi_entry.rename_variant_internal_symbols(
        abi_entry.rename_entry_symbol(source, compile_spec.source_entry_symbol, args.entry_symbol),
        compile_spec.variant_key,
    )
    kernel_abi = abi_entry.parse_kernel_abi(rendered_source, args.entry_symbol)
    plan.generated_source.write_text(rendered_source, encoding="utf-8")

    compile_cmd = [
        args.bisheng_executable,
        *args.bisheng_compile_flags,
        f"-Dg_tilingKey=g_tilingKey__{compile_spec.kernel_name}_{compile_spec.variant_key}",
        *[f"-I{d}" for d in args.include_dirs],
        str(plan.generated_source),
        "-c",
        "-o",
        str(plan.compiled_binary),
    ]
    run_checked(compile_cmd, cwd=args.compile_cwd)

    manifest = KernelVariantManifest(
        variant_key=compile_spec.variant_key,
        specialization=dict(compile_spec.specialization),
        dispatch_values=dict(compile_spec.dispatch_values),
        generated_source=str(plan.generated_source),
        compiled_binary=str(plan.compiled_binary),
        entry_symbol=args.entry_symbol,
        cache_key=plan.cache_key,
        toolchain_options=dict(args.toolchain_options),
        fingerprint=dict(args.fingerprint),
        compile_definitions=kernel_spec.render_compile_definitions(entry_symbol=args.entry_symbol),
    )
    return _VariantBuildResult(manifest=manifest, kernel_abi=kernel_abi)


def _read_family_manifest(path: Path) -> KernelFamilyManifest | None:
    if not path.is_file():
        return None
    try:
        return KernelFamilyManifest.read(path)
    except Exception:
        return None


def _render_variants_inc(
    kernel_name: str,
    kernel_cls: type[TilelangKernel],
    dispatch_schema: list[DispatchField],
    variants: list[KernelVariantManifest],
) -> str:
    renderer = getattr(kernel_cls, "render_variants_inc", None)
    if renderer is None:
        return render_family_variants_inc(
            kernel_name=kernel_name,
            dispatch_schema=dispatch_schema,
            variants=variants,
        )
    if not callable(renderer):
        raise TypeError(f"registered kernel class '{kernel_cls.__name__}' defines non-callable render_variants_inc")
    rendered = renderer(variants, dispatch_schema)
    if not isinstance(rendered, str):
        raise TypeError(f"registered kernel class '{kernel_cls.__name__}' render_variants_inc(...) must return str")
    return rendered


def _render_registry_inc(
    kernel_name: str,
    kernel_cls: type[TilelangKernel],
    dispatch_schema: list[DispatchField],
    kernel_abi: KernelAbi,
    variants: list[KernelVariantManifest],
) -> str:
    renderer = getattr(kernel_cls, "render_registry_inc", None)
    if renderer is None:
        return render_family_registry_inc(
            kernel_name=kernel_name,
            dispatch_schema=dispatch_schema,
            kernel_abi=kernel_abi,
            variants=variants,
        )
    if not callable(renderer):
        raise TypeError(f"registered kernel class '{kernel_cls.__name__}' defines non-callable render_registry_inc")
    rendered = renderer(variants, dispatch_schema, kernel_abi)
    if not isinstance(rendered, str):
        raise TypeError(f"registered kernel class '{kernel_cls.__name__}' render_registry_inc(...) must return str")
    return rendered


def _build_dependency_files(family: RegisteredKernelFamily) -> list[Path]:
    # Keep cache invalidation aligned with the split builder implementation.
    files = [
        Path(family.module.__file__).resolve(),
        Path(__file__).resolve(),
        Path(toolchain.__file__).resolve(),
        Path(kernel_registry.__file__).resolve(),
        Path(abi_entry.__file__).resolve(),
        Path(aot_utils.__file__).resolve(),
        Path(__file__).resolve().with_name("build.py"),
    ]
    dependency_modules = getattr(family.module, "DEPENDENCY_MODULES", ())
    if not isinstance(dependency_modules, tuple):
        raise TypeError(f"TileLang AOT module {family.module.__name__!r} must define DEPENDENCY_MODULES as a tuple")
    for dependency_module in dependency_modules:
        if not isinstance(dependency_module, ModuleType):
            raise TypeError(f"TileLang AOT module {family.module.__name__!r} has a non-module DEPENDENCY_MODULES entry")
        module_file = getattr(dependency_module, "__file__", None)
        if module_file is None:
            raise ValueError(f"TileLang dependency module {dependency_module.__name__!r} does not have a source file")
        files.append(Path(module_file).resolve())

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in files:
        if path in seen:
            continue
        seen.add(path)
        deduped.append(path)
    return deduped


def _portable_dependency_key(path: Path, repo_dir: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_dir).as_posix()
    except ValueError:
        return str(resolved)


def _hash_portable_dependencies(dependency_files: list[Path], repo_dir: Path) -> dict[str, str]:
    return {_portable_dependency_key(path, repo_dir): sha256_file(path) for path in dependency_files}


def _compute_portable_variant_cache_key(
    compile_spec: KernelCompileSpec,
    context: AscendBuildContext,
    dependency_hashes: dict[str, str],
    toolchain_binary_fp: str,
) -> str:
    """Compute a worktree-independent, toolchain-version-aware variant cache key."""
    payload = {
        "schema": 2,
        "spec": compile_spec.cache_key_material(),
        "toolchain_options": dict(context.toolchain_options),
        "bisheng_compile_flags": list(context.bisheng_compile_flags),
        "toolchain_binary_fp": toolchain_binary_fp,
        "dependencies": dependency_hashes,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class _FamilyBuildState:
    family: RegisteredKernelFamily
    family_output_dir: Path
    manifest_path: Path
    variant_manifest_by_key: dict[str, KernelVariantManifest]
    family_kernel_abi: KernelAbi | None = None
    finalized_manifest: KernelFamilyManifest | None = None


def _finalize_family(state: _FamilyBuildState) -> KernelFamilyManifest:
    if state.finalized_manifest is not None:
        return state.finalized_manifest
    family = state.family
    variant_manifests = [
        state.variant_manifest_by_key[compile_spec.variant_key] for compile_spec, _ in family.spec_pairs
    ]
    if state.family_kernel_abi is None:
        raise ValueError(f"TileLang kernel {family.kernel_name!r} produced no exported kernel ABI")

    variants_inc_path = state.family_output_dir / "variants.inc"
    _write_text_if_changed(
        variants_inc_path,
        _render_variants_inc(family.kernel_name, family.kernel_cls, family.dispatch_schema, variant_manifests),
    )
    registry_inc_path = state.family_output_dir / "registry.inc"
    _write_text_if_changed(
        registry_inc_path,
        _render_registry_inc(
            family.kernel_name,
            family.kernel_cls,
            family.dispatch_schema,
            state.family_kernel_abi,
            variant_manifests,
        ),
    )
    manifest = KernelFamilyManifest(
        target="ascend",
        kernel_name=family.kernel_name,
        output_dir=str(state.family_output_dir),
        variants_inc=str(variants_inc_path),
        registry_inc=str(registry_inc_path),
        dispatch_schema=list(family.dispatch_schema),
        kernel_abi=state.family_kernel_abi,
        variants=variant_manifests,
    )
    manifest.write_if_changed(state.manifest_path)
    state.finalized_manifest = manifest
    return manifest


def _try_restore_variant_from_shared_cache(
    cache_dir: Path | None,
    plan: _VariantBuildPlan,
    entry_symbol: str,
    context: AscendBuildContext,
) -> tuple[KernelVariantManifest, KernelAbi] | None:
    if cache_dir is None:
        return None
    vdir = cache_dir / "variants" / plan.compile_spec.kernel_name / plan.compile_spec.variant_key / plan.cache_key
    src_cpp = vdir / plan.generated_source.name
    src_obj = vdir / plan.compiled_binary.name
    if not _is_nonempty_file(src_cpp) or not _is_nonempty_file(src_obj):
        return None
    try:
        restore_file_if_changed(src_cpp, plan.generated_source)
        restore_file_if_changed(src_obj, plan.compiled_binary)
        cached_source = plan.generated_source.read_text(encoding="utf-8")
        kernel_abi = abi_entry.parse_kernel_abi(cached_source, entry_symbol)
        manifest = KernelVariantManifest(
            variant_key=plan.compile_spec.variant_key,
            specialization=dict(plan.compile_spec.specialization),
            dispatch_values=dict(plan.compile_spec.dispatch_values),
            generated_source=str(plan.generated_source),
            compiled_binary=str(plan.compiled_binary),
            entry_symbol=entry_symbol,
            cache_key=plan.cache_key,
            toolchain_options=dict(context.toolchain_options),
            fingerprint=dict(context.fingerprint),
            compile_definitions=plan.kernel_spec.render_compile_definitions(entry_symbol=entry_symbol),
        )
        return manifest, kernel_abi
    except Exception as exc:
        logger.warning(
            "Failed to restore TileLang variant %s:%s from shared cache; rebuilding: %s",
            plan.compile_spec.kernel_name,
            plan.compile_spec.variant_key,
            exc,
        )
        return None


def _save_variant_to_shared_cache(
    cache_dir: Path | None,
    plan: _VariantBuildPlan,
    *,
    force: bool = False,
) -> None:
    if cache_dir is None:
        return
    vroot = cache_dir / "variants" / plan.compile_spec.kernel_name / plan.compile_spec.variant_key
    final_dir = vroot / plan.cache_key
    has_valid_entry = _is_nonempty_file(final_dir / plan.compiled_binary.name) and _is_nonempty_file(
        final_dir / plan.generated_source.name
    )
    if not force and has_valid_entry:
        return
    tmp_dir: Path | None = None
    try:
        vroot.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp-", dir=vroot))
        copy_file_atomic(plan.generated_source, tmp_dir / plan.generated_source.name)
        copy_file_atomic(plan.compiled_binary, tmp_dir / plan.compiled_binary.name)
        if final_dir.exists() and (force or not has_valid_entry):
            stale_dir = vroot / f".stale-{plan.cache_key[:12]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            try:
                os.replace(final_dir, stale_dir)
                shutil.rmtree(stale_dir, ignore_errors=True)
            except OSError:
                pass
        try:
            os.replace(tmp_dir, final_dir)
            tmp_dir = None
        except OSError:
            # Another concurrent worker may have published final_dir first.
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir = None
    except Exception as exc:
        logger.warning(
            "Failed to save TileLang variant %s:%s to shared cache: %s",
            plan.compile_spec.kernel_name,
            plan.compile_spec.variant_key,
            exc,
        )
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def build_kernel_family(
    family: RegisteredKernelFamily,
    output_root: str | Path,
    context: AscendBuildContext,
    force: bool = False,
    jobs: int | str | None = None,
) -> KernelFamilyManifest:
    return build_kernel_families(
        [family],
        output_root=output_root,
        context=context,
        force=force,
        jobs=jobs,
    )[0]


def build_kernel_families(
    families: list[RegisteredKernelFamily],
    output_root: str | Path,
    context: AscendBuildContext,
    force: bool = False,
    jobs: int | str | None = None,
) -> list[KernelFamilyManifest]:
    """Build all kernel families using one flat ProcessPoolExecutor + shared variant cache."""
    resolved_output_root = Path(output_root).resolve()
    shared_cache_dir = resolve_tilelang_cache_dir()
    read_cache_dir = None if force else shared_cache_dir
    resolved_repo_root = repo_root().resolve()
    compile_cwd = str(resolved_repo_root)
    toolchain_binary_fp = compute_toolchain_binary_fingerprint()

    family_states: list[_FamilyBuildState] = []
    flat_tasks: list[tuple[int, _VariantWorkerArgs]] = []

    for fam_idx, family in enumerate(families):
        family_output_dir = resolved_output_root / "targets" / "ascend" / family.kernel_name
        family_output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = family_output_dir / "manifest.json"
        existing_manifest = _read_family_manifest(manifest_path)
        dependency_files = _build_dependency_files(family)
        dependency_hashes = _hash_portable_dependencies(dependency_files, resolved_repo_root)

        state = _FamilyBuildState(
            family=family,
            family_output_dir=family_output_dir,
            manifest_path=manifest_path,
            variant_manifest_by_key={},
        )

        for compile_spec, kernel_spec in family.spec_pairs:
            if compile_spec.target != "ascend":
                raise ValueError(f"Unsupported target for Ascend build.py: {compile_spec.target}")

            variant_output_dir = family_output_dir / compile_spec.variant_key
            variant_output_dir.mkdir(parents=True, exist_ok=True)
            generated_source = variant_output_dir / f"{compile_spec.kernel_name}_{compile_spec.variant_key}_kernel.cpp"
            compiled_binary = variant_output_dir / f"{compile_spec.kernel_name}_{compile_spec.variant_key}_kernel.o"

            cache_key = _compute_portable_variant_cache_key(
                compile_spec,
                context,
                dependency_hashes,
                toolchain_binary_fp,
            )
            entry_symbol = _variant_entry_symbol(compile_spec)

            cached_variant = (
                existing_manifest.get_variant(compile_spec.variant_key) if existing_manifest is not None else None
            )
            if (
                not force
                and cached_variant is not None
                and cached_variant.cache_key == cache_key
                and Path(cached_variant.generated_source).resolve() == generated_source
                and Path(cached_variant.compiled_binary).resolve() == compiled_binary
                and _is_nonempty_file(generated_source)
                and _is_nonempty_file(compiled_binary)
            ):
                cached_source = generated_source.read_text(encoding="utf-8")
                kernel_abi = abi_entry.parse_kernel_abi(cached_source, cached_variant.entry_symbol)
                state.family_kernel_abi = _merge_family_kernel_abi(
                    state.family_kernel_abi,
                    kernel_abi,
                    compile_spec.variant_key,
                )
                state.variant_manifest_by_key[compile_spec.variant_key] = KernelVariantManifest(
                    variant_key=compile_spec.variant_key,
                    specialization=dict(compile_spec.specialization),
                    dispatch_values=dict(compile_spec.dispatch_values),
                    generated_source=str(generated_source),
                    compiled_binary=str(compiled_binary),
                    entry_symbol=cached_variant.entry_symbol,
                    cache_key=cached_variant.cache_key,
                    toolchain_options=dict(context.toolchain_options),
                    fingerprint=dict(context.fingerprint),
                    compile_definitions=kernel_spec.render_compile_definitions(
                        entry_symbol=cached_variant.entry_symbol
                    ),
                )
                continue

            plan = _VariantBuildPlan(
                compile_spec=compile_spec,
                kernel_spec=kernel_spec,
                generated_source=generated_source,
                compiled_binary=compiled_binary,
                cache_key=cache_key,
            )

            restored = _try_restore_variant_from_shared_cache(read_cache_dir, plan, entry_symbol, context)
            if restored is not None:
                v_manifest, kernel_abi = restored
                state.family_kernel_abi = _merge_family_kernel_abi(
                    state.family_kernel_abi,
                    kernel_abi,
                    compile_spec.variant_key,
                )
                state.variant_manifest_by_key[compile_spec.variant_key] = v_manifest
                continue

            flat_tasks.append(
                (
                    fam_idx,
                    _VariantWorkerArgs(
                        kernel_cls_module=family.kernel_cls.__module__,
                        kernel_cls_name=family.kernel_cls.__name__,
                        plan=plan,
                        entry_symbol=entry_symbol,
                        bisheng_executable=context.bisheng_executable,
                        bisheng_compile_flags=context.bisheng_compile_flags,
                        include_dirs=tuple(str(d) for d in context.include_dirs),
                        toolchain_options=dict(context.toolchain_options),
                        fingerprint=dict(context.fingerprint),
                        compile_cwd=compile_cwd,
                    ),
                )
            )

        family_states.append(state)
        if len(state.variant_manifest_by_key) == len(family.spec_pairs):
            _finalize_family(state)

    if flat_tasks:
        max_workers = min(_resolve_tilelang_jobs(jobs), len(flat_tasks))
        # Use spawn rather than Linux's default fork.  Fork can inherit
        # TileLang/TVM lowering state from the parent process; in repeated full
        # builds this intermittently stalled after 242 variants
        # (fused_gdn_gating 240 + rope 2), before split_qkv_rmsnorm_mrope made
        # bisheng progress.
        multiprocessing_context = multiprocessing.get_context("spawn")
        executor = ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=multiprocessing_context,
        )
        future_to_meta: dict[Future[_VariantBuildResult], tuple[int, _VariantWorkerArgs]] = {}
        failed = False
        try:
            future_to_meta = {
                executor.submit(_run_variant_worker, wargs): (fam_idx, wargs) for fam_idx, wargs in flat_tasks
            }
            for future in as_completed(future_to_meta):
                fam_idx, wargs = future_to_meta[future]
                try:
                    result = future.result()
                except Exception as exc:
                    raise RuntimeError(
                        f"Ascend variant build failed for variant {wargs.plan.compile_spec.variant_key!r}"
                    ) from exc
                state = family_states[fam_idx]
                state.family_kernel_abi = _merge_family_kernel_abi(
                    state.family_kernel_abi,
                    result.kernel_abi,
                    result.manifest.variant_key,
                )
                state.variant_manifest_by_key[result.manifest.variant_key] = result.manifest
                _save_variant_to_shared_cache(shared_cache_dir, wargs.plan, force=force)
                if len(state.variant_manifest_by_key) == len(state.family.spec_pairs):
                    _finalize_family(state)
        except BaseException:
            failed = True
            logger.warning(
                "Aborting TileLang build after failure; cancelling queued variants and waiting for running workers."
            )
            for pending in future_to_meta:
                pending.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        finally:
            if not failed:
                executor.shutdown(wait=True)

    return [_finalize_family(state) for state in family_states]
