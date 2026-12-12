"""Firmware-rootfs projects: create the project at a rootfs root, import the
shared libraries the target's dynamic loader could find, and link a loaded
binary's imported symbols to the project library that exports them.

What Binary Ninja gives us, measured on 6.0: the ELF loader already creates
one `ExternalLibrary` per `DT_NEEDED` (`bv.libraries`, `bv.get_external_library`)
with `backing_file=None`, and one `ExternalLocation` per external import with
`library=None` (ELF does not say which NEEDED provides a symbol).
`add_external_library` on a name that exists returns None, so libraries are
always looked up first. Setting `library.backing_file` and `location.library`
persists through a database save and reload, but `bv.file.modified` does not
flip, so the bridge marks the target dirty itself.

Pure filesystem reasoning (rootfs detection, loader lookup paths, candidate
scanning) lives in `rootfs_layout`; ELF facts (NEEDED, SONAME, RPATH,
verneed-attributed imports, exports) in `elf_dynamic`. Neither imports BN; this
module imports `binaryninja` only inside `project_create` (tests substitute a
fake module) and never imports `bridge`.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import project_ops
from .bridge_state import _project_links, view_session_key
from .elf_dynamic import ElfDynamicInfo, parse_elf_dynamic, parse_elf_file
from .rootfs_layout import (
    DiscoveryBudget, LibraryCandidate, _library_digest, detect_root, discovery_budget,
    lookup_paths, scan_libraries,
)
from .target_hint import positional_selector

# One number for the writer here and the validating reader in `project_ops`
# (`ProjectManager.get_rootfs`, #1071); it lives there because this module
# imports that one.
METADATA_VERSION = project_ops.ROOTFS_METADATA_VERSION
# ld.so builds the global scope breadth-first over NEEDED; a firmware tree
# with a deeper chain than this is pathological, so the walk is bounded.
_MAX_SCOPE_DEPTH = 8


# -- project_create ----------------------------------------------------------


def project_create(bridge: Any, path: Any, name: Any = None, rootfs: Any = None) -> dict[str, Any]:
    """Create a new `.bnpr` at *path*, then own it exactly like `project_open`
    (ownership guard, registry). *rootfs* = `{"root", "platform"}` seeds the
    `bn.rootfs` metadata with an empty library inventory."""
    manager = bridge.projects
    if not isinstance(path, str) or not path.strip():
        raise RuntimeError("project_create: path must be the .bnpr directory to create")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise RuntimeError("project_create: name must be a non-empty string when given")
    canonical = project_ops.canonical_project_path(path)
    if canonical.exists():
        raise RuntimeError(
            f"project_create: {canonical} already exists; run `bn project open {canonical}`"
        )
    current = manager.current
    if current is not None:
        raise RuntimeError(
            f"A different project is already open in this bridge: {current.path}. "
            "Run `bn project close` first (one project per bridge instance)."
        )
    initial: dict[str, Any] | None = None
    if rootfs is not None:
        if not isinstance(rootfs, dict) or not isinstance(rootfs.get("root"), str):
            raise RuntimeError('project_create: rootfs must be {"root": ..., "platform": ...}')
        initial = _empty_metadata(
            os.path.realpath(rootfs["root"]), str(rootfs.get("platform") or "unknown"))
    project_name = (name or canonical.stem).strip()

    manager.create(str(canonical), project_name)
    if initial is not None:
        manager.set_rootfs(initial)
    bridge._write_registry()
    info = project_ops.project_info(bridge)
    info["opened"] = True
    info["created"] = True
    return info


def _empty_metadata(root: str, platform: str) -> dict[str, Any]:
    return {
        "version": METADATA_VERSION,
        "root": root,
        "platform": platform,
        "lookup_paths": [],
        "libs": {},
        "synced_at": None,
    }


# -- project_sync_libs -------------------------------------------------------


def _file_snapshot(manager: Any, state: Any) -> dict[str, tuple[str, str]]:
    """Keep only strings across unlocked discovery, not native project handles."""
    return {str(pf.id): (manager.path_in_project(pf), str(pf.path_on_disk))
            for pf in state.project.files}


def _blob_identity(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _check_source(cand: LibraryCandidate) -> None:
    """Keep parsing and native copying tied to the file hashed by discovery."""
    try:
        current = os.lstat(cand.realpath)
    except OSError as exc:
        raise RuntimeError(f"{cand.rel_realpath} unavailable; retry the sync") from exc
    if _blob_identity(current) != _blob_identity(cand.digest_stat):
        raise RuntimeError(f"{cand.rel_realpath} changed during discovery; retry the sync")


def _library_entry(cand: LibraryCandidate, info: ElfDynamicInfo) -> dict[str, Any]:
    return {
        "rel_realpath": cand.rel_realpath,
        "soname": info.soname,
        "names": _library_names(cand.names, info.soname),
        "paths": list(cand.paths),
        "sha256": cand.sha256,
        "e_machine": info.e_machine,
        "elf_class": info.elf_class,
    }


def project_sync_libs(
    bridge: Any, root: Any = None, platform: Any = None, dry_run: bool = False, *,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Discover unlocked, then revalidate and commit one atomic inventory update."""
    manager = bridge.projects
    with bridge._target_lock.read():
        state = manager.require()
        meta = manager.get_rootfs() or {}
        files = _file_snapshot(manager, state)
    restart_command = _restart_command(bridge)
    budget = DiscoveryBudget(
        cancelled=cancelled, restart=restart_command,
        # No instance id to restart (the GUI plugin, #1096 A6a): the only
        # lever left is the running application's own environment.
        gui_restart_hint=None if restart_command else _GUI_RESTART_HINT,
    )
    with discovery_budget(budget):
        if root is not None and (not isinstance(root, str) or not root.strip() or "\0" in root):
            raise RuntimeError("project_sync_libs: root must be a directory path when given")
        if platform is not None and (not isinstance(platform, str) or not platform.strip()):
            raise RuntimeError("project_sync_libs: platform must be a string when given")
        chosen_root = root or meta.get("root")
        if not chosen_root:
            raise RuntimeError(
                "project_sync_libs: this project records no rootfs; pass root (or run "
                "`bn project init <root>`)"
            )
        if not isinstance(chosen_root, str) or "\0" in chosen_root:
            raise RuntimeError("project_sync_libs: recorded root must be a directory path")
        chosen_root = os.path.realpath(os.path.expanduser(chosen_root))
        if not os.path.isdir(chosen_root):
            raise RuntimeError(f"project_sync_libs: rootfs is not a directory: {chosen_root}")
        chosen_platform = platform or meta.get("platform")
        if not chosen_platform or chosen_platform == "unknown":
            detected = detect_root(chosen_root, explicit=True)
            chosen_platform = detected.platform if detected is not None else "unknown"
        notes: list[str] = []
        paths = lookup_paths(chosen_root, str(chosen_platform))
        if not paths:
            notes.append(f"no library lookup paths for platform {chosen_platform!r} under {chosen_root}")
        candidates, scan_notes = scan_libraries(chosen_root, paths)
        notes.extend(scan_notes)
        inventory = meta.get("libs") or {}
        existing = {
            str(entry.get("rel_realpath"))
            for file_id, entry in inventory.items() if file_id in files
        }
        # An explicit import can own the exact path before the first sync.
        # Never choose a winner among duplicate native rows.
        occupied: dict[str, str | None] = {}
        for file_id, (path, _) in files.items():
            occupied[path] = None if path in occupied else file_id
        adopt: dict[str, tuple[int, ...]] = {}
        parsed: dict[str, ElfDynamicInfo | None] = {}
        # Validate every candidate and parse new blobs before entering bulk mode.
        for cand in candidates:
            budget.check()
            project_ops._refuse_finding_path("/".join(
                project_ops.folder_components(cand.dir_in_root) + [cand.names[0]]))
            if cand.rel_realpath not in existing:
                # One unit per file parsed; its bytes were charged per MiB by
                # the hash. `check` is the parser's cancellation/deadline probe
                # (called per symbol name read), not a per-symbol charge (#1075).
                budget.charge(files=1)
                parsed[cand.rel_realpath] = parse_elf_file(
                    cand.realpath, expected_stat=cand.digest_stat, check=budget.check)
                _check_source(cand)
                path = cand.rel_realpath
                if parsed[path] is None or path not in occupied:
                    continue
                file_id = occupied[path]
                if file_id is None:
                    notes.append(f"{path}: multiple project files at this path; skipped")
                    continue
                if file_id in inventory:
                    notes.append(f"{path}: file {file_id} already belongs to another library; skipped")
                    continue
                try:
                    # The same budgeted, cancellable hash as the rootfs scan.
                    blob = files[file_id][1]
                    digest = _library_digest(blob) if os.lstat(blob).st_size == cand.size else None
                except OSError as exc:
                    notes.append(f"{path}: cannot read project file {file_id}: {exc.strerror}; skipped")
                    continue
                if digest is None or digest[1] != cand.sha256:
                    notes.append(f"{path}: project file {file_id} has different content; skipped")
                    continue
                adopt[file_id] = _blob_identity(digest[0])
        notes.extend(budget.notes)
        with bridge._write_operation_lock():
            budget.check()
            if manager.current is not state or (manager.get_rootfs() or {}) != meta or (
                _file_snapshot(manager, state) != files
            ):
                raise RuntimeError("project_sync_libs: project changed during discovery; retry the sync")
            for file_id, identity in adopt.items():
                try:
                    current = os.lstat(files[file_id][1])
                except OSError as exc:
                    raise RuntimeError(f"project file {file_id} unavailable; retry the sync") from exc
                if _blob_identity(current) != identity:
                    raise RuntimeError(f"project file {file_id} changed during discovery; retry the sync")
            return _apply_sync(
                manager, state, meta, chosen_root, str(chosen_platform),
                paths, candidates, parsed, notes, bool(dry_run), budget,
                files, occupied, adopt,
            )


_GUI_RESTART_HINT = "restart Binary Ninja with {variable}={doubled} set in its environment"


def _restart_command(bridge: Any) -> str | None:
    """`bn session restart <id>` for the headless bridge that read the discovery
    limits at start; None for the GUI plugin, which has no instance id -- its
    caller then falls back to `_GUI_RESTART_HINT` (#1096 A6a), since nothing
    was printed at all before."""
    instance_id = getattr(bridge, "instance_id", None)
    if not isinstance(instance_id, str) or not instance_id:
        return None
    return f"bn session restart {positional_selector(instance_id)}"


def _apply_sync(
    manager: Any, state: Any, meta: dict[str, Any], chosen_root: str, chosen_platform: str,
    paths: list[Any], candidates: list[Any], parsed: dict[str, ElfDynamicInfo | None],
    notes: list[str], dry_run: bool, budget: DiscoveryBudget,
    files: dict[str, tuple[str, str]], occupied: dict[str, str | None],
    adopt: dict[str, tuple[int, ...]],
) -> dict[str, Any]:
    libs = {file_id: dict(entry) for file_id, entry in (meta.get("libs") or {}).items()
            if file_id in files}
    by_rel = {str(entry.get("rel_realpath")): (file_id, entry) for file_id, entry in libs.items()}
    # Rebuild conflicts on every sync. They participate in loader lookup but
    # are not project libraries and must never supply a backing file.
    blocked: dict[str, dict[str, Any]] = {}
    imported_files: list[tuple[Any, dict[str, Any]]] = []
    planned: list[dict[str, Any]] = []
    changed: list[dict[str, str]] = []
    skipped_existing = 0
    skipped_not_elf = 0

    to_import: list[tuple[Any, ElfDynamicInfo]] = []
    for cand in candidates:
        if cand.rel_realpath in by_rel:
            skipped_existing += 1
            file_id, entry = by_rel[cand.rel_realpath]
            if entry.get("sha256") != cand.sha256:
                changed.append({"rel_realpath": cand.rel_realpath, "project_file_id": file_id})
            else:
                # Lookup aliases can change without changing the library bytes.
                entry["names"] = _library_names(cand.names, entry.get("soname"))
                entry["paths"] = list(cand.paths)
            continue
        info = parsed[cand.rel_realpath]
        if info is None:
            skipped_not_elf += 1
            notes.append(f"{cand.rel_realpath}: not a dynamic ELF object; skipped")
            continue
        notes.extend(f"{cand.rel_realpath}: {note}" for note in info.notes)
        if cand.rel_realpath in occupied:
            skipped_existing += 1
            file_id = occupied[cand.rel_realpath]
            if file_id is not None and file_id in adopt:
                libs[file_id] = _library_entry(cand, info)
                action = "would adopt" if dry_run else "adopted"
                notes.append(f"{cand.rel_realpath}: {action} matching project file {file_id}")
            else:
                blocked[cand.rel_realpath] = _library_entry(cand, info)
            continue
        to_import.append((cand, info))
    lookup_rows = [{"path": lp.path_in_root, "source": lp.source} for lp in paths]

    if dry_run:
        for cand, info in to_import:
            planned.append({
                "id": None,
                "name": cand.names[0],
                "path": cand.dir_in_root.rstrip("/") + "/" + cand.names[0],
                "rel_realpath": cand.rel_realpath,
                "names": _library_names(cand.names, info.soname),
                "paths": list(cand.paths),
                "sha256": cand.sha256,
                "size": cand.size,
            })
        if to_import:
            notes.append(f"dry run: {len(to_import)} libraries would be imported; nothing written")
    else:
        project = state.project
        metadata_attempted = False
        try:
            if to_import:
                import_error: BaseException | None = None
                # BN's bulk context ends bulk mode only after a normal yield.
                # Capture failures inside it, then propagate after it exits.
                with project.bulk_operation():
                    try:
                        for cand, info in to_import:
                            budget.check()
                            entry = _library_entry(cand, info)
                            folder = manager.ensure_folder(cand.dir_in_root)
                            pf = project.create_file_from_path(
                                cand.realpath, folder, cand.names[0],
                                "rootfs library; names: " + ", ".join(entry["names"]),
                            )
                            imported_files.append((pf, entry))
                            _check_source(cand)
                            libs[str(pf.id)] = entry
                    except BaseException as exc:
                        import_error = exc
                if import_error is not None:
                    raise import_error
            budget.check()
            metadata_attempted = True
            manager.set_rootfs({
                "version": METADATA_VERSION,
                "root": chosen_root,
                "platform": str(chosen_platform),
                "lookup_paths": lookup_rows,
                "libs": libs,
                "blocked_libs": blocked,
                "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
        except BaseException as exc:
            rollback_errors: list[str] = []
            for pf, _ in reversed(imported_files):
                try:
                    if project.delete_file(pf) is False:
                        raise RuntimeError("delete_file returned false")
                except Exception as rollback_exc:  # noqa: BLE001
                    rollback_errors.append(f"file {pf.id}: {rollback_exc}")
            if metadata_attempted:
                try:
                    # A sync that found no metadata restores "none", not `{}`:
                    # the reader refuses a versionless blob (#1071).
                    if meta:
                        manager.set_rootfs(meta)
                    else:
                        manager.clear_rootfs()
                except Exception as rollback_exc:  # noqa: BLE001
                    rollback_errors.append(f"metadata: {rollback_exc}")
            if rollback_errors:
                raise RuntimeError(
                    f"Library sync failed: {exc}; rollback incomplete: "
                    + "; ".join(rollback_errors)
                ) from exc
            raise
        if imported_files:
            index = manager.sibling_index(list(state.project.files))
            planned = [manager.file_row(pf, None, index) for pf, _ in imported_files]
    return {
        "root": chosen_root,
        "platform": str(chosen_platform),
        "lookup_paths": lookup_rows,
        "imported": planned,
        "skipped_existing": skipped_existing,
        "changed": changed,
        "skipped_not_elf": skipped_not_elf,
        "dry_run": bool(dry_run),
        "notes": notes,
    }


def _library_names(names: list[str], soname: str | None) -> list[str]:
    """Every spelling a `DT_NEEDED` may use for this file: the real basename
    first, then the symlink spellings, then the SONAME when it is new."""
    out = list(names)
    if soname and soname not in out:
        out.append(soname)
    return out


# -- project_libs ------------------------------------------------------------


def project_libs(bridge: Any) -> dict[str, Any]:
    manager = bridge.projects
    state = manager.require()
    meta = manager.get_rootfs()
    if meta is None:
        raise RuntimeError(
            "this project records no rootfs libraries; run `bn project init <root>` or "
            "`bn project libs --sync --root <root>`"
        )
    files = list(state.project.files)
    by_id = {str(pf.id): pf for pf in files}
    index = manager.sibling_index(files)
    rows: list[dict[str, Any]] = []
    for file_id, entry in (meta.get("libs") or {}).items():
        pf = by_id.get(str(file_id))
        if pf is None:
            continue  # A deleted provider is not part of the live library inventory.
        sibling = manager.sibling_database(pf, index, allow_ambiguous=True)
        rows.append({
            "project_file_id": str(file_id),
            "project_path": manager.path_in_project(pf) if pf is not None else None,
            "rel_realpath": entry.get("rel_realpath"),
            "soname": entry.get("soname"),
            "names": list(entry.get("names") or []),
            "e_machine": entry.get("e_machine"),
            "elf_class": entry.get("elf_class"),
            "sibling_database_id": str(sibling.id) if sibling is not None else None,
        })
    rows.sort(key=lambda r: (r["project_path"] is None, r["project_path"] or "", r["project_file_id"]))
    return {
        "root": meta.get("root"),
        "platform": meta.get("platform"),
        "synced_at": meta.get("synced_at"),
        "libs": rows,
    }


# -- project_link ------------------------------------------------------------


@dataclass(slots=True)
class _Library:
    """One project library from the `bn.rootfs` inventory."""
    file_id: str
    pf: Any
    rel_realpath: str
    names: list[str]
    paths: list[str]
    e_machine: int | None
    elf_class: int | None
    project_path: str
    sibling: Any  # the `<name>.bndb` project file, or None
    sha256: str | None = None
    # Name by which the global-scope walk first reached this library.
    needed_as: str = ""



@dataclass(slots=True)
class _Plan:
    libraries: list[dict[str, Any]] = field(default_factory=list)
    scope: list[str] = field(default_factory=list)
    # (location, library name, symbol, set target_symbol?) per assignment.
    assignments: list[tuple[Any, str, str, bool]] = field(default_factory=list)
    # (library name, backing project file) per rebinding; planning never writes.
    rebinds: list[tuple[str, Any]] = field(default_factory=list)
    # Final provider ids for direct dependencies and used transitive libraries.
    # Publish only after successful apply/readback (#1146).
    providers: dict[str, str] = field(default_factory=dict)
    # {"name", "from_id", "from_path", "to_id", "to_path"} per rebinding --
    # the provider CHANGE, which a count alone hides (#1078).
    rebind_rows: list[dict[str, Any]] = field(default_factory=list)
    # NEEDED name -> why it was left unresolved although an inventory row
    # matched it (an alias-only candidate refused, #1078).
    library_reasons: dict[str, str] = field(default_factory=dict)
    linked: int = 0
    already_linked: int = 0
    relinked: int = 0
    # Per-symbol outcome rows: {"symbol", "address", "library", "action"}.
    locations: list[dict[str, Any]] = field(default_factory=list)
    unresolved: list[dict[str, str]] = field(default_factory=list)
    ambiguous: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def project_link(
    bridge: Any, target: Any, dry_run: bool = False, relink: bool = False,
) -> dict[str, Any]:
    bv = bridge.targets.resolve(target)
    target_id = bridge.targets.target_id_for_view(bv)
    result = link_view(bridge, bv, dry_run=bool(dry_run), relink=bool(relink))
    if target_id is not None:
        result["target_id"] = target_id
    return result


def link_view(
    bridge: Any, bv: Any, *, dry_run: bool = False, relink: bool = False,
    from_load: bool = False,
) -> dict[str, Any]:
    """Bind *bv*'s NEEDED libraries to the project files that provide them and
    assign each unassigned external location the library exporting its symbol.

    Resolution prefers matching loader filenames of the target's ELF class and
    machine, ordered by RPATH then loader lookup paths (RUNPATH after the
    environment). SONAME-only inventory aliases are a disclosed fallback, not
    allowed to outrank an exact filename. The global scope is the breadth-first
    closure over NEEDED. A symbol binds to its known verneed provider, or to the
    first scope export unless parsing explicitly reports unread requirements.

    *from_load* keeps verified deterministic links clean. A failed automatic
    apply is dirty, just like an explicit link, because writes may have landed.
    """
    manager = bridge.projects
    state = manager.require()
    binding = bridge.targets.project_binding(bv)
    pf = getattr(bv, "project_file", None)
    if binding is not None:
        # A first save records the database identity while BN can keep exposing
        # the raw ProjectFile, even after that raw row/blob has been deleted.
        file_id, project_path = binding
        pf = next((
            owned for owned in state.project.files
            if str(owned.id) == file_id and manager.path_in_project(owned) == project_path
        ), None)
        if pf is None:
            raise RuntimeError("project_link: target belongs to a different project")
    elif pf is not None and not any(
        _same_file(pf, owned)
        and os.path.realpath(str(pf.path_on_disk)) == os.path.realpath(str(owned.path_on_disk))
        for owned in state.project.files
    ):
        raise RuntimeError("project_link: target belongs to a different project")
    meta = manager.get_rootfs() or {}
    inventory = _inventory(manager, state, meta)
    plan = _Plan()

    target_elf = _target_elf_info(bv)
    is_elf = _view_type_name(bv) == "ELF"
    needed = _view_libraries(bv)
    if is_elf and target_elf is not None:
        needed = list(target_elf.needed)

    # A backing can disappear on replay after forced deletion. Fall back to
    # the last verified provider, including names reached only through the
    # dependency closure (#1078, #1146). Live bindings take precedence.
    session = view_session_key(bv)
    database = binding is not None or bool(getattr(bv.file, "has_database", False))
    live = _project_links.get(session) if database else None
    previous: dict[str, str] = {}
    # A record that cannot be read is neither consulted nor, below, rewritten.
    links_error: str | None = None
    if pf is not None:
        try:
            previous.update(manager.get_links()["targets"].get(str(pf.id), {}).get("providers", {}))
        except Exception as exc:  # noqa: BLE001 - LinkRecordUnreadable, or BN itself
            links_error = str(exc)
            plan.notes.append(f"link record not consulted and not updated: {exc}")
    if live is not None:
        previous.update(live)
    lib_objects = {name: _external_library(bv, name, create=False) for name in needed}
    # Capture the pre-apply bindings too: a database from before #1146 may
    # already use a child absent from its record, even on the first relink.
    backings = {name: getattr(lib, "backing_file", None) for name, lib in lib_objects.items()}
    locations: list[tuple[Any, str | None]] = []
    if is_elf:
        for loc in _external_locations(bv):
            lib = getattr(loc, "library", None)
            name = _library_name(lib)
            locations.append((loc, name))
            if name and name not in backings:
                backings[name] = getattr(lib, "backing_file", None)
    for name, backing in backings.items():
        if backing is not None:
            previous[name] = str(backing.id)
    resolver = _Resolver(manager, inventory, meta, target_elf, plan, previous,
                         list(state.project.files))
    direct: dict[str, _Library | None] = {}
    scope: list[_Library] = []
    if is_elf:
        direct, scope = resolver.global_scope(needed)
    else:
        for name in needed:
            direct[name] = resolver.resolve(name, by_basename=True)
            if direct[name] is not None:
                scope.append(direct[name])
    plan.scope = [lib.needed_as for lib in scope]

    # Step 3: bind each NEEDED library's backing project file.
    for name in needed:
        entry = direct.get(name)
        plan.libraries.append(_library_row(name, entry, plan.library_reasons.get(name)))
        if entry is None:
            if name in previous:
                plan.providers[name] = previous[name]
            continue
        backing = entry.sibling if entry.sibling is not None else entry.pf
        plan.providers[name] = str(backing.id)
        if not _same_file(backings[name], backing):
            plan.rebinds.append((name, backing))
            plan.rebind_rows.append(_rebind_row(name, previous.get(name), backing, resolver))

    # Step 4: assign a library to every external location lacking one.
    if is_elf:
        _plan_locations(bv, locations, scope, direct, lib_objects, target_elf, resolver, plan,
                        relink=relink)

    writes = len(plan.assignments) + len(plan.rebinds)
    # Record the saved baseline before the first write, not the first
    # successful write: a failed apply can leave a different backing live.
    if (database and pf is not None and not dry_run
            and session not in _project_links and links_error is None):
        manager.record_links(str(pf.id), manager.path_in_project(pf), previous)
    status = "noop" if writes == 0 else "verified"
    attempted = False
    verified = False
    if not dry_run and writes:
        try:
            for name, backing in plan.rebinds:
                lib = lib_objects.get(name)
                if lib is None:
                    attempted = True
                    if not from_load:
                        bridge.targets.mark_dirty(bv)
                    lib = _external_library(bv, name, create=True)
                    if lib is None:
                        raise RuntimeError(f"Binary Ninja could not create external library {name}")
                    lib_objects[name] = lib
                attempted = True
                if not from_load:
                    bridge.targets.mark_dirty(bv)
                lib.backing_file = backing
            for loc, name, symbol, set_target in plan.assignments:
                attempted = True
                if not from_load:
                    bridge.targets.mark_dirty(bv)
                lib = lib_objects.get(name) or _external_library(bv, name, create=False)
                loc.library = lib
                if set_target:
                    loc.target_symbol = symbol
            failures = _readback(bv, plan)
            if failures:
                status = "verification_failed"
                plan.notes.extend(failures)
            else:
                verified = True
        except Exception as exc:  # noqa: BLE001 - preserve partial-write evidence
            status = "internal_error"
            plan.notes.append(f"import linking apply/readback failed: {exc}")
        finally:
            if database and pf is not None and attempted and not verified:
                # Readback itself may be broken. Don't re-enumerate or let
                # partial writes pass as a known snapshot on the next save.
                _project_links[session] = None
                plan.notes.append("Live providers are unverified; retry project link before saving.")
            if from_load and attempted and not verified:
                bridge.targets.mark_dirty(bv)
    success = status not in {"verification_failed", "internal_error"}
    if not success:
        plan.notes.append(
            "link counters describe the planned changes, not verified completed writes")
    if pf is not None and not dry_run and success and links_error is None:
        if database:
            _project_links[session] = plan.providers
        else:
            try:
                manager.record_links(str(pf.id), manager.path_in_project(pf), plan.providers)
            except Exception as exc:  # noqa: BLE001
                plan.notes.append(f"link record not updated in project metadata: {exc}")
    return {
        "status": status,
        "success": success,
        "preview": bool(dry_run),
        "committed": (not dry_run) and success,
        "dry_run": bool(dry_run),
        "libraries": plan.libraries,
        "scope": plan.scope,
        "linked": plan.linked,
        "already_linked": plan.already_linked,
        "relinked": plan.relinked,
        "rebound": len(plan.rebinds),
        "rebinds": plan.rebind_rows,
        "locations": plan.locations,
        "unresolved": plan.unresolved,
        "ambiguous_libraries": plan.ambiguous,
        "notes": plan.notes,
        "measured": success,
    }


def _rebind_row(name: str, from_id: str | None, backing: Any, resolver: "_Resolver") -> dict[str, Any]:
    return {
        "name": name,
        "from_id": from_id,
        "from_path": resolver.path_of(from_id),
        "to_id": str(backing.id),
        "to_path": resolver.path_of(str(backing.id)),
    }


def _inventory(manager: Any, state: Any, meta: dict[str, Any]) -> list[_Library]:
    libs = meta.get("libs") or {}
    blocked = meta.get("blocked_libs") or {}
    if not libs and not blocked:
        return []
    files = list(state.project.files)
    by_id = {str(pf.id): pf for pf in files}
    index = manager.sibling_index(files)
    out: list[_Library] = []
    for path, entry in blocked.items():
        # Only actual loader spellings obstruct lookup, not SONAME aliases.
        paths = entry.get("paths") or [entry["rel_realpath"]]
        out.append(_Library(
            file_id="", pf=None, sibling=None, project_path=path,
            rel_realpath=entry["rel_realpath"], paths=paths,
            names=[os.path.basename(p) for p in paths],
            e_machine=entry.get("e_machine"), elf_class=entry.get("elf_class"),
        ))
    for file_id, entry in libs.items():
        pf = by_id.get(str(file_id))
        if pf is None:
            continue  # deleted from the project since the sync; not linkable
        out.append(_Library(
            file_id=str(file_id),
            pf=pf,
            rel_realpath=str(entry.get("rel_realpath") or ""),
            names=[str(n) for n in (entry.get("names") or [])],
            paths=[str(p) for p in (entry.get("paths") or [entry.get("rel_realpath") or ""])],
            e_machine=entry.get("e_machine"),
            elf_class=entry.get("elf_class"),
            project_path=manager.path_in_project(pf),
            sibling=manager.sibling_database(pf, index),
            sha256=str(entry["sha256"]) if entry.get("sha256") else None,
        ))
    return out


class _Resolver:
    """NEEDED name -> project library, with the loader's preference order."""

    def __init__(self, manager: Any, inventory: list[_Library], meta: dict[str, Any],
                 target_elf: ElfDynamicInfo | None, plan: _Plan,
                 previous: dict[str, str] | None = None,
                 project_files: list[Any] | None = None) -> None:
        self._manager = manager
        self._inventory = inventory
        self._plan = plan
        self._class = target_elf.elf_class if target_elf is not None else None
        self._machine = target_elf.e_machine if target_elf is not None else None
        self._meta = meta
        self._target_elf = target_elf
        self._cache: dict[tuple[Any, ...], _Library | None] = {}
        # Library name -> current provider id, including used children.
        self.previous = previous or {}
        self._paths = {
            str(pf.id): manager.path_in_project(pf) for pf in (project_files or [])
        }
        # Live project file ids, or None when the caller did not say (then
        # "gone from the project" cannot be judged and is never assumed).
        self._live = set(self._paths) if project_files is not None else None

    def path_of(self, file_id: str | None) -> str | None:
        """Path in the project of a live file id; None for a deleted one."""
        return self._paths.get(file_id) if file_id is not None else None

    def _alias_rebind_refusal(self, name: str, wanted: str, chosen: _Library) -> str | None:
        """Why an ALIAS-ONLY candidate may not replace *name*'s current provider.

        Firmware ships two different files claiming one SONAME: the versioned
        file the loader maps, and a dev-name copy with different bytes. Once
        the bound provider is gone, the copy matches by alias alone; binding it
        would attribute the analysis to a library the loader never used (#1078).
        It is accepted only when its recorded content equals the previous
        provider's -- a renamed copy of the same bytes. None means allowed.
        With no previous provider the inventory answers instead
        (`_first_binding_refusal`).
        """
        prev_id = self.previous.get(name)
        if prev_id is None:
            return self._first_binding_refusal(name, wanted, chosen)
        if _same_file(prev_id, chosen.pf) or _same_file(prev_id, chosen.sibling):
            return None
        prev_entry = (self._meta.get("libs") or {}).get(prev_id) or {}
        prev_sha = prev_entry.get("sha256")
        if prev_sha and chosen.sha256 and str(prev_sha) == chosen.sha256:
            self._plan.notes.append(
                f"{name}: provider {prev_id} replaced by {chosen.project_path}, "
                "an alias-only match with the same recorded content")
            return None
        state = (
            "is gone" if prev_id not in self._paths
            else f"({self._paths[prev_id]}) no longer matches this name"
        )
        content = (
            "different content" if prev_sha and chosen.sha256
            else "content that cannot be compared with the previous provider's"
        )
        return (
            f"{name}: previous provider {prev_id} {state}; alias-only candidate "
            f"{chosen.project_path} has {content}; import the loader's file and "
            "relink, or bind it deliberately"
        )

    def _first_binding_refusal(self, name: str, wanted: str, chosen: _Library) -> str | None:
        """The same question for a name that was never bound (#1078 review).

        There is no previous provider to compare with, but the inventory may
        still record the loader's own file: an entry one of whose lookup paths
        is the NEEDED filename, whose project file has since been deleted (the
        inventory keeps deleted entries until the next sync). When it does and
        the alias-only candidate's recorded content differs -- or cannot be
        compared -- the candidate is not a stand-in for it. With no such entry
        an alias-only match stays the disclosed fallback it always was.
        """
        if self._live is None:
            return None
        gone: list[tuple[str, str, Any]] = []
        for file_id, entry in (self._meta.get("libs") or {}).items():
            if str(file_id) in self._live or not isinstance(entry, dict):
                continue
            machine, elf_class = entry.get("e_machine"), entry.get("elf_class")
            if self._class and elf_class and elf_class != self._class:
                continue
            if self._machine and machine and machine != self._machine:
                continue
            paths = [str(p) for p in (entry.get("paths") or [entry.get("rel_realpath") or ""])]
            if any(os.path.basename(path) == wanted for path in paths):
                gone.append((str(entry.get("rel_realpath") or paths[0]), str(file_id),
                             entry.get("sha256")))
        if not gone:
            return None
        gone.sort()
        same = next((row for row in gone
                     if row[2] and chosen.sha256 and str(row[2]) == chosen.sha256), None)
        if same is not None:
            self._plan.notes.append(
                f"{name}: the loader's file {same[0]} ({same[1]}) is no longer in the "
                f"project; bound to {chosen.project_path}, an alias-only match with the "
                "same recorded content")
            return None
        rel, file_id, sha = gone[0]
        content = (
            "different content" if sha and chosen.sha256
            else "content that cannot be compared with that file's"
        )
        return (
            f"{name}: the loader's file {rel} ({file_id}) is no longer in the project; "
            f"alias-only candidate {chosen.project_path} has {content}; import the "
            "loader's file and relink, or bind it deliberately"
        )

    def resolve(
        self, name: str, *, by_basename: bool = False,
        requester: ElfDynamicInfo | None = None,
        inherited_rpath: tuple[str, ...] = (),
    ) -> _Library | None:
        rank = _directory_rank(self._meta, requester, inherited_rpath)
        key = (name, by_basename, tuple(rank.items()))
        if key in self._cache:
            return self._cache[key]
        wanted = os.path.basename(name) if by_basename else name
        exact_path = not by_basename and "/" in name
        if exact_path and not name.startswith("/"):
            self._plan.notes.append(
                f"{name}: relative DT_NEEDED path requires the firmware process working directory")
            self._cache[key] = None
            return None
        normalized = os.path.normpath(name) if exact_path else ""
        matches = [
            lib for lib in self._inventory
            if self._compatible(lib) and (
                normalized in lib.paths or normalized == lib.rel_realpath
                if exact_path else wanted in lib.names
            )
        ]
        filename_matches: list[_Library] = []
        if not exact_path:
            # SONAME is an identity alias, not a filename ld.so searches for.
            # Never let an unrelated spelling outrank an available exact file.
            filename_matches = [
                lib for lib in matches
                if any(os.path.basename(path) == wanted for path in lib.paths)
            ]
            if filename_matches:
                matches = filename_matches
            elif matches:
                self._plan.notes.append(
                    f"{name}: only SONAME/identity aliases match; no loader filename match")
        chosen: _Library | None = None
        # list.sort temporarily empties its list while evaluating keys. Capture
        # this before sorting: matches may be the filename_matches list itself.
        rank_filename_paths = not exact_path and bool(filename_matches)
        if matches:
            matches.sort(key=lambda lib: (
                0 if exact_path else min((rank.get(os.path.dirname(path) or "/", len(rank))
                     for path in lib.paths
                     if not rank_filename_paths
                     or os.path.basename(path) == wanted), default=len(rank)),
                lib.pf is not None, lib.project_path))
            chosen = matches[0]
            refusal = None
            if chosen.pf is None:
                refusal = (
                    f"{name}: loader candidate {chosen.rel_realpath} was blocked by an "
                    "occupied project path; resolve the conflict and sync libraries again")
            elif not exact_path and not filename_matches:
                refusal = self._alias_rebind_refusal(name, wanted, chosen)
            if refusal is not None:
                self._plan.library_reasons[name] = refusal
                self._plan.notes.append(refusal)
                chosen = None
            elif len(matches) > 1:
                self._plan.ambiguous.append({
                    "name": name,
                    "chosen": chosen.project_path,
                    "candidates": [lib.project_path for lib in matches],
                })
        self._cache[key] = chosen
        return chosen

    def _compatible(self, lib: _Library) -> bool:
        # A target whose header could not be read matches any library; so does
        # an inventory row without class/machine.
        if self._class and lib.elf_class and lib.elf_class != self._class:
            return False
        if self._machine and lib.e_machine and lib.e_machine != self._machine:
            return False
        return True

    def info(self, lib: _Library) -> ElfDynamicInfo | None:
        """Parsed dynamic facts of the library blob, from the manager's cache."""
        blob = str(getattr(lib.pf, "path_on_disk", "") or "")
        try:
            st = os.stat(blob)
        except OSError:
            return None
        key = (lib.file_id, int(st.st_size), int(st.st_mtime_ns))
        cache = self._manager.export_cache
        if key in cache:
            return cache[key]
        info = parse_elf_file(blob)
        for stale in [k for k in cache if k[0] == lib.file_id]:
            del cache[stale]
        cache[key] = info
        return info

    def global_scope(self, needed: list[str]) -> tuple[dict[str, _Library | None], list[_Library]]:
        """Breadth-first over NEEDED, then each resolved library's own NEEDED
        (depth-bounded, each name and each library once), in ld.so order."""
        direct: dict[str, _Library | None] = {}
        scope: list[_Library] = []
        seen_names: set[str] = set()
        seen_ids: set[str] = set()
        queue: deque[tuple[str, int, ElfDynamicInfo | None, tuple[str, ...]]] = deque(
            (name, 0, self._target_elf, ()) for name in needed)
        while queue:
            name, depth, requester, inherited_rpath = queue.popleft()
            if name in seen_names:
                if depth == 0 and name not in direct:
                    direct[name] = self.resolve(
                        name, requester=requester, inherited_rpath=inherited_rpath)
                continue
            seen_names.add(name)
            lib = self.resolve(name, requester=requester, inherited_rpath=inherited_rpath)
            if depth == 0:
                direct[name] = lib
            if lib is None or lib.file_id in seen_ids:
                continue
            seen_ids.add(lib.file_id)
            lib.needed_as = name
            scope.append(lib)
            if depth >= _MAX_SCOPE_DEPTH:
                self._plan.notes.append(
                    f"global scope cut at depth {_MAX_SCOPE_DEPTH} below {name}")
                continue
            info = self.info(lib)
            if info is None:
                self._plan.notes.append(
                    f"{lib.project_path}: library blob could not be parsed; its NEEDED "
                    "and exports are unknown")
                continue
            ancestor_rpath = tuple(_split_search_path(
                requester.rpath if requester is not None and requester.runpath is None else None
            )) + inherited_rpath
            for dep in info.needed:
                # RPATH travels down the loader ancestry; RUNPATH does not.
                queue.append((dep, depth + 1, info, ancestor_rpath))
        return direct, scope


def _directory_rank(
    meta: dict[str, Any], target_elf: ElfDynamicInfo | None,
    inherited_rpath: tuple[str, ...] = (),
) -> dict[str, int]:
    """Requester and ancestor RPATH, environment, requester RUNPATH, defaults.

    A requester carrying RUNPATH ignores the RPATH chain for its own lookup.
    """
    ordered: list[str] = []
    rpath = _split_search_path(
        target_elf.rpath if target_elf is not None and target_elf.runpath is None else None)
    runpath = _split_search_path(target_elf.runpath if target_elf is not None else None)
    env_entries: list[str] = []
    rest: list[str] = []
    for row in meta.get("lookup_paths") or []:
        path = str(row.get("path") or "")
        source = str(row.get("source") or "")
        (env_entries if source.startswith("ld_library_path:") else rest).append(path)
    ordered.extend(rpath)
    if target_elf is None or target_elf.runpath is None:
        ordered.extend(inherited_rpath)
    ordered.extend(env_entries)
    ordered.extend(runpath)
    ordered.extend(rest)
    rank: dict[str, int] = {}
    for path in ordered:
        norm = os.path.normpath("/" + path.strip("/")) if path else ""
        if norm and norm not in rank:
            rank[norm] = len(rank)
    return rank


def _split_search_path(value: str | None) -> list[str]:
    """DT_RPATH / DT_RUNPATH entries: absolute only; `$ORIGIN`-style tokens are
    not expanded, so such an entry is treated as absent."""
    if not value:
        return []
    return [
        entry for entry in str(value).split(":")
        if entry.startswith("/") and "$" not in entry
    ]


def _location_source_name(source: Any) -> str:
    """The import's identity, not its editable external target or display name."""
    name = getattr(source, "raw_name", ...)
    if name is ...:
        name = getattr(source, "name", "")
    return name if isinstance(name, str) else ""


def _plan_locations(
    bv: Any, locations: list[tuple[Any, str | None]], scope: list[_Library],
    direct: dict[str, _Library | None],
    lib_objects: dict[str, Any], target_elf: ElfDynamicInfo | None,
    resolver: _Resolver, plan: _Plan, *, relink: bool,
) -> None:
    import_libraries = target_elf.import_libraries if target_elf is not None else {}
    exports: list[tuple[_Library, dict[str, Any]]] = []
    for lib in scope:
        info = resolver.info(lib)
        exports.append((lib, info.exports if info is not None else {}))

    def keep_binding(name: str | None) -> None:
        # An untouched location may point at a different file than a fresh
        # lookup would select. Never override a planned library-wide rebind.
        if name is not None and name in resolver.previous:
            plan.providers.setdefault(name, resolver.previous[name])

    for loc, current in locations:
        if current is not None and not relink:
            plan.already_linked += 1
            keep_binding(current)
            plan.locations.append(_location_row(loc, current, "already_linked"))
            continue
        target_symbol = getattr(loc, "target_symbol", None)
        source = getattr(loc, "source_symbol", None)
        raw = _location_source_name(source)
        bare = raw
        # Older wrappers expose only a display spelling such as same@V1.
        # Only those need the legacy undecoration, and an exact requirement
        # or export always wins. A native raw name can contain a literal @.
        if ("@" in raw and not hasattr(source, "raw_name") and raw not in import_libraries
                and not any(raw in table for _, table in exports)):
            bare = raw.split("@", 1)[0]
        if not bare:
            keep_binding(current)
            plan.unresolved.append({"symbol": raw, "reason": "location has no symbol name"})
            continue
        chosen: _Library | None = None
        verneed = import_libraries.get(bare)
        if verneed is None and bare in import_libraries:
            keep_binding(current)
            plan.unresolved.append({
                "symbol": bare, "reason": "conflicting or unmapped symbol version requirements"})
            continue
        if verneed is not None and direct.get(verneed) is not None:
            chosen = direct[verneed]
        elif verneed is None and (target_elf is None or target_elf.versions_unread is None):
            for lib, table in exports:
                if bare in table:
                    chosen = lib
                    break
        if chosen is None:
            keep_binding(current)
            reason = (
                plan.library_reasons.get(verneed) or f"library {verneed} not in project"
                if verneed is not None and direct.get(verneed) is None
                else (
                    "symbol version requirements were not read: "
                    + target_elf.versions_unread
                    if target_elf is not None and target_elf.versions_unread is not None
                    else "not exported by any linked library"
                )
            )
            plan.unresolved.append({"symbol": bare, "reason": reason})
            continue
        # A requirement on the source does not establish that the chosen
        # library also exports a different, explicitly edited remote name.
        if target_symbol and target_symbol != bare and not any(
                lib.file_id == chosen.file_id and target_symbol in table for lib, table in exports):
            keep_binding(current)
            plan.unresolved.append({
                "symbol": bare,
                "reason": f"target symbol {target_symbol} not found in exports of {chosen.needed_as}",
            })
            continue
        if chosen.needed_as not in lib_objects:
            lib_obj = _external_library(bv, chosen.needed_as, create=False)
            lib_objects[chosen.needed_as] = lib_obj
            plan.libraries.append(_library_row(chosen.needed_as, chosen))
            backing = chosen.sibling if chosen.sibling is not None else chosen.pf
            plan.providers[chosen.needed_as] = str(backing.id)
            current_backing = getattr(lib_obj, "backing_file", None)
            if not _same_file(current_backing, backing):
                plan.rebinds.append((chosen.needed_as, backing))
                plan.rebind_rows.append(
                    _rebind_row(chosen.needed_as, getattr(current_backing, "id", None)
                                or resolver.previous.get(chosen.needed_as), backing, resolver))
        if current == chosen.needed_as:
            plan.already_linked += 1
            plan.locations.append(_location_row(loc, chosen.needed_as, "already_linked"))
            continue
        plan.assignments.append((loc, chosen.needed_as, target_symbol or bare, not target_symbol))
        action = "linked" if current is None else "relinked"
        if current is None:
            plan.linked += 1
        else:
            plan.relinked += 1
        plan.locations.append(_location_row(loc, chosen.needed_as, action))


def _location_row(loc: Any, library: str | None, action: str) -> dict[str, Any]:
    source = getattr(loc, "source_symbol", None)
    address = getattr(source, "address", None)
    return {
        "symbol": _location_source_name(source),
        "address": int(address) if isinstance(address, int) else None,
        "library": library,
        "action": action,
    }


def _readback(bv: Any, plan: _Plan) -> list[str]:
    """Verify backing IDs, location libraries, and filled or preserved target names."""
    failures: list[str] = []
    for name, backing in plan.rebinds:
        lib = _external_library(bv, name, create=False)
        got = getattr(lib, "backing_file", None)
        if lib is None or not _same_file(got, backing):
            failures.append(
                f"{name}: expected backing file {backing.id}, read back {getattr(got, 'id', None)}")
    observed = {_location_key(loc): loc for loc in _external_locations(bv)} if plan.assignments else {}
    for loc, wanted, symbol, _ in plan.assignments:
        actual = observed.get(_location_key(loc))
        got = _library_name(getattr(actual, "library", None))
        if actual is None or got != wanted:
            failures.append(f"{symbol}: expected library {wanted}, read back {got}")
        if actual is None or getattr(actual, "target_symbol", None) != symbol:
            failures.append(f"{symbol}: target symbol did not read back as {symbol}")
    return failures


def _location_key(loc: Any) -> Any:
    source = getattr(loc, "source_symbol", None)
    address = getattr(source, "address", None)
    name = _location_source_name(source)
    if address is None and not name:
        return id(loc)
    return (address, name)


def _external_locations(bv: Any) -> Iterable[Any]:
    getter = getattr(bv, "get_external_locations", None)
    return (getter() or ()) if callable(getter) else ()


def _external_library(bv: Any, name: str, *, create: bool) -> Any:
    """BN's library object for *name*: the one the loader created, else a new
    one when *create* (never `add_external_library` for an existing name)."""
    getter = getattr(bv, "get_external_library", None)
    lib = getter(name) if callable(getter) else None
    if lib is None and create:
        adder = getattr(bv, "add_external_library", None)
        if callable(adder):
            lib = adder(name)
    return lib


def _library_row(name: str, entry: _Library | None, reason: str | None = None) -> dict[str, Any]:
    if entry is None:
        row = {"name": name, "resolved": False, "project_file_id": None,
               "project_path": None, "backing": None}
        if reason:
            row["reason"] = reason
        return row
    return {
        "name": name,
        "resolved": True,
        "project_file_id": entry.file_id,
        "project_path": entry.project_path,
        "backing": "database" if entry.sibling is not None else "raw",
    }


def _library_name(lib: Any) -> str | None:
    if lib is None:
        return None
    return str(getattr(lib, "name", lib))


def _same_file(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    return str(getattr(a, "id", a)) == str(getattr(b, "id", b))


def _view_type_name(bv: Any) -> str:
    try:
        value = getattr(bv, "view_type", None)
        return str(getattr(value, "name", value) or "")
    except Exception:  # noqa: BLE001
        return ""


def _view_libraries(bv: Any) -> list[str]:
    """`bv.libraries` in BN's order (one per DT_NEEDED), deduplicated."""
    try:
        raw = list(getattr(bv, "libraries", None) or [])
    except Exception:  # noqa: BLE001
        return []
    out: list[str] = []
    for item in raw:
        name = str(getattr(item, "name", item))
        if name and name not in out:
            out.append(name)
    return out


def _target_elf_info(bv: Any) -> ElfDynamicInfo | None:
    """The target's own dynamic-section facts: from the original file when it
    is still on disk (the project blob, or the file a database was built from),
    else from the raw parent view's bytes."""
    file = getattr(bv, "file", None)
    for attr in ("original_filename", "filename"):
        path = str(getattr(file, attr, "") or "")
        if path and Path(path).is_file():
            info = parse_elf_file(path)
            if info is not None:
                return info
    raw = getattr(bv, "parent_view", None)
    read = getattr(raw, "read", None)
    if not callable(read):
        return None
    try:
        base = int(getattr(raw, "start", 0) or 0)
        length = getattr(raw, "length", None)
        if length is None:
            return None
        return parse_elf_dynamic(lambda offset, size: read(base + offset, size), int(length))
    except Exception:  # noqa: BLE001 - an unreadable header matches any library
        return None
