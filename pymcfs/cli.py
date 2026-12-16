"""Command-line interface: ``pymcfs skeletonize`` and ``pymcfs check``.

Deliberately small: it exposes the common :func:`pymcfs.skeletonize` options.
Everything else is available from Python.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Sequence

import trimesh as tm

from . import __version__

#: Output formats by file extension.
_FORMATS = {".cg": "cg", ".txt": "polylines", ".polylines": "polylines"}


class _ReadError(Exception):
    """The file could not be read as a mesh at all (missing, empty, unparsable)."""


def _read_mesh(path: Path) -> tm.Trimesh:
    """Read ``path`` as one triangle mesh, or raise :class:`_ReadError`."""
    from .mesh import MeshManager

    if not path.is_file():
        raise _ReadError("file not found")
    try:
        # process=False keeps the on-disk connectivity (see MeshManager.load_mesh).
        return MeshManager().load_mesh(str(path), validate_mcfs=False)
    except (OSError, ValueError) as exc:
        msg = str(exc)
        prefix = f"Failed to load mesh from {path}: "
        raise _ReadError(msg[len(prefix):] if msg.startswith(prefix) else msg) from exc


def _load_mesh(path: Path, *, repair: bool) -> tm.Trimesh:
    """Read ``path``, then optionally repair it."""
    mesh = _read_mesh(path)
    if repair:
        from .validate import load_and_repair

        return load_and_repair(mesh)
    return mesh


def _describe(exc: BaseException) -> str:
    """One-line description of a per-file failure."""
    if isinstance(exc, (OSError, ValueError, TypeError)):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _output_path(src: Path, args: argparse.Namespace) -> Path:
    if args.output is not None:
        return Path(args.output)
    ext = ".cg" if args.format == "cg" else ".txt"
    out_dir = Path(args.output_dir) if args.output_dir else src.parent
    return out_dir / f"{src.stem}_skeleton{ext}"


def _resolve_format(args: argparse.Namespace) -> str:
    if args.format is not None:
        return args.format
    if args.output is not None:
        fmt = _FORMATS.get(Path(args.output).suffix.lower())
        if fmt is None:
            raise SystemExit(
                f"pymcfs: cannot tell the output format from {args.output!r}; "
                "use a .cg or .txt extension, or pass --format"
            )
        return fmt
    return "cg"


def _cmd_skeletonize(args: argparse.Namespace) -> int:
    from . import skeleton

    inputs = [Path(p) for p in args.inputs]
    if args.output is not None and len(inputs) > 1:
        raise SystemExit("pymcfs: -o/--output takes one input file; use --output-dir for several")
    args.format = _resolve_format(args)
    if args.output_dir:
        try:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SystemExit(f"pymcfs: cannot create output directory {args.output_dir}: {exc}")

    timeout = args.timeout if args.timeout and args.timeout > 0 else None
    failures = 0
    for src in inputs:
        out = _output_path(src, args)
        t0 = time.monotonic()
        try:
            mesh = _load_mesh(src, repair=args.repair)
        except _ReadError as exc:
            failures += 1
            print(f"{src}: cannot read: {exc}", file=sys.stderr)
            continue
        except Exception as exc:  # noqa: BLE001 - report it and go on to the next file
            failures += 1
            print(f"{src}: failed: {_describe(exc)}", file=sys.stderr)
            continue
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                skel = skeleton.skeletonize(
                    mesh,
                    profile=args.profile,
                    branching=args.branching,
                    max_iterations=args.max_iterations,
                    timeout_seconds=timeout,
                    resample=args.resample,
                    keep_largest_component=args.largest_only or None,
                    verbose=args.verbose,
                )
        except Exception as exc:  # noqa: BLE001 - report it and go on to the next file
            failures += 1
            print(f"{src}: failed: {_describe(exc)}", file=sys.stderr)
            continue

        for w in caught:
            if issubclass(w.category, (RuntimeWarning, UserWarning)):
                print(f"{src}: warning: {w.message}", file=sys.stderr)

        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            if args.format == "cg":
                skel.write_cg(str(out))
            else:
                skel.write_polylines(str(out))
        except OSError as exc:
            failures += 1
            print(f"{src}: failed: cannot write {out}: {exc}", file=sys.stderr)
            continue
        if not args.quiet:
            if skel.stop_reason == "converged_with_fallback":
                status = "converged with a fallback (see warnings above)"
            elif skel.converged:
                status = "converged"
            else:
                status = f"stopped early ({skel.stop_reason})"
            if skel.notes:
                status += f", with {len(skel.notes)} problem(s) noted above"
            print(
                f"{src} -> {out}: {len(skel.nodes)} nodes, {len(skel.edges)} edges, "
                f"{status}, {time.monotonic() - t0:.1f} s"
            )
    if failures and len(inputs) > 1:
        print(f"{failures} of {len(inputs)} files failed", file=sys.stderr)
    return 1 if failures else 0


def _cmd_check(args: argparse.Namespace) -> int:
    from .validate import validate_mcfs_mesh

    bad = 0
    shape_problems = 0
    for p in args.inputs:
        src = Path(p)
        try:
            mesh = _read_mesh(src)
        except _ReadError as exc:
            bad += 1
            print(f"{src}: cannot read: {exc}", file=sys.stderr)
            continue
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                validate_mcfs_mesh(mesh)
        except ValueError as exc:
            bad += 1
            shape_problems += 1
            print(f"{src}: not usable: {exc}", file=sys.stderr)
            continue
        except Exception as exc:  # noqa: BLE001 - report it and go on to the next file
            bad += 1
            print(f"{src}: failed: {_describe(exc)}", file=sys.stderr)
            continue
        notes = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        summary = f"{len(mesh.vertices)} vertices, {len(mesh.faces)} faces"
        if notes:
            print(f"{src}: usable with warnings ({summary})")
            for n in notes:
                print(f"{src}: warning: {n}", file=sys.stderr)
        else:
            print(f"{src}: OK ({summary})")
    if shape_problems:
        print(
            "Meshes must be closed (watertight) and in one piece. "
            "`pymcfs skeletonize --repair` tries common fixes first.",
            file=sys.stderr,
        )
    return 1 if bad else 0


def build_parser() -> argparse.ArgumentParser:
    """Return the ``pymcfs`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="pymcfs",
        description="Curve skeletons of closed triangle meshes by mean-curvature flow.",
    )
    parser.add_argument("--version", action="version", version=f"pymcfs {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sk = sub.add_parser(
        "skeletonize",
        help="extract a curve skeleton from one or more mesh files",
        description=(
            "Extract a curve skeleton from each mesh file (any format trimesh "
            "reads: .obj, .off, .ply, .stl, .glb, ...). By default each result "
            "is written next to its input as NAME_skeleton.cg."
        ),
    )
    sk.add_argument("inputs", nargs="+", metavar="MESH", help="input mesh file(s)")
    out = sk.add_mutually_exclusive_group()
    out.add_argument("-o", "--output", help="output file (one input only); .cg or .txt")
    out.add_argument("--output-dir", help="directory for outputs (NAME_skeleton.cg)")
    sk.add_argument(
        "--format",
        choices=["cg", "polylines"],
        help="cg: Starlab curve graph (default); polylines: one line per branch, "
        "'N x y z x y z ...'",
    )
    sk.add_argument(
        "--profile",
        choices=["robust", "starlab", "auto"],
        help="weight preset (default robust; auto proposes weights from the mesh)",
    )
    sk.add_argument(
        "--branching",
        choices=["sparse", "balanced", "dense"],
        help="with --profile auto: how much branching to aim for (default sparse)",
    )
    sk.add_argument(
        "--resample",
        choices=["uniform", "compress"],
        help="uniform: evenly spaced nodes; compress: keep only junctions and ends",
    )
    sk.add_argument("--largest-only", action="store_true", help="keep only the largest piece")
    sk.add_argument(
        "--max-iterations",
        type=_positive_int,
        help="contraction rounds, at least 1 (default 500)",
    )
    sk.add_argument(
        "--timeout", type=float, help="seconds per mesh before stopping (default: no limit)"
    )
    sk.add_argument(
        "--repair", action="store_true", help="try to fix holes and other defects first"
    )
    talk = sk.add_mutually_exclusive_group()
    talk.add_argument("-v", "--verbose", action="store_true", help="show progress")
    talk.add_argument("-q", "--quiet", action="store_true", help="only print problems")
    sk.set_defaults(func=_cmd_skeletonize)

    ck = sub.add_parser(
        "check",
        help="check whether mesh files are usable as input",
        description="Report whether each mesh is closed, in one piece and finely enough sampled.",
    )
    ck.add_argument("inputs", nargs="+", metavar="MESH", help="mesh file(s) to check")
    ck.set_defaults(func=_cmd_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``pymcfs`` command; returns the process exit code."""
    args = build_parser().parse_args(argv)
    if getattr(args, "verbose", False):
        import logging

        logging.basicConfig(level=logging.INFO, format="%(message)s")
    return int(args.func(args))


if __name__ == "__main__":  # python -m pymcfs.cli
    raise SystemExit(main())
