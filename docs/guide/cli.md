# Command line

Installing pymcfs also installs a `pymcfs` command, so you can skeletonize mesh
files without writing Python. (`python -m pymcfs` does the same thing.)

## Skeletonize

```bash
pymcfs skeletonize cell.obj                 # writes cell_skeleton.cg next to cell.obj
pymcfs skeletonize cell.obj -o cell.txt     # polylines text instead (from the extension)
pymcfs skeletonize meshes/*.obj --output-dir skeletons/
pymcfs skeletonize cell.obj --profile auto --resample compress
```

Any format trimesh reads works as input (`.obj`, `.off`, `.ply`, `.stl`, `.glb`,
...). A file with several parts is merged into one mesh. STL files, which don't
store shared corners, are reconnected on loading (see
[STL and other triangle soups](meshes.md#stl-and-other-triangle-soups)).
An inside-out mesh is flipped, with a warning.

| Option | Meaning |
|--------|---------|
| `-o FILE` | Output file, for one input. `.cg` writes a Starlab curve graph, `.txt` writes polylines. |
| `--output-dir DIR` | Folder for the outputs, named `NAME_skeleton.cg`. |
| `--format {cg,polylines}` | Output format, when the file name doesn't say. |
| `--profile {robust,starlab,auto}` | Weight preset (see [Profiles](profiles.md)). |
| `--branching {sparse,balanced,dense}` | With `--profile auto`: how much branching to aim for. |
| `--resample {uniform,compress}` | Evenly spaced nodes, or only junctions and ends. |
| `--largest-only` | Keep only the largest piece of the skeleton. |
| `--max-iterations N` | Contraction rounds before stopping (at least 1). |
| `--timeout SECONDS` | Time limit per mesh (default: none). |
| `--repair` | Try to fix holes and other defects first ([`load_and_repair`](meshes.md)). |
| `-v` / `-q` | Show progress / only print problems. |

For each mesh it prints the output path, node and edge counts, whether the run
converged, and the time taken. Warnings (for example a run that stopped on its
time limit, or a very coarse mesh) are printed too. A mesh that fails, for
whatever reason (a file that is missing, empty or not a mesh, a mesh that is
not closed, an error during the run, or an output file that cannot be
written), is reported and the rest are still processed; the command then exits
with code 1.

Results go to standard output; warnings and failures go to standard error, in
both `skeletonize` and `check`.

The command covers the common options only. Everything else (refine settings,
parameter search, `McfsParams`) is available from Python through
[`skeletonize`](../api/skeleton.md).

## Check meshes

```bash
pymcfs check meshes/*.obj
```

Reports, for each file, whether it is usable as input: readable, closed
(watertight), in one piece, facing outward and finely enough sampled. Exits
with code 1 if any mesh is not usable.
