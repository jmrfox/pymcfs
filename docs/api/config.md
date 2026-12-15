# Settings

!!! warning "Experimental"
    The settings objects (and `skeletonize(settings=..., params=...)`) are experimental: they may change in any release before 1.0.
    Import from `pymcfs.experimental`.

Frozen dataclasses for contraction and the post-conversion refine phase.
Pass a `SkeletonizeSettings` (or nested pieces) to `skeletonize` /
`contract_mesh` / `search_mcfs_params`, or override individual fields with
keyword arguments.

::: pymcfs.config.SkeletonizeSettings

::: pymcfs.config.ContractionSettings

::: pymcfs.config.RefineSettings
