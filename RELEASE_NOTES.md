# v0.0.29-fast-test1

Experimental reversible manager switching, based on the quiet v0.0.29-rc1 release candidate. Opt in once, restart, then switch at next normal Generate with a full model unload/reload and guarded hook restoration. Native AIMDO context is intentionally retained until process exit. This is not a stable release. No changes to the NF4 compute path or paging algorithms. GPU handoff validation pending.
