# Documentation

These files tell you how to run the code and where things are in the codebase. Design decisions, measurements and analysis are in [`../report/`](../report/README.md).

| File | Content |
| --- | --- |
| [architecture.md](architecture.md) | Code layout, the client/server protocol, matrix-vector packing |
| [gpu.md](gpu.md) | GPU backends (`gpu`, `gpu-desilo`) and output compaction (`--compact`) |
| [split.md](split.md) | Split policies (`--split`) and QKV fusion (`--fuse-qkv`) |
| [verification.md](verification.md) | Verification suite (`scripts/verify.py`, `verify/`) |
| [experiments.md](experiments.md) | Stand-alone CKKS experiments (`experiments/`) |
| [scripts.md](scripts.md) | Every script in `scripts/` and the files it writes |

Run all commands from the repository root.
