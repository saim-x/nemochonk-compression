# Security Policy

## Scope & Safe Local Serving

- **Loopback-only binding:** Both Windows ([start.ps1](start.ps1), [scripts/run_3060.ps1](scripts/run_3060.ps1)) and Linux ([scripts/run_3060_12gb.sh](scripts/run_3060_12gb.sh)) launchers bind `llama-server` strictly to `127.0.0.1`. Do not expose unauthenticated local inference endpoints directly to untrusted networks.
- **Cryptographic artifact verification:** Every downloaded GGUF weight file, byte-exact `.ncd` upgrade patch, pinned `llama.cpp` runtime ZIP, and CUDA 12.4 DLL archive is verified against SHA-256 digests in [SHA256SUMS](SHA256SUMS) and [start.ps1](start.ps1) before loading or execution.
- **Zero code or tool execution in evaluation harnesses:** All benchmark scripts ([scripts/evaluate.py](scripts/evaluate.py), [scripts/capabilities.py](scripts/capabilities.py), [scripts/arc_eval.py](scripts/arc_eval.py), [scripts/breadth.py](scripts/breadth.py)) grade model outputs purely via static AST literal parsing (`ast.literal_eval`) and JSON schema comparison. Neither generated Python code nor mock tool calls are ever executed.
- **Upstream uncensored model disclosure:** The derived weights inherit upstream refusal-behavior edits from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`. Always review generated code, shell commands, and structured tool arguments before executing them in any environment.

## Reporting a Vulnerability

If you discover a security issue in the compression pipeline, delta-patch parser (`scripts/upgrade.py`), launcher scripts, or release binaries:

1. Do **not** open a public issue with exploit details.
2. Report privately via [GitHub Security Advisories](https://github.com/saim-x/nemochonk-compression/security/advisories/new) on `saim-x/nemochonk-compression`.
3. Include affected commit SHA, reproduction steps, and expected impact. We will acknowledge reports within 72 hours.
