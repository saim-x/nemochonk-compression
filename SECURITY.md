# Security policy

## Running the model

Both [Windows](start.ps1) and [Linux](scripts/serve_12gb.sh) launchers bind the server to `127.0.0.1`. Keep the unauthenticated endpoint local. Use a dedicated directory that only you can modify. Run one installer at a time in that directory.

These weights inherit refusal-behavior edits from the upstream model. Review generated code and tool arguments before use. The evaluation scripts compare labels, parsed JSON arguments and Python literals. They do not execute model-generated code or call the mock services.

## What the launchers verify

Use a trusted checkout. The checksums and verification code come from the same repository.

- With `--manifest SHA256SUMS`, [fetch.py](scripts/fetch.py) checks existing files locally. A mismatched local model stops the launch and remains available for inspection. Interrupted downloads can resume. A completed file with an incorrect digest is discarded before installation.
- [start.ps1](start.ps1) checks the hashes of downloaded archives and the installed runtime executables and DLLs, including the CUDA libraries. It rejects unexpected `ggml-*.dll` backends in the runtime directory.
- [upgrade.py](scripts/upgrade.py) checks the base and patch against the [manifest](SHA256SUMS), validates copy ranges and lengths, and verifies the output digest before renaming the temporary file. Subsequent launches verify the reconstructed model offline.
- [serve_12gb.sh](scripts/serve_12gb.sh) verifies the model and relies on the user-supplied Linux server binary. For a custom build, supply a trusted `MANIFEST=/path/to/SHA256SUMS`. The `ALLOW_UNVERIFIED=1` option permits an unlisted model or missing manifest. A listed file with a mismatched digest still fails.
- The lower-level [Windows server wrapper](scripts/run_3060.ps1) and [evaluation harness](scripts/evaluate.py) accept local paths directly. Use verified files when invoking them.

## Reporting a vulnerability

Report privately through [GitHub Security Advisories](https://github.com/saim-x/nemochonk-compression/security/advisories/new) when available, or contact the maintainer privately through [their GitHub profile](https://github.com/saim-x). Include the commit, affected files, reproduction steps and observed impact. Omit tokens, signed download links, personal paths and private prompts. Keep sensitive details out of public issues.
