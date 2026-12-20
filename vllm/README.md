# livectl-vllm

The vLLM adapter of [livectl](../README.md). Installs two entry points: `vllm.general_plugins` (loaded in every
vLLM process) and `vllm.endpoint_plugins` (adds `/livectl/*`; start the server with `VLLM_PLUGINS=livectl`).
Everything it wraps in vLLM is in `livectl_vllm/patches.py`; the supported versions and symbols are in
`livectl_vllm/compat.py` and `../compat.md`.
