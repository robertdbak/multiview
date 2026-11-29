# Workspace Root Launcher (`/home/robert/final`)
# Delegates directly to `code/packages/justfile` so every workbench, server, Marimo hub, and test runs from the repo root.

set dotenv-load := false

# List all available workbenches, Marimo notebooks, servers & tests
default:
    @just -f code/packages/justfile -d code/packages --list

# Launch central Marimo hub with all 7 interactive notebooks (:2718), or one by name (`just marimo audiobook`)
marimo name="all" port="" host="127.0.0.1":
    just -f code/packages/justfile -d code/packages marimo "{{name}}" "{{port}}" "{{host}}"

# List all 7 interactive Marimo notebooks
marimo-list:
    @just -f code/packages/justfile -d code/packages marimo-list

# Launch Observer Lab Scientific Workbench (:8770)
observer port="8770" host="127.0.0.1":
    just -f code/packages/justfile -d code/packages observer "{{port}}" "{{host}}"

# Launch LLM Cartography 7-tab Workbench (:8787)
cartography port="8787" host="127.0.0.1":
    just -f code/packages/justfile -d code/packages cartography "{{port}}" "{{host}}"

# Launch Neural Audiobook Director Marimo notebook (:2723)
audiobook-marimo port="2723" host="127.0.0.1":
    just -f code/packages/justfile -d code/packages audiobook-marimo "{{port}}" "{{host}}"

# Launch StateDrive interactive Marimo shared-manifold image demo (:2718)
statedrive-ui port="2718" host="127.0.0.1":
    just -f code/packages/justfile -d code/packages statedrive-ui "{{port}}" "{{host}}"

# Run StateDrive core examples (01..03)
statedrive:
    just -f code/packages/justfile -d code/packages statedrive

# Launch Multi-Observer LLM OpenAI `/v1` Server + Chat UI (`Qwen3-0.6B` + `Qwen3.5-9B` by default, random free port)
observer-llm model="Qwen/Qwen3-0.6B,Qwen/Qwen3.5-9B" port="0" host="127.0.0.1" *flags="":
    just -f code/packages/justfile -d code/packages observer-llm "{{model}}" "{{port}}" "{{host}}" {{flags}}

# Onboard & calibrate a HuggingFace CausalLM for `observer-llm`
observer-llm-onboard model="Qwen/Qwen3-0.6B" *flags="":
    just -f code/packages/justfile -d code/packages observer-llm-onboard "{{model}}" {{flags}}

# Run all unit tests across the 6 active Python packages
test-all:
    just -f code/packages/justfile -d code/packages test-all

# Verify all 7 Marimo notebooks pass `marimo check` and execute cleanly
test-marimo:
    just -f code/packages/justfile -d code/packages test-marimo
