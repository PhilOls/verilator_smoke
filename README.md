wsl:
Increase mem for wsl

@"
[wsl2]
memory=12GB
swap=4GB
"@ | Set-Content -Path "$env:USERPROFILE\.wslconfig" -Encoding utf8


Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv init --no-package
uv add langchain langchain-ollama python-dotenv black isort

sudo apt-get install zstd
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma3:270m
ollama serve gemma3:270m

Langsmith tracing: smith.langchain.com + create an API key
Configure langsmith tracing in .env + verify correct endpoint URL if needed

LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_...........
LANGSMITH_PROJECT=verilator_smoke
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com

