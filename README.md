

Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv init --no-package
uv add langchain langchain-ollama python-dotenv black isort

sudo apt-get install zstd
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma3:270m
ollama serve gemma3:270m


