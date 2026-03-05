# CLAUDE.md — Qwen-Agent Codebase Guide

This file provides AI assistants with the information needed to work effectively in this repository.

---

## What Is This Repository?

**Qwen-Agent** is an open-source Python framework by Alibaba's Qwen team for building LLM-powered applications. It powers [Qwen Chat](https://chat.qwen.ai/) and provides:

- Tool use / function calling
- Multi-step planning and reasoning
- Retrieval-Augmented Generation (RAG)
- Multi-agent / group chat orchestration
- Gradio-based GUI

Current version: **0.0.34**

---

## Repository Layout

```
Qwen-Agent/
├── qwen_agent/         # Core framework (main package)
│   ├── agent.py        # Base Agent ABC
│   ├── agents/         # 16+ agent implementations
│   ├── llm/            # LLM backends and schema
│   ├── tools/          # Built-in tools (17+)
│   ├── memory/         # RAG / file management
│   ├── gui/            # Gradio 5 web UI
│   └── utils/          # Tokenization, formatting helpers
├── qwen_server/        # HTTP server layer (assistant, database, workstation)
├── browser_qwen/       # Browser extension (Manifest v3)
├── examples/           # Runnable demos (Python + Jupyter)
├── tests/              # Test suite
├── benchmark/          # DeepPlanning evaluation benchmark
├── qwen-agent-docs/    # Hugo/Next.js documentation website
├── setup.py            # Package metadata and optional extras
├── run_server.py       # Server entry point
└── README.md
```

---

## Installation

```bash
# Minimal
pip install -U qwen-agent

# With all optional features
pip install -U "qwen-agent[gui,rag,code_interpreter,mcp]"

# Development (editable from source)
pip install -e "./"
pip install -e "./"[gui,rag,code_interpreter,mcp]"
```

**Optional extras:**
| Extra | Installs |
|---|---|
| `gui` | Gradio 5.23.1+ for web UI |
| `rag` | Vector search, BM25, document parsing |
| `code_interpreter` | Docker-based sandboxed Python executor |
| `mcp` | Model Context Protocol support |
| `python_executor` | Non-sandboxed math solver (Qwen2.5-Math only) |

---

## Environment Variables

| Variable | Purpose |
|---|---|
| `DASHSCOPE_API_KEY` | Alibaba DashScope API key |
| `OPENAI_API_KEY` | OpenAI-compatible API key |
| `DEFAULT_MAX_INPUT_TOKENS` | Override default 58,000-token input limit |
| `MAX_LLM_CALL_PER_RUN` | Override default 20-call safety limit per run |
| `DEFAULT_WORKSPACE` | Override default `workspace/` output directory |

Settings are defined in `qwen_agent/settings.py`.

---

## Core Abstractions

### Agent (`qwen_agent/agent.py`)

All agents extend the abstract `Agent` class:

```python
class Agent(ABC):
    def run(self, messages, **kwargs) -> Iterator[List[Message]]: ...
    def _run(self, messages, lang='en', **kwargs) -> Iterator[List[Message]]: ...  # implement this
```

Key constructor parameters:
- `llm`: dict config or `BaseChatModel` instance
- `function_list`: list of tool names or `BaseTool` instances
- `system_message`: system prompt string
- `files`: list of file paths/URLs for RAG

### Agent Class Hierarchy

```
Agent (ABC)
├── BasicAgent
├── FnCallAgent                    ← tool-calling loop (max 20 LLM calls)
│   ├── Assistant                  ← FnCallAgent + RAG via Memory
│   ├── ReActChat                  ← Action/Observation/Thought loop
│   └── TIRMathAgent               ← Tool-Integrated Reasoning (math)
├── ArticleAgent
├── WriteFromScratch
├── VirtualMemoryAgent
├── DialogueSimulator
├── DialogueRetrievalAgent
└── Router                         ← dispatches to specialized sub-agents

GroupChat                          ← multi-agent orchestration
```

### LLM Backends (`qwen_agent/llm/`)

```
BaseChatModel (ABC)
├── QwenChatAtDS           ← DashScope (Alibaba cloud)
├── TextChatAtOAI          ← OpenAI-compatible API (vLLM, LM Studio, etc.)
├── TextChatAtAzure        ← Azure OpenAI
├── QwenVLChatAtDS         ← Vision-language via DashScope
├── Transformers           ← Local Hugging Face models
└── OpenVINO               ← Local OpenVINO models
```

Model type is auto-detected from the `model` name or explicitly set via `model_type`.

### Tools (`qwen_agent/tools/`)

```
BaseTool (ABC)
├── CodeInterpreter        ← Docker-sandboxed Python
├── Retrieval              ← RAG over uploaded files
├── DocParser / SimpleDocParser
├── WebSearch, WebExtractor
├── ImageGen, ImageSearch, ImageZoomInToolQwen3VL
├── PythonExecutor         ← Non-sandboxed (math only)
├── Storage
└── ...
```

Register custom tools with the `@register_tool` decorator.

---

## Key Patterns

### Building an Agent

```python
from qwen_agent.agents import Assistant

llm_cfg = {
    'model': 'qwen3-235b-a22b',
    'model_type': 'qwen_dashscope',   # optional if name is unambiguous
    'generate_cfg': {
        'top_p': 0.8,
        'max_input_tokens': 58000,
    }
}

bot = Assistant(
    llm=llm_cfg,
    system_message='You are a helpful assistant.',
    function_list=['code_interpreter', 'web_search'],
    files=['report.pdf'],   # pre-loaded RAG docs
)

for responses in bot.run([{'role': 'user', 'content': 'Summarize the report.'}]):
    print(responses)
```

### Custom Tool

```python
from qwen_agent.tools import BaseTool, register_tool

@register_tool('my_tool')
class MyTool(BaseTool):
    description = 'What this tool does.'
    parameters = [{
        'name': 'query',
        'type': 'string',
        'description': 'Input query',
        'required': True,
    }]

    def call(self, params: str, **kwargs) -> str:
        import json5
        args = json5.loads(params)
        return f"Result for: {args['query']}"
```

### Multi-Agent Group Chat

```python
from qwen_agent.agents import Assistant, GroupChat

agent1 = Assistant(llm=llm_cfg, name='Planner', description='Plans tasks')
agent2 = Assistant(llm=llm_cfg, name='Coder', description='Writes code')

group = GroupChat(
    agents=[agent1, agent2],
    llm=llm_cfg,           # manager LLM for routing
)
```

### Using the GUI

```python
from qwen_agent.gui import WebUI
WebUI(bot).run()
```

### OpenAI-Compatible API (e.g., vLLM)

```python
llm_cfg = {
    'model': 'Qwen/Qwen3-8B',
    'model_server': 'http://localhost:8000/v1',
    'api_key': 'EMPTY',
    'model_type': 'oai',
}
```

### Native API Tool Parsing (vLLM built-in)

```python
llm_cfg = {
    ...
    'generate_cfg': {'use_raw_api': True},  # skip Qwen's template parsing
}
```

### MCP Integration

```python
mcp_cfg = {
    'mcpServers': {
        'time': {'command': 'uvx', 'args': ['mcp-server-time']},
        'fetch': {'command': 'uvx', 'args': ['mcp-server-fetch']},
    }
}
bot = Assistant(llm=llm_cfg, mcp_servers=mcp_cfg)
```

---

## Message Schema (`qwen_agent/llm/schema.py`)

Messages follow the OpenAI chat format, extended with Qwen-specific fields:

```python
# Role constants
SYSTEM = 'system'
USER = 'user'
ASSISTANT = 'assistant'
FUNCTION = 'function'   # tool result role

# Message structure (Pydantic model)
class Message:
    role: str
    content: str | List[ContentItem]   # multimodal
    name: str | None                   # for FUNCTION role
    function_call: FunctionCall | None # LLM-generated tool call
    reasoning_content: str | None      # for reasoning models (QwQ, etc.)
```

Multimodal `ContentItem` types: `text`, `image`, `audio`, `video`, `file`.

---

## Function Calling Templates

Two templates are available in `qwen_agent/llm/fncall_prompts/`:

| Template | Use case |
|---|---|
| `nous_fncall_prompt` | **Default.** Qwen2.5 series + QwQ-32B |
| `qwen_fncall_prompt` | Legacy Qwen1/Qwen2 models |

The template is selected automatically based on model. To force a specific template, pass `fncall_prompt_type` in `generate_cfg`.

---

## Testing

```bash
# Run all tests
pytest tests/

# Run a specific test module
pytest tests/agents/test_assistant.py

# Run with verbose output
pytest -v tests/
```

Test structure mirrors the package:
```
tests/
├── agents/    ← test_react_chat.py, test_assistant.py, test_doc_qa.py, ...
├── llm/       ← test_dashscope.py, test_oai.py, test_fncall.py, ...
├── tools/     ← test_doc_search.py, test_vector_search.py, ...
├── examples/  ← integration-style example tests
└── qwen_server/
```

Most tests require a live API key. Set `DASHSCOPE_API_KEY` before running.

---

## Code Style

This project uses pre-commit hooks defined in `.pre-commit-config.yaml`:

```bash
# Install hooks
pip install pre-commit
pre-commit install

# Run manually
pre-commit run --all-files
```

Formatters / linters:
- **yapf** — Python formatting
- **isort** — import sorting
- **flake8** — linting

---

## Settings Reference (`qwen_agent/settings.py`)

| Setting | Default | Description |
|---|---|---|
| `DEFAULT_MAX_INPUT_TOKENS` | 58000 | Max tokens sent to LLM per call |
| `MAX_LLM_CALL_PER_RUN` | 20 | Safety cap on LLM calls per `run()` |
| `DEFAULT_WORKSPACE` | `'workspace'` | Directory for tool output files |
| `DEFAULT_MAX_REF_TOKEN` | 4000 | Max tokens for RAG references |
| `DEFAULT_PARSER_PAGE_SIZE` | 500 | Chunk size for document parsing |
| `DEFAULT_RAG_KEYGEN_STRATEGY` | `'SplitQueryThenCombineSearchResults'` | RAG keyword strategy |

---

## Examples

Located in `examples/`. Run directly with Python:

```bash
python examples/assistant_qwen3.py        # Qwen3 + MCP
python examples/assistant_qwq.py          # QwQ-32B parallel tool calls
python examples/assistant_rag.py          # RAG over documents
python examples/function_calling.py       # Basic function calling
python examples/group_chat_demo.py        # Multi-agent group chat
```

Jupyter notebooks:
- `cookbook_think_with_images.ipynb` — Qwen3-VL image reasoning
- `cookbook_database_manipulation.ipynb` — Database via MCP
- `cookbook_mind_map.ipynb` — Mind map generation

---

## Server Components

`qwen_server/` exposes agents over HTTP:

```bash
python run_server.py
```

Components:
- `assistant_server.py` — Agent HTTP API
- `database_server.py` — Persistence layer
- `workstation_server.py` — Full application server

---

## CI/CD

`.github/workflows/deploy-docs.yml` — On push to `main`, builds and deploys the documentation website (Next.js) to GitHub Pages using Node.js 18.

---

## Common Pitfalls

1. **Max LLM calls exceeded** — `MAX_LLM_CALL_PER_RUN` defaults to 20. Increase via env var or `settings.py` for long-running agents.
2. **Input token truncation** — Content is silently truncated at `DEFAULT_MAX_INPUT_TOKENS`. Adjust per model capacity.
3. **Code Interpreter requires Docker** — The `code_interpreter` tool will fail without a running Docker daemon.
4. **`python_executor` is not sandboxed** — Only use for local testing, not production.
5. **GUI requires Python 3.10+** — Gradio 5 dropped support for older Python versions.
6. **`reasoning_content` field** — Reasoning models (QwQ, Qwen3 in thinking mode) return thoughts in `reasoning_content`, not `content`. The framework handles this automatically but custom code should be aware.
