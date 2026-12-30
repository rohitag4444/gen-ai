# LangChain Core Components: Models (Complete Guide in Hinglish)

LLMs (Large Language Models) aise powerful AI tools hain jo humans ki tarah text ko samajh aur generate kar sakte hain. Ye content likhne, translate karne, summarize karne, aur questions answer karne mein expert hote hain—bina har task ke liye alag training ke.

Text generation ke alawa, modern models ye advanced features bhi support karte hain:
- **Tool Calling:** External tools (database queries, API calls, web search) ko call karna aur unke results ko apne answer mein use karna.
- **Structured Output:** Model ke response ko ek fixed format/schema (JSON, Pydantic, TypedDict) mein lock karna.
- **Multimodality:** Text ke alawa images, audio, aur video ko process aur generate karna.
- **Reasoning:** Complex problems ko solve karne ke liye multi-step thinking karna.

> **Core Concept:** Models kisi bhi **Agent ka Reasoning Engine (Dimag)** hote hain. Yahi decide karte hain ki kaunsa tool call karna hai, result ko kaise samajhna hai, aur final answer kab dena hai.

---

## Architecture Overview (Flowchart)

LangChain ek **standard model interface** deta hai, jisse aap bina apna code rewrite kiye alag-alag providers (OpenAI, Anthropic, Gemini, Ollama) ke beech easily switch kar sakte hain.

```mermaid
flowchart TD
    A[User Application / Query] --> B{Usage Mode}
    B -->|Direct Call| C[Standalone Model]
    B -->|Loop / Autonomy| D[LangChain Agent]
    
    C --> E[init_chat_model Interface]
    D --> E
    
    E --> F[OpenAI]
    E --> G[Anthropic Claude]
    E --> H[Google Gemini]
    E --> I[AWS Bedrock / Azure]
    E --> J[Ollama / Local Models]
    
    E -.->|Tracing & Debugging| K[LangSmith Observability]
```

> **Pro Tip (LangSmith):** LangSmith har model call ko trace karta hai taaki aap providers compare kar sakein, tool routing inspect kar sakein, aur failures debug kar sakein. Production ke liye **LangSmith Engine** setup karna recommended hai jo issues detect karke fixes suggest karta hai.

---

## Table of Contents
1. [Basic Usage & Initialization](#1-basic-usage--initialization)
2. [Parameters & Connection Resilience](#2-parameters--connection-resilience)
3. [Invocation Methods (Invoke, Stream, Batch)](#3-invocation-methods)
4. [Tool Calling (Function Calling)](#4-tool-calling-function-calling)
5. [Structured Output & Refusal Handling](#5-structured-output--refusal-handling)
6. [Advanced Topics](#6-advanced-topics)
   - [Model Profiles](#model-profiles)
   - [Multimodal](#multimodal)
   - [Reasoning & Effort](#reasoning--effort)
   - [Local Models (Ollama)](#local-models)
   - [Prompt Caching](#prompt-caching)
   - [Server-Side Tool Use](#server-side-tool-use)
   - [Exceptions & Rate Limiting](#exceptions--rate-limiting)
   - [Base URL, Proxy & Logprobs](#base-url-proxy--logprobs)
   - [Token Usage Tracking](#token-usage-tracking)
   - [Invocation Config & Configurable Models](#invocation-config--configurable-models)
   - [Dynamic Model Selection](#dynamic-model-selection)

---

## 1. Basic Usage & Initialization

LangChain mein models ko 2 tarah se use kiya ja sakta hai:
1. **With Agents:** Jab agent create karte waqt model dynamically pass kiya jaye.
2. **Standalone:** Jab bina agent loop ke direct text generation, classification, ya extraction ke liye model call kiya jaye.

### Installation

```bash
# Using uv (recommended)
uv add "langchain[openai]"

# Using pip
pip install -U "langchain[openai]"
```

### Initialize a Model (`init_chat_model`)

`init_chat_model` ek factory function hai jo major providers (OpenAI, Anthropic, Azure, Google Gemini, AWS Bedrock, HuggingFace, OpenRouter, Vercel AI Gateway) ko unified tarike se initialize karta hai.

```python
import os
from langchain.chat_models import init_chat_model

os.environ["OPENAI_API_KEY"] = "sk-..."

model = init_chat_model("gpt-6.1-sol")
response = model.invoke("Why do parrots talk?")
print(response.text)
```

> **Note:** Naye model names bina LangChain update kiye kaam karte hain, kyunki provider packages model name seedha provider ki API ko pass karte hain.

---

## 2. Parameters & Connection Resilience

Model ke behavior ko control karne ke liye standard parameters (`**kwargs`) pass kiye jate hain:

| Parameter | Type | Default | Description (Hinglish) |
| :--- | :--- | :--- | :--- |
| `model` | `string` (required) | - | Model ka naam ya `provider:model` format (e.g., `openai:o1`). |
| `api_key` | `string` | Env Var | Provider authentication key (usually environment variable se read hoti hai). |
| `temperature` | `number` | Provider default | Randomness control karta hai. High = creative, Low = deterministic/focused. |
| `max_tokens` | `number` | Provider default | Response ki maximum length (total tokens limit). |
| `timeout` | `number` | Provider default | Request cancel hone se pehle maximum wait time (seconds mein). |
| `max_retries` | `number` | `6` (varies) | Fail hone par kitni baar retry karega (exponential backoff with jitter). |

```python
model = init_chat_model(
    "claude-sonnet-4-6",
    temperature=0.7,
    timeout=30,
    max_tokens=1000,
    max_retries=6,
)
```

### Connection Resilience & Automatic Retries

LangChain integrations automatically **network errors**, **rate limits (429)**, aur **server errors (5xx)** ko retry karte hain. **Client errors (401 unauthorized, 404 not found)** retry **nahi** hote.

```mermaid
flowchart LR
    A[API Request] --> B{Status?}
    B -->|200 OK| C[Return AIMessage]
    B -->|401 / 404 Client Error| D[Fail Immediately]
    B -->|429 / 5xx / Network Error| E{Retries Left?}
    E -->|Yes| F[Wait: Exponential Backoff + Jitter] --> A
    E -->|No| G[Raise Exception]
```

**Integration-specific default retries:**
- `ChatOpenAI` & `ChatAnthropic`: **2 times**
- `ChatGoogleGenerativeAI`: **6 times**
- `ChatOllama`: **No retry**

Unreliable networks par long-running agents ke liye `max_retries=10` ya `15` aur ek **checkpointer** use karna best practice hai:

```python
model = init_chat_model(
    "google_genai:gemini-4-hydrogen",
    max_retries=10,
    timeout=120,
)
```

---

## 3. Invocation Methods

Model ko call karne ke 3 primary tarike hain:

| Method | Return Type | Use Case |
| :--- | :--- | :--- |
| `invoke()` | Single `AIMessage` | Jab poora response ek sath chahiye ho. |
| `stream()` | Iterator of `AIMessageChunk` | Real-time typing effect / low latency UX ke liye. |
| `batch()` | List of `AIMessage` | Multiple independent requests ko parallel process karne ke liye. |

```mermaid
flowchart TD
    M[Model Invocation] --> I["invoke(): Complete Output at once"]
    M --> S["stream(): Chunks in real-time (AIMessageChunk)"]
    M --> B["batch(): Parallel Execution (Client-side)"]
```

### A. `invoke()` (Messages & History)

> **Message Types in LangChain:**
> - `SystemMessage`: Model ko rules/persona batata hai.
> - `HumanMessage`: User ka input.
> - `AIMessage`: Model ka response (text, tool calls, metadata).
> - `ToolMessage`: Tool execution ka output jo model ko wapas bheja jata hai.

*(Note: Legacy text-completion LLMs string return karte hain; Chat models hamesha `AIMessage` return karte hain.)*

**1. Single message:**
```python
response = model.invoke("Why do parrots have colorful feathers?")
print(response)
```

**2. Dictionary format (Conversation history):**
```python
conversation = [
    {"role": "system", "content": "You are a helpful assistant that translates English to French."},
    {"role": "user", "content": "Translate: I love programming."},
    {"role": "assistant", "content": "J'adore la programmation."},
    {"role": "user", "content": "Translate: I love building applications."}
]
response = model.invoke(conversation)
# AIMessage("J'adore créer des applications.")
```

**3. Message objects format:**
```python
from langchain.messages import HumanMessage, AIMessage, SystemMessage

conversation = [
    SystemMessage("You are a helpful assistant that translates English to French."),
    HumanMessage("Translate: I love programming."),
    AIMessage("J'adore la programmation."),
    HumanMessage("Translate: I love building applications.")
]
response = model.invoke(conversation)
```

### B. `stream()` (Real-time Streaming)

`stream()` ek iterator return karta hai jo `AIMessageChunk` yield karta hai. Chunks ko `+` operator se jod kar poora `AIMessage` banaya ja sakta hai.

```python
full = None  # None | AIMessageChunk
for chunk in model.stream("What color is the sky?"):
    full = chunk if full is None else full + chunk
    print(chunk.text, end="|", flush=True)

print("\nFinal:", full.content_blocks)
```

> **Note:** Streaming tabhi kaam karti hai jab pipeline ke saare steps chunks ko handle karna jaante hon.

### C. `batch()` & `batch_as_completed()`

Ye client-side par parallel calls karta hai (ye OpenAI/Anthropic ki server-side Batch API se alag hai).

```python
# Standard batch (waits for all to finish)
responses = model.batch(
    [
        "Why do parrots have colorful feathers?",
        "How do airplanes fly?",
        "What is quantum computing?"
    ],
    config={"max_concurrency": 5}  # Limit parallel calls
)

# Stream results as soon as each finishes (order vary kar sakta hai)
for response in model.batch_as_completed([
    "Why do parrots have colorful feathers?",
    "How do airplanes fly?",
    "What is quantum computing?"
]):
    print(response)  # Includes input index to reconstruct original order
```

---

## 4. Tool Calling (Function Calling)

Tool calling mein model khud tool execute **nahi** karta—wo sirf **request** karta hai ki kaunsa tool aur kis arguments ke sath chalana hai.

Har Tool mein 2 cheezein hoti hain:
1. **Schema:** Name, description, aur arguments (JSON schema).
2. **Function / Coroutine:** Actual Python code jo execute hota hai.

### Parallel Tool Calling Flow (Sequence Diagram)

```mermaid
sequenceDiagram
    actor User
    participant Model
    participant Tools

    User->>Model: "What's the weather in SF and NYC?"
    Note over Model: Analyze request & decide tools needed
    
    par Parallel Tool Calls
        Model->>Tools: get_weather("San Francisco")
        Model->>Tools: get_weather("New York")
    end
    
    par Tool Execution
        Tools-->>Model: SF weather data
        Tools-->>Model: NYC weather data
    end
    
    Note over Model: Process results & generate response
    Model-->>User: "SF: 72°F sunny, NYC: 68°F cloudy"
```

### Binding & Tool Execution Loop

```python
from langchain.tools import tool

@tool
def get_weather(location: str) -> str:
    """Get the weather at a location."""
    return f"It's sunny in {location}."

tools = [get_weather]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)

# Step 1: Model generates tool calls
messages = [{"role": "user", "content": "What's the weather in Boston?"}]
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

# Step 2: Execute tools & collect results (ToolMessage carries matching tool_call_id)
for tool_call in ai_msg.tool_calls:
    tool_fn = tools_by_name[tool_call["name"]]
    tool_result = tool_fn.invoke(tool_call)
    messages.append(tool_result)

# Step 3: Pass results back to model for final answer
final_response = model_with_tools.invoke(messages)
print(final_response.text)
```

### Forcing Tool Calls

```python
# Model ko bound tools mein se koi ek tool call karne par force karein
model_with_tools = model.bind_tools([get_weather], tool_choice="any")
```

> **Warning:** Forced tool call sirf tabhi lagayein jab zaroori tool definitely bound ho, warna model koi galat state-changing tool (jaise ticket close karna) call kar sakta hai.

---

## 5. Structured Output & Refusal Handling

Model ke response ko ek specific schema mein lane ke liye `with_structured_output()` use hota hai. Supported schemas:
- **Pydantic** *(Best: field validation, descriptions, nested structures)*
- **TypedDict** *(Manual validation needed)*
- **JSON Schema** *(Manual validation needed)*

```python
from pydantic import BaseModel, Field

class Movie(BaseModel):
    """A movie with details."""
    title: str = Field(description="The title of the movie")
    year: int = Field(description="The year the movie was released")
    director: str = Field(description="The director of the movie")
    rating: float = Field(description="The movie's rating out of 10")

model_with_structure = model.with_structured_output(Movie)
response = model_with_structure.invoke("Provide details about the movie Inception")
print(response)
# Movie(title="Inception", year=2010, director="Christopher Nolan", rating=8.8)
```

### Key Options
- **`method` parameter:**
  - `'json_schema'`: Provider ka native structured output feature use karta hai.
  - `'function_calling'`: Schema follow karwane ke liye ek tool call force karta hai.
  - `'json_mode'`: Valid JSON generate karta hai (schema prompt mein describe karna padta hai).
- **`include_raw=True`:** Parsed output ke sath raw `AIMessage` aur `parsing_error` bhi return karta hai.

### Handling Model Refusals (`ModelRefusalError`)

Safety-policy refusal ko providers error nahi balki successful response ki tarah bhejte hain (`response_metadata["normalized_finish_reason"] == "refusal"`). `with_structured_output` is case mein `ModelRefusalError` raise karta hai:

```python
from langchain_core.exceptions import ModelRefusalError

# Approach 1: Try/Except
try:
    response = model_with_structure.invoke("Provide details about the movie Inception")
except ModelRefusalError as error:
    print(error)
    refused_msg = error.raw_message

# Approach 2: include_raw=True
model_with_raw = model.with_structured_output(Movie, include_raw=True)
res = model_with_raw.invoke("Provide details about the movie Inception")
if isinstance(res["parsing_error"], ModelRefusalError):
    refused_msg = res["raw"]
```

> **Version Requirement:** Refusal handling ke liye `langchain-core>=1.7.5`, `langchain-google-genai>=4.4.3`, aur `langchain-openai>=1.7.4` zaroori hai. OpenAI, Anthropic, aur Gemini models supported hain. Agents mein `ModelRefusalMiddleware` use karein.

---

## 6. Advanced Topics

### Model Profiles

LangChain models (powered by `models.dev`) ek `profile` dictionary expose karte hain jisse app dynamically model ki capabilities check kar sakti hai (Beta feature):

```python
model.profile
# {
#   "max_input_tokens": 400000,
#   "image_inputs": True,
#   "reasoning_output": True,
#   "tool_calling": True,
#   ...
# }
```

Iska use summarization middleware, automatic structured output strategy selection, aur input gating ke liye hota hai.

### Multimodal

Images, audio, aur video pass/receive karne ke liye content blocks use hote hain. LangChain 3 formats accept karta hai: cross-provider standard format, OpenAI format, aur provider native format.

```python
response = model.invoke("Create a picture of a cat")
print(response.content_blocks)
# [
#   {"type": "text", "text": "Here's a picture of a cat"},
#   {"type": "image", "base64": "...", "mime_type": "image/jpeg"},
# ]
```

### Reasoning & Effort

Complex multi-step reasoning ko stream ya control kiya ja sakta hai (`langchain-core>=1.5.2` required):

```python
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6")

# Reasoning effort set karna (e.g., 'low', 'medium', 'high')
response = model.invoke(
    "Why do parrots have colorful feathers?",
    reasoning_effort="high",
)

# Reasoning steps stream karna
for chunk in model.stream("Why do parrots have colorful feathers?"):
    reasoning_steps = [r for r in chunk.content_blocks if r["type"] == "reasoning"]
    print(reasoning_steps if reasoning_steps else chunk.text)

# Supported levels check karein
print(model.profile["reasoning_effort_levels"])
```

*(Native aliases: Anthropic mein `effort`, Gemini mein `thinking_level`.)*

### Local Models

Privacy, custom models, ya cloud cost bachane ke liye apne hardware par **Ollama** ke through models run kiye ja sakte hain.

### Prompt Caching

Latency aur cost kam karne ke liye 3 levels par caching hoti hai:
1. **Implicit Provider Caching:** Automatic caching (e.g., OpenAI, Gemini).
2. **Explicit Provider Controls:** Manual cache points (e.g., OpenAI `prompt_cache_key`, Anthropic `cache_control`, AWS Bedrock `cachePoint`).
3. **LangChain Middleware:** Agents ke stable system prompts aur tools cache karne ke liye (`AnthropicPromptCachingMiddleware`, `BedrockPromptCachingMiddleware`).

### Server-Side Tool Use

Kuch providers ek hi turn mein server-side par web search ya code interpreter chala sakte hain—isme manual `ToolMessage` wapas bhejne ki zaroorat nahi hoti:

```python
model = init_chat_model("gpt-5.4-mini")
model_with_tools = model.bind_tools([{"type": "web_search"}])
response = model_with_tools.invoke("What was a positive news story from today?")
print(response.content_blocks)
# Contains: 'server_tool_call', 'server_tool_result', and 'text' with citations
```

### Exceptions & Rate Limiting

LangChain standard exceptions (`langchain_core.exceptions`) raise karta hai jo LangChain base type aur provider SDK exception dono se inherit karti hain. Har exception mein `is_retryable` attribute hota hai.

```python
from langchain_core.exceptions import ModelTimeoutError

model = init_chat_model("openai:gpt-5.6-luna", timeout=0.0001)
try:
    response = model.invoke("Hello")
except ModelTimeoutError:
    print("caught")
```

Rate limits manage karne ke liye initialization mein `rate_limiter` parameter pass kiya ja sakta hai.

### Base URL, Proxy & Logprobs

- **Routers/Proxies:** OpenRouter ke liye `ChatOpenRouter` (`langchain-openrouter`) aur LiteLLM ke liye `ChatLiteLLM` (`langchain-litellm`) dedicated integrations prefer karein. Vercel AI Gateway `ChatOpenAI` ke through connect hota hai.
- **Log probabilities:** Token-level confidence dekhne ke liye:

```python
model = init_chat_model(model="gpt-6.1-sol", model_provider="openai").bind(logprobs=True)
response = model.invoke("Why do parrots talk?")
print(response.response_metadata["logprobs"])
```

### Token Usage Tracking

`UsageMetadataCallbackHandler` se alag-alag models ke total tokens ek jagah track kar sakte hain:

```python
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import UsageMetadataCallbackHandler

model_1 = init_chat_model(model="gpt-5.4-mini")
model_2 = init_chat_model(model="claude-haiku-4-5-20251001")
callback = UsageMetadataCallbackHandler()

model_1.invoke("Hello", config={"callbacks": [callback]})
model_2.invoke("Hello", config={"callbacks": [callback]})
print(callback.usage_metadata)
```

### Invocation Config & Configurable Models

`RunnableConfig` ke through run-time metadata aur callbacks pass karein:

```python
response = model.invoke(
    "Tell me a joke",
    config={
        "run_name": "joke_generation",
        "tags": ["humor", "demo"],
        "metadata": {"user_id": "123"},
        "callbacks": [my_callback_handler],
    }
)
```

**Runtime Configurable Model:** Bina model lock kiye runtime par provider/model swap karein:

```python
configurable_model = init_chat_model(temperature=0)
configurable_model.invoke("what's your name", config={"configurable": {"model": "gpt-5-nano"}})
configurable_model.invoke("what's your name", config={"configurable": {"model": "claude-sonnet-4-6"}})
```

### Dynamic Model Selection (Middleware)

Conversation complexity ya state ke basis par runtime mein cheap vs advanced model select karna (cost optimization ke liye best):

```mermaid
flowchart TD
    A[Incoming Agent Request] --> B{wrap_model_call Middleware}
    B -->|Message count <= 10| C[Basic Model: gpt-5.4-mini]
    B -->|Message count > 10| D[Advanced Model: gpt-6.1-sol]
    C --> E[Execute Handler & Return Response]
    D --> E
```

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse

basic_model = ChatOpenAI(model="gpt-5.4-mini")
advanced_model = ChatOpenAI(model="gpt-6.1-sol")

@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    """Choose model based on conversation complexity."""
    message_count = len(request.state["messages"])
    selected_model = advanced_model if message_count > 10 else basic_model
    return handler(request.override(model=selected_model))

agent = create_agent(
    model=basic_model,
    tools=[],
    middleware=[dynamic_model_selection]
)
```

---
*Documentation compiled based on LangChain Core Components - Models reference.*