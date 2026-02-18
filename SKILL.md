---
name: sglang-inference-coder
description: Enable AI agents to write, optimize, and deploy LLM inference code using SGLang. Build high-performance AI applications with proper prompting, batching, and streaming.
tags: [llm, inference, sglang, ai, python, serving]
version: 1.0.0
source: https://github.com/sgl-project/sglang
upstream_version: "v0.5.8"
last_updated: "2026-02-18"
changelog: |
  - Initial skill for SGLang LLM inference
author: Skill Factory
---

# SGLang Inference Coder

**Empower AI to write and improve LLM inference code**

This skill enables AI agents to build production-grade LLM applications using SGLang's high-performance inference engine.

---

## Why SGLang for AI Code?

| Feature | Benefit |
|---------|---------|
| **OpenAI-compatible API** | AI agents can use standard OpenAI client |
| **RadixAttention** | Smart caching for repeated prompts |
| **Streaming** | Real-time token-by-token output |
| **Batching** | Process multiple requests efficiently |
| **Multi-modal** | Images, video, embeddings |

---

## Quick Start

### Launch Server

```python
# Terminal
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 --port 30000
```

### Basic Inference (AI Use)

```python
import openai

client = openai.Client(
    base_url="http://localhost:30000/v1",
    api_key="none"
)

# Simple chat
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {"role": "user", "content": "Explain async/await in Python"}
    ]
)
print(response.choices[0].message.content)
```

---

## AI-Powered Patterns

### Pattern 1: Streaming Response (Real-time UX)

```python
# AI agent can stream tokens for perceived speed
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Write a story"}],
    stream=True
)

for chunk in response:
    if content := chunk.choices[0].delta.content:
        print(content, end="", flush=True)
```

### Pattern 2: System Prompt + Context

```python
# Set AI personality/constraints via system prompt
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {"role": "system", "content": "You are a Python expert. Keep answers concise."},
        {"role": "user", "content": "How do I use dataclasses?"}
    ],
    temperature=0.7,
    max_tokens=500
)
```

### Pattern 3: Batch Processing (High Throughput)

```python
# Process multiple prompts efficiently
import concurrent.futures

prompts = [
    {"role": "user", "content": f"Summarize: {text[:1000]}"}
    for text in large_dataset
]

def call_model(prompt):
    return client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[prompt]
    )

# Parallel requests (SGLang handles batching internally)
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
    results = list(executor.map(call_model, prompts))
```

### Pattern 4: Structured Output (JSON/Code)

```python
# Force structured output with grammar
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Extract: name, age, city"}],
    extra_body={
        "grammar": '{"type": "json", "properties": {"name": {}, "age": {"type": "integer"}, "city": {}}}'
    }
)
result = json.loads(response.choices[0].message.content)
```

### Pattern 5: Multi-turn Conversation

```python
# Maintain conversation history
messages = [
    {"role": "system", "content": "You are a helpful coding assistant."}
]

while True:
    user_input = input("You: ")
    messages.append({"role": "user", "content": user_input})
    
    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=messages
    )
    
    assistant_msg = response.choices[0].message.content
    messages.append({"role": "assistant", "content": assistant_msg})
    print(f"AI: {assistant_msg}")
```

### Pattern 6: Vision/Image Input

```python
# Multi-modal inference with images
response = client.chat.completions.create(
    model="LLaVA-OneVision-7B-ov",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
            {"type": "text", "text": "Describe this image"}
        ]
    }]
)
```

### Pattern 7: Embeddings (Vector Search)

```python
# Get text embeddings
response = client.embeddings.create(
    model="e5-mistral-7b-instruct",
    input=["Hello world", "SGLang is fast"]
)
vectors = [e.embedding for e in response.data]
```

---

## Sampling Controls

| Parameter | Use Case |
|-----------|----------|
| `temperature` | Creativity: 0=facts, 1=creative |
| `max_tokens` | Response length limit |
| `top_p` | Nucleus sampling |
| `stop` | Custom stop sequences |
| `presence_penalty` | Repeat token penalty |

---

## Performance Optimization

### 1. Enable RadixAttention (Prefix Caching)

```python
# SGLang automatically caches repeated prefixes
# System prompts only processed once
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {"role": "system", "content": "You are a Python expert."},  # Cached
        {"role": "user", "content": "What is a generator?"}         # Unique
    ]
)
```

### 2. Chunked Prefill (Long Context)

```python
# Process long prompts in chunks to avoid timeout
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": very_long_prompt}],
    extra_body={"chunked_prefill": True}
)
```

### 3. Continuous Batching

```python
# SGLang uses continuous batching by default
# Just send requests - it handles batching automatically
```

---

## Error Handling

```python
import time

def call_with_retry(prompt, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="Qwen/Qwen2.5-7B-Instruct",
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                raise e
```

---

## Agents

### Agent Building AI Loop Template

```python
def agent_loop(user_query, tools):
    messages = [
        {"role": "system", "content": "You can use tools to help answer."}
    ]
    
    while True:
        # AI decides to respond or use tool
        response = client.chat.completions.create(
            model="Qwen/Qwen2.5-7B-Instruct",
            messages=messages,
            tools=tools  # Define available functions
        )
        
        msg = response.choices[0].message
        
        if msg.tool_calls:
            # Execute tool and continue
            for call in msg.tool_calls:
                result = execute_tool(call.function.name, call.function.arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result
                })
        else:
            # Final response
            return msg.content
```

---

## Deployment Options

### Docker (Recommended)

```bash
docker run --gpus all \
  --shm-size 32g \
  -p 30000:30000 \
  lmsysorg/sglang:latest \
  python -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct
```

### Python Package

```bash
pip install sglang
python -m sglang.launch_server --model-path <model>
```

---

## Debugging

| Issue | Solution |
|-------|----------|
| Slow first token | Enable chunked prefill |
| OOM errors | Reduce batch size, use quantization |
| Hanging requests | Check max_tokens limit |
| Invalid JSON | Use grammar/JSON mode |

---

## API Reference

- **Chat**: `/v1/chat/completions`
- **Completions**: `/v1/completions`
- **Embeddings**: `/v1/embeddings`
- **Models**: `/v1/models`
- **Generate**: `/generate` (native)

Full docs: http://localhost:30000/docs

---

## References

- [SGLang Docs](https://docs.sglang.io)
- [SGLang GitHub](https://github.com/sgl-project/sglang)
- [OpenAI API Compatible](https://platform.openai.com/docs/api-reference)
