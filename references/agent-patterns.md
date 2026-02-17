# SGLang for AI Agents

## How AI Agents Use SGLang

### Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   AI Agent / Application                 │
│                                                          │
│   openai.Client → SGLang API → LLM Inference           │
│                                                          │
│   Patterns:                                              │
│   • Chat completions (conversation)                    │
│   • Streaming (real-time feedback)                       │
│   • Function calling (tool use)                          │
│   • Structured output (JSON/grammar)                    │
└─────────────────────────────────────────────────────────┘
```

## Common Agent Patterns

### 1. Tool-Using Agent

```python
# Agent can call functions based on LLM response
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="none")

# Define available functions
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_database",
            "description": "Search the knowledge base",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    }
]

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "What is machine learning?"}],
    tools=tools
)

# Execute function calls
if response.choices[0].message.tool_calls:
    for call in response.choices[0].message.tool_calls:
        result = execute_function(call.function.name, call.function.arguments)
```

### 2. RAG (Retrieval-Augmented Generation)

```python
# 1. Embed user query
query_emb = client.embeddings.create(
    model="e5-mistral-7b-instruct",
    input=[user_query]
).data[0].embedding

# 2. Retrieve relevant docs from vector DB
docs = vector_db.search(query_emb, top_k=3)

# 3. Generate with context
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {"role": "system", "content": f"Context:\n{docs}"},
        {"role": "user", "content": user_query}
    ]
)
```

### 3. Code Execution Loop

```python
# Agent that writes and executes code
while not done:
    # Generate code
    code_response = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[...],
        extra_body={"grammar": json_schema}  # Enforce code format
    )
    
    # Execute
    result = execute_safely(code_response)
    
    # Get feedback
    feedback = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct", 
        messages=[
            {"role": "system", "content": "Critique this code result..."},
            {"role": "user", "content": f"Code: {code}\nResult: {result}"}
        ]
    )
```

### 4. Multi-Agent Coordination

```python
# Supervisor agent delegates to specialists supervisor
def(query):
    # Route to appropriate specialist
    route = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[{"role": "user", "content": f"Route: {query}"}],
        extra_body={"grammar": '{"type": "json", "properties": {"agent": {"enum": ["coder", "writer", "analyst"]}}}'}
    )
    
    agent = json.loads(route.choices[0].message.content)["agent"]
    
    if agent == "coder":
        return coder_agent(query)
    elif agent == "writer":
        return writer_agent(query)
    # ...
```

## Prompt Engineering for SGLang

### System Prompt Templates

```python
SYSTEM_TEMPLATES = {
    "coder": """You are an expert programmer. Write clean, efficient code.
Respond with code in markdown blocks.""",
    
    "analyst": """You are a data analyst. Provide insights with evidence.
Use tables for comparisons when helpful.""",
    
    "writer": """You are a creative writer. Be engaging and descriptive.
Match the user's tone and style.""",
    
    "teacher": """You are a patient teacher. Explain concepts clearly.
Use analogies and examples."""
}
```

### Few-Shot Examples

```python
messages = [
    {"role": "system", "content": "You extract key points from text."},
    {"role": "user", "content": "Apple is a fruit."},
    {"role": "assistant", "content": '{"key_points": ["Apple is a fruit"]}'},
    {"role": "user", "content": "Python is a programming language."},
    {"role": "assistant", "content": '{"key_points": ["Python is a programming language"]}'},
    {"role": "user", "content": " photosynthesis is how plants make food"}
]
```

## Performance Tips for Agents

1. **Use streaming** - Show progress, don't wait for full response
2. **Enable caching** - Repeated system prompts are cached (RadixAttention)
3. **Set appropriate max_tokens** - Avoid infinite generations
4. **Use temperature=0** - For factual tasks, higher for creative
5. **Batch embeds** - Process multiple texts in one call

## Error Recovery

```python
def robust_call(prompt, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(...)
            return response.choices[0].message.content
        except RateLimitError:
            time.sleep(2 ** attempt)  # Exponential backoff
        except TimeoutError:
            # Reduce complexity
            prompt = simplify(prompt)
    return "Failed after retries"
```
