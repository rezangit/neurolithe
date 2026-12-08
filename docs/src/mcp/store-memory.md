# Tool: store_memory

Explicitly store a fact in short-term memory right away, bypassing extraction.
Works without a chat LLM (only the embedder is used).

## Input

See [`store_memory` in the tool reference](./tools.md#store_memory) for the arguments,
their limits and the tool's annotations.

## Output

Text: `Memory fact explicitly stored.` On failure, an `isError` result.

## Behavior

The fact is embedded and stored as-is (`is_explicit = true`) in the active
workspace's STM. Like any STM fact, it decays unless it is read or reinforced.

Optional `questions` (up to 4 are kept) are questions the fact answers. They
are indexed by keyword and embedded with the fact, so the fact is found by
questions asked in other words; recall returns the fact text only.

```json
{"fact_text": "Ana is researching adoption agencies.",
 "questions": ["What are Ana's plans for the summer?", "Is Ana planning to adopt?"]}
```
