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
{"fact_text": "Ana is looking at cooking schools.",
 "questions": ["What are Ana's plans for the spring?", "Is Ana planning to adopt?"]}
```

Optional `entities` and `date` put the fact in the fact graph like an
extracted fact. Each entity is a name, or `{"name", "type"}` with `type` one
of person, group, place, organization, event, activity, topic, thing; the
fact links to it with the relation `about`. `date` (`2023`, `2023-07` or
`2023-07-08`) links it to that period. Entities already in memory whose every
name word appears in `fact_text` are linked as well, with no model call.

```json
{"fact_text": "Ana's kids won a ribbon at the county fair.",
 "entities": [{"name": "Ana's kids", "type": "group"}, "county fair"],
 "date": "2023-10-14"}
```
