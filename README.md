# Intent Expansion Pipeline

Python pipeline to identify missing or split-worthy intents in a two-level hierarchy (Primary + Secondary).

## Files

- `intent_expansion_pipeline.py` – main script
- `inputs_for_assignment.json` – input data (intent mapper, prompt, 200 messages)
- `APPROACH_AND_LEARNING.md` – approach and reasoning document
- `requirements.txt` – dependencies

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# Optional: set OpenAI key for full LLM analysis
export OPENAI_API_KEY="your-api-key"

# Preferred (uses inputs_for_assignment.json)
python3 intent_expansion_pipeline.py --input inputs_for_assignment.json --output intent_expansion_results.json

# Fallback (if inputs_for_assignment.json is not present)
python3 intent_expansion_pipeline.py --input message.json --output intent_expansion_results.json

# Faster run without LLM
python3 intent_expansion_pipeline.py --input inputs_for_assignment.json --skip-llm
```

## Output

- `intent_expansion_results.json` containing metrics, proposals, and sample analyses.

## Notes

- LLM analysis requires `OPENAI_API_KEY`; clustering-only mode works without it.
- Script scales to hundreds → thousands of messages; batch processing and guardrails included.
