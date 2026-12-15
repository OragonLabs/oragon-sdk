# Add or fix a runtime

Every server that speaks the OpenAI API differs in small ways: a field it
ignores, one it rejects, reasoning in another place, a context size it does
not report. The SDK keeps those differences as data, one JSON file per
runtime in `src/oragon/runtimes/profiles/`, so fixing one is editing a file.

## A profile

```json
{
  "id": "ollama",
  "name": "Ollama",
  "ports": [11434],
  "openai_path": "/v1",
  "fingerprint": [{"path": "/api/version", "has_key": "version"}],
  "features": {"json_schema": true, "tool_choice": false, "max_completion_tokens": false},
  "reasoning_fields": ["reasoning", "thinking"],
  "context_source": "ollama",
  "disable_thinking": {"think": false},
  "notes": "Ignores tool_choice."
}
```

| Field | Meaning |
|---|---|
| `ports` | Where `base_url="auto"` and `oragon doctor` look for it |
| `openai_path` | Where its OpenAI-compatible routes start |
| `fingerprint` | GET checks that tell it apart: `has_key` (a key in the JSON answer), `owned_by` (a value in the model list), `status_only` (answers at all) |
| `port_only` | `true` when the fingerprint is loose and should count only on the runtime's own ports |
| `features` | `true` supported, `false` not supported (the SDK works around it), `null` unknown (checked at run time). Names: `json_schema`, `json_object`, `tool_choice`, `max_completion_tokens`, `stream_usage`, `responses`, `transcription`, `embeddings`, `rerank`, `tokenize` |
| `reasoning_fields` | Where its replies put reasoning text, in order |
| `disable_thinking` | Request fields that turn reasoning off for a structured answer |

## Try a change without editing the package

Put your `.json` files in a folder and point `ORAGON_RUNTIME_PROFILES` at it.
Files there win over the shipped ones with the same `id`.

## Ship profiles from your own package

Declare an entry point in the `oragon.runtimes` group whose target returns a
list of profile dicts:

```toml
[project.entry-points."oragon.runtimes"]
myserver = "my_package.oragon_profiles:profiles"
```

## Send it upstream

Open a pull request with the profile and a line in the table in
[any-server.md](any-server.md). Tests run against a stand-in server
(`tests/fake_openai_server.py`); add your runtime's quirk there if it needs
one.
