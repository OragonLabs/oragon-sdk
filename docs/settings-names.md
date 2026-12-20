# Setting names

Settings use Oragon's own words. The earlier names still work for one
release and print a deprecation warning naming the new one.

## In Python

| New | Earlier | What it sets |
|---|---|---|
| `lanes=` | `slots=` | Requests generated at once. Up to 16 lanes free (next release; 4 before); more than 16 needs a paid plan |
| `context_size=` | `n_ctx=` | Tokens each lane can hold |
| `shared_cache=` | `kv_pool=` | Size of the cache all lanes share, in tokens, or `"auto"` |
| `cache_precision=` | `kv_type=` | `"full"` (default), `"half"` or `"quarter"`; earlier values `"q8_0"`, `"q4_0"` |
| `Settings(penalty_window=)` | `Settings(penalty_last_n=)` | How far back repetition penalties look |

## On the command line

| New | Earlier |
|---|---|
| `oragon serve --lanes N` | `--slots N` |
| `oragon serve --context TOKENS` | `--ctx TOKENS` |
| `oragon serve --shared-cache TOKENS\|auto` | `--kv-pool` |

## Model sizes

When importing a full-precision model (`oragon import --quant`) or naming a
download (`org/repo:balanced`), pick a size by preset:

| Preset | Earlier level name | Choose it for |
|---|---|---|
| `compact` | `q4_k_m` | The smallest file and the least memory |
| `balanced` | `q5_k_m` | A middle ground |
| `accurate` | `q8_0` | The closest to the original model |

The level names are still accepted.
