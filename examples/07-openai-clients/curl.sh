#!/bin/sh
# Talk to `oragon serve` with plain HTTP.
#
#   oragon serve qwen2.5-1.5b          # in another terminal
#   sh examples/07-openai-clients/curl.sh

URL="${ORAGON_URL:-http://127.0.0.1:8080/v1}"
TOKEN="${ORAGON_AUTH_TOKEN:-local}"

curl -s "$URL/chat/completions" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
        "model": "qwen2.5-1.5b",
        "messages": [{"role": "user", "content": "Say hello in three languages."}]
      }'
echo

# What is loaded:
curl -s "$URL/models" -H "Authorization: Bearer $TOKEN"
echo
