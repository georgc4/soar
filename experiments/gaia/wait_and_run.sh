#!/bin/bash
# Wait for Anthropic API credits to propagate, then run GAIA benchmark

source /Users/cgeorges/soar/.env 2>/dev/null
export ANTHROPIC_API_KEY

echo "Waiting for API credits to activate..."
while true; do
    response=$(curl -s https://api.anthropic.com/v1/messages \
        -H "x-api-key: $ANTHROPIC_API_KEY" \
        -H "anthropic-version: 2023-06-01" \
        -H "content-type: application/json" \
        -d '{"model":"claude-haiku-4-5-20251001","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}')

    if echo "$response" | grep -q '"text"'; then
        echo "API is live! Starting benchmark runs..."
        break
    fi
    echo "  Still waiting... ($(date +%H:%M:%S))"
    sleep 30
done

cd /Users/cgeorges/soar

python -m experiments.gaia.run --level 2 --limit 15 --mode soar --model-config sonnet_root --budget 2.0 --text-only && \
python -m experiments.gaia.run --level 2 --limit 15 --mode single --model-config sonnet_root --budget 2.0 --text-only && \
python -m experiments.gaia.run --level 3 --limit 5 --mode soar --model-config sonnet_root --budget 3.0 --text-only && \
python -m experiments.gaia.run --level 3 --limit 5 --mode single --model-config sonnet_root --budget 3.0 --text-only

echo "Done! Results in experiments/gaia/results/"
