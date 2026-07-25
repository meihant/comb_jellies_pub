#!/usr/bin/env bash
set -euo pipefail

# Resolve the checkpoint directory independently of the caller's directory.
MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_PATH="$MODEL_DIR/grpo_switch_len_policy_150.pt"
EXPECTED_SHA256="64ee42a866cd6fa3ca09b1fa090d5881892248d1c327ba360289f3b776d1dd54"

# Join the ordered parts into the original PyTorch checkpoint.
cat "$MODEL_DIR"/grpo_switch_len_policy_150.pt.*.part > "$OUTPUT_PATH"

# Verify that transfer and reassembly preserved every byte.
ACTUAL_SHA256="$(sha256sum "$OUTPUT_PATH" | awk '{print $1}')"
if [[ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
  echo "Checkpoint checksum mismatch: $ACTUAL_SHA256" >&2
  exit 1
fi

echo "Created $OUTPUT_PATH"

