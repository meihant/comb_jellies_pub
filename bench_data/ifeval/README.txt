Official scorer code: code/google-research/instruction_following_eval

Expected response format:
{"prompt": "<prompt text>", "response": "<model response>"}

Example evaluation (run from the google-research checkout root):
  cd code/google-research
  pip install -r instruction_following_eval/requirements.txt
  python -m instruction_following_eval.evaluation_main \
    --input_data=../../ifeval/prompts.jsonl \
    --input_response_data=../../ifeval/responses.jsonl \
    --output_dir=../../ifeval/out
