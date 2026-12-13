"""Adapt Comb-Jellies no-think responses to Canary final-answer scoring."""
from .gsm8k_scoring import grade


def score_response(text, reference, finish_reason):
    final = text if '</think>' in text else '</think>\n' + text
    return grade(final, reference, finish_reason)
