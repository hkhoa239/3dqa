"""
[EMQ] OpenEQA LLM-Match with a chosen judge model, otherwise exactly the official scorer.

The official third_party/open-eqa/evaluate-predictions.py calls get_llm_match_score() with its default judge,
gpt-4-1106-preview, which the OpenAI API no longer serves (404: deprecated). This wrapper loads that script
unchanged and only rebinds the judge model; the prompt (mmbench / mmbench-extra), seed 1234, temperature 0.2,
max 32 tokens, answer trimming and the 100*(score-1)/4 aggregation are the official ones.

Default judge: gpt-4o, the judge of the main OpenEQA table in the CoVeR paper (Bui et al. 2026, App. A.3,
footnote 3: GPT-4 for Table A4, GPT-4o for Table 2 and Table A5).

  python scripts/openeqa_score.py --model gpt-4o <results.json> --dataset <questions.json> --output-directory <dir>
"""
import functools
import importlib.util
import os
import sys

OEQA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party/open-eqa")


def main():
    argv = sys.argv[1:]
    model = "gpt-4o"
    if "--model" in argv:
        i = argv.index("--model")
        model = argv[i + 1]
        del argv[i:i + 2]
    sys.path.insert(0, OEQA)
    os.chdir(OEQA)                     # the official script resolves prompts and defaults from here
    from openeqa.evaluation import llm_match
    spec = importlib.util.spec_from_file_location("evaluate_predictions", os.path.join(OEQA, "evaluate-predictions.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.get_llm_match_score = functools.partial(llm_match.get_llm_match_score, openai_model=model)
    sys.argv = ["evaluate-predictions.py"] + argv
    print(f"judge model: {model}", flush=True)
    ev.main(ev.parse_args())


if __name__ == "__main__":
    main()
