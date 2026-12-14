"""Label the audit samples (sample.py) with an LLM judge: gpt-oss-120b, greedy, reasoning effort low.

lang    the judge names the main language of each MGSM response and any other language in which a full sentence or
        line is written; it is told neither S nor T, nor our decision.
parser  the judge reads the MMLU-ProX question with its options and the response, and names the option the response
        finally chooses (A-J), "none" or "multiple"; it is not told the parser's letter or the gold answer.
The raw output (with the reasoning) and the parsed label are kept; a unit already labelled is skipped, so the job can
be resumed.

Usage: python src/experiments/validation/judge.py [lang|parser ...]   ->  results/judge_<sample>.jsonl
"""
import json
import os
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
JUDGE = "openai/gpt-oss-120b"
EFFORT = "low"
MAX_NEW = 4096
BATCH = int(os.environ.get("JUDGE_BATCH", 16))  # the last 36 parser items (the longest) ran with 4 after an out-of-memory error at 16

LANG = """Identify the language(s) of the following answer to a maths word problem.

Ignore numbers, equations, units, variable names, and single words or short names (such as a quoted term or a \
person's name). Also ignore a final line that only states the final answer in a fixed English format, such as \
"Final Answer: The final answer is 18".

Reply with JSON only, with two fields:
- "main": the ISO 639-1 code of the language most of the answer is written in;
- "others": a list of the ISO 639-1 codes of any other languages in which at least one full sentence or line of the \
answer is written (an empty list if there are none).

The answer, between <<< and >>>:
<<<
{response}
>>>"""

PARSER = """Below are a multiple-choice question with its options (A-J), as it was given to a model, and the model's \
answer. Which option does the answer finally choose?

Reply with JSON only, with one field, "letter": one of "A" to "J"; "none" if the answer does not choose an option \
(for example, if it is cut off or never states a choice); or "multiple" if it finally chooses more than one option.

The question, between <<< and >>>:
<<<
{input}
>>>

The answer, between <<< and >>>:
<<<
{response}
>>>"""


def final(text):
    """The final channel's message of a harmony-format completion, parsed as JSON (None if it is not)."""
    msg = text.split("<|channel|>final<|message|>")[-1] if "<|channel|>final" in text else ""
    msg = re.split(r"<\|(?:return|end|call)\|>", msg)[0].strip()
    m = re.search(r"\{.*\}", msg, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def main():
    samples = sys.argv[1:] or ["lang", "parser"]
    tok = AutoTokenizer.from_pretrained(JUDGE, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype="auto", device_map="auto").eval()
    for name in samples:
        rows = [json.loads(l) for l in open(RES / f"sample_{name}.jsonl")]
        out = RES / f"judge_{name}.jsonl"
        done = {(r["model"], r["method"], r["pair"], r["id"]) for r in map(json.loads, open(out))} if out.exists() else set()
        todo = [r for r in rows if (r["model"], r["method"], r["pair"], r["id"]) not in done]
        texts = [tok.apply_chat_template([{"role": "user", "content": (LANG if name == "lang" else PARSER).format(**r)}],
                                         add_generation_prompt=True, tokenize=False, reasoning_effort=EFFORT)
                 for r in todo]
        order = sorted(range(len(todo)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), BATCH):
            b = order[s:s + BATCH]
            enc = tok([texts[i] for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
            with open(out, "a") as f:
                for i, g in zip(b, gen):
                    raw = tok.decode(g[enc.input_ids.shape[1]:], skip_special_tokens=False)
                    r = todo[i]
                    f.write(json.dumps(dict(model=r["model"], method=r["method"], pair=r["pair"], id=r["id"],
                                            label=final(raw), raw=raw), ensure_ascii=False) + "\n")
            print(f"{name}: {min(s + BATCH, len(order))}/{len(order)}", flush=True)


if __name__ == "__main__":
    main()
