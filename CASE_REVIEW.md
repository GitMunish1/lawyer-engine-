# Case review and mentorship

The review asks a single local model to revisit a case from five perspectives. Each pass sees the supplied matter and earlier accepted proposals. The reviewer shares the model's biases and cannot replace an independent advocate.

| Pass | What the advocate receives |
| --- | --- |
| Analyst | Record, disputed allegation and missing evidence |
| Researcher | Legal issue, supplied authority or explicit research gap, applicability check |
| Advocate | Primary approach, alternative and downside |
| Opponent | Strongest challenge, question and possible reply |
| Reviewer | Correction, next action and a lesson for a junior |

## Start with a fictional matter

The [delivery example](examples/delivery.json) and [illustrative answers](examples/delivery.answers.json) show how to distinguish an invoice, a receipt and a driver's statement. The answers are hand-written fixtures with no practitioner sign-off. They are neither output from Qwen nor a legal benchmark.

Run the following from the repository root using Python 3.12. These commands work offline without loading weights.

```sh
python mentor.py intake --input examples/delivery.json --output runs/packet.json
python mentor.py worksheet --input examples/delivery.json --output runs/answers.json
python mentor.py examples --input examples/delivery.json --answers examples/delivery.answers.json --output runs/fixture.jsonl
python -m unittest -v test_mentor test_benchmark
```

Intake returns the full set of eligible extracts and review prompts. The worksheet command creates an empty answer sheet for that matter. An advocate can fill it using the prompts and source IDs and pass it to examples via --answers. Keep each source ID in separate brackets, such as [E1] [E2]. If the model fails a pass, the report keeps the pending questions for that role and excludes its rejected response from later prompts.

The examples command constructs five supervised records in the format used by lawyer.py. For each role the prompt contains only the earlier reference answers. Do not use the example to claim measured skill on the same matter.

## Prepare a matter

Use a private JSON file with a question, jurisdiction, as_of date and sources. Provide short extracts and accurate page, paragraph or section locations. Label each evidence item E1, E2 and so on. Label authorities A1, A2 and so on. This fictitious record demonstrates the extra authority fields.

```json
{"id":"A1","location":"Fictional instrument, paragraph 2","jurisdiction":"India","from":"2024-01-01","until":"2026-01-01","text":"Illustrative placeholder only."}
```

The date range includes from and excludes until. Omit until for an open interval. The filter accepts the matter's jurisdiction string or India, ignoring case. It cannot interpret hierarchy, territorial exceptions, transitional law, commencement notifications or overruling. A missing date or jurisdiction excludes all A entries. Confirm the relevant event dates and include separate reviews for materially different periods. Keep all original evidence available to the reviewing advocate.

## Run locally

Follow the [model setup](README.md#setup) first. After obtaining reviewed, authorized training examples, use a fresh output path for each run. Avoid putting client details into the public repository. The trainer processes plain text and masks instructions. The model does not fetch authorities online.

```sh
python mentor.py examples --input private/matter.json --answers private/reviewed.json --output runs/reviewed.jsonl
python lawyer.py train --adapter model/initial.safetensors --input runs/reviewed.jsonl --output runs/pilot.safetensors --limit 4096
python mentor.py review --input private/held-out.json --adapter runs/pilot.safetensors --output runs/pilot.json
python mentor.py review --input private/held-out.json --output runs/base.json
```

One matter only exercises the pipeline. Use a diverse set of advocate-reviewed matters in a real run. Combine the training JSONL files without overlapping case families or later versions in held-out data. Track baseline and pilot independently. The original base is a pretrained completion model and can fail to follow JSON instructions. A local instruction model can be substituted with `--test-model PATH` for testing the workflow, without the 9B adapter.

The report retains the source extracts with their IDs. Check each statement against the original. A valid ID does not establish entailment or the authenticity, relevance or currency of a source. Plain-text invented assertions may still pass. Outputs contain sensitive material and should stay local. Files are created exclusively with owner-only permissions on POSIX systems.

| Status | Interpretation |
| --- | --- |
| draft | All five roles passed format and reference checks. Advocate review still required. |
| research_needed | Format checks passed. One or more scope or source warnings remain. |
| incomplete | One or more roles failed checks. Exit code 2. Do not rely on the synthesis. |
| needs_evidence | No E extract supplied. Generation skipped. Exit code 2. |

Each invalid pass gets one retry by default. Only accepted passes are shared. A prompt over the token budget stops the run. Split or shorten the matter manually to preserve important evidence.

## Measure the effect on work quality

Use the same held-out record and preparation brief for each group. Remove author details and distinctive formatting before blinding. Keep the cases separate from training. Use a different output folder per matter. The coordinator prepares a file in this form.

```json
{
  "junior": {"minutes": 60, "text":"Anonymized submission one"},
  "assisted": {"minutes": 45, "text":"Anonymized submission two"},
  "experienced": {"minutes": 50, "text":"Anonymized submission three"}
}
```

```sh
python benchmark.py blind --input private/submissions.json --folder private/trial
python benchmark.py score --folder private/trial --input private/completed.json
```

Give each independent reviewer only the case, samples.json and blank.json. Keep private-key.json with the coordinator. Ask reviewers to fill in a separate copy of blank.json before revealing assignments. Score issue spotting, support from sources, factual discipline, strategy, counterarguments and clarity on a common scale. Use 0 for absent or unsound, 1 for major defects, 2 for partial, 3 for sound with minor revisions and 4 for strong. Count critical errors such as an invented authority or material factual misstatement separately. Do not let a high total hide a critical error. Repeat across matters and reviewers before drawing conclusions.
