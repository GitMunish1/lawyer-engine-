# P3 • Indian legal reasoning pilot

[11 matters](matters.json) pair **fictional evidence and model-authored strategies** with short paraphrases of 11 Supreme Court decisions or orders from 2024. No client files or submissions from real advocates are included. Read each decision via its source URL and pinpoint. All examples are in English. The scenario date is the decision date for this historical exercise. It does not establish present validity or full applicability.

The seven training matters address counting disputed ballots, demolition notice exceptions, prison records, mineral taxation, legislative privilege, minority institutions and recruitment. Validation covers procedural posture and disability assessment. Testing covers investigative remedies and sub-classification evidence. This small public set cannot establish all-India performance. Keep a fresh confidential test set for deployment decisions.

## Build the dataset

Run from the repository root with Python 3.12. No model download is needed.

```sh
python -m unittest -v test_dataset test_mentor test_benchmark
python dataset.py --output runs/p3
```

A new directory contains research-train.jsonl (35 rows), research-validation.jsonl (10), research-test.jsonl (10) and manifest.json. Each matter yields five trainer-compatible examples in analyst, researcher, advocate, opponent and reviewer order. Earlier answers are provided as context during training. For realistic evaluation run mentor.py on the held-out case alone and score predictions without reference answers. Never concatenate the three splits.

The manifest maps each five-row group in split order to its record ID and content digest. Exact duplicate checks cover sources, questions and evidence. A person must still check related litigation, near-duplicates and leakage through pretraining.

To repeat the PDF checks, save the 11 linked official PDFs under their original filenames and run the following with pdftotext installed.

```sh
python dataset.py --pdf-dir private/pdfs --output runs/audit
```

The pilot build checked the SHA-256 and short text anchor for all 11 PDFs. These checks detect changes to files and locate passages. They cannot determine whether every claim follows from a judgment. No complete opinions are redistributed.

## Practitioner review

All records start unreviewed. The research export exercises formatting and can be used to inspect model behaviour. Keep private corrections and approvals outside this public repository. Verify the factual distinctions, adverse arguments, authority, majority or separate opinion, scope, remedy and data-use permissions before approving a matter. The examples do not represent documented strategies used by actual counsel.

For corrections, copy matters.json to private/matters.json and build with --input private/matters.json. Obtain each approved record's sha256 from the resulting manifest. Save an independent reviewer log in private/approvals.json keyed by matter ID. Each value contains the record sha256, a reviewer identifier and an approved boolean. The reviewer log is an attestation, not authentication. Never fabricate approval.

```sh
python dataset.py --input private/matters.json --approvals private/approvals.json --pdf-dir private/pdfs --output runs/reviewed
```

Only approved rows are included and their original splits are retained. Changes invalidate the digest. No approved training file is produced without at least one matching training approval. No 9B weights were updated in this phase.
