# ArthaQuant AgentEval report

- Generated: 2026-12-29T09:49:00.878313+00:00
- Corpus chunks: 12
- Eval cases: 12
- Baseline config: hybrid-strict-v1

## Aggregate scores

| config | faithfulness | citation_precision | citation_recall | numerical_grounding_accuracy | answer_relevance |
|---|---|---|---|---|---|
| hybrid-strict-v1 | 1.0000 | 0.5833 | 1.0000 | 1.0000 | 0.3872 |
| hybrid-loose-v2 | 1.0000 | 0.5417 | 1.0000 | 1.0000 | 0.4147 |

## Regression drift vs baseline

| config | faithfulness | citation_precision | citation_recall | numerical_grounding_accuracy | answer_relevance |
|---|---|---|---|---|---|
| hybrid-strict-v1 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| hybrid-loose-v2 | +0.0000 | -0.0417 | +0.0000 | +0.0000 | +0.0275 |

## Cases: hybrid-strict-v1

| case | grounded | faithfulness | citation_precision | citation_recall | numerical_grounding_accuracy | answer_relevance |
|---|---|---|---|---|---|---|
| TCS.NS-Q1FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.4628 |
| TCS.NS-Q4FY25 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.1932 |
| INFY.NS-Q1FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.2305 |
| INFY.NS-Q2FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.2305 |
| RELIANCE.NS-Q1FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.4659 |
| RELIANCE.NS-Q2FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.4659 |
| HDFCBANK.NS-Q1FY26 | True | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5719 |
| HDFCBANK.NS-Q3FY26 | True | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5033 |
| AAPL-Q3FY25 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.4126 |
| AAPL-Q4FY25 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.3774 |
| MSFT-Q1FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.3683 |
| MSFT-Q4FY25 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.3638 |

## Cases: hybrid-loose-v2

| case | grounded | faithfulness | citation_precision | citation_recall | numerical_grounding_accuracy | answer_relevance |
|---|---|---|---|---|---|---|
| TCS.NS-Q1FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.4159 |
| TCS.NS-Q4FY25 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.3303 |
| INFY.NS-Q1FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.2942 |
| INFY.NS-Q2FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.2942 |
| RELIANCE.NS-Q1FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.4659 |
| RELIANCE.NS-Q2FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.4659 |
| HDFCBANK.NS-Q1FY26 | True | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5570 |
| HDFCBANK.NS-Q3FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.5045 |
| AAPL-Q3FY25 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.4441 |
| AAPL-Q4FY25 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.4282 |
| MSFT-Q1FY26 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.3871 |
| MSFT-Q4FY25 | True | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.3887 |
