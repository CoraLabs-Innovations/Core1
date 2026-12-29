# data

Everything here was written for this project, by hand or by our own programs. There is no text from other people's datasets.

| Folder | What it is | Used in |
|---|---|---|
| `development/` | 12 probability and decision questions for the first baseline | 001, 002 |
| `seed/` | 30 training examples and the record of their approval by the founder | 003 to 018 |
| `evaluation/` | 30 questions kept apart for comparing before and after | 004 to 017 |
| `generated/` | 280 generated probability questions for training and tuning, and the record of their approval. The 48 test questions are made by the program when it runs | 019 (also planned for 020, which was never run) |

The answers are worked out by program and checked by a second way of calculating. `python -m core1 validate-seeds` and `python -m core1 validate-evaluation` repeat these checks.

The public datasets used from 022 on are listed, with their licences, in [Models and data](../docs/models-and-data.md). They are not stored here. No licence for reusing the files in this folder has been chosen yet. The Apache License in the main folder covers the code only.
