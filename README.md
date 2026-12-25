# Compressing BERT for named entity recognition

[Experiment notebook](nlp-hw3.ipynb) · [Report in Russian](report.pdf)

How much accuracy does BERT retain when the model has to fit within 20 million parameters? The starting point for this comparison was `bert-base-cased` fine-tuned on CoNLL-2003. With its token classification head, the model had nearly 108 million parameters.

One detail mattered throughout the experiments. CoNLL-2003 assigns a label to each word, while BERT can split a word into several tokens. When a word begins an entity, the first token keeps the `B-` tag and subsequent tokens receive the corresponding `I-` tag. Special tokens are excluded from scoring.

## Results on the CoNLL-2003 test set

| Model | Parameters (millions) | Entity-level micro-F1 |
| --- | ---: | ---: |
| Fine-tuned BERT | 107.73 | 90.43% |
| BERT with a factorized embedding matrix | 87.36 | 86.31% |
| Distilled student | 18.16 | 73.70% |
| Model with factorized intermediate layers | 15.18 | 72.98% |
| Model with shared layer weights | 10.35 | 65.67% |

The distilled student achieved the highest F1 among the models that met the size limit. The model with factorized intermediate layers came within **0.72 percentage points** of that score while using nearly three million fewer parameters.

The table summarizes the saved evaluations from Tasks 2–6. Each run used `seqeval` to compute entity-level micro-F1 on the same test split. Training in Task 4 stopped manually, so the distillation score reflects the student at the point of interruption. The report discusses how the choice of architecture and weight initialization affected training.

## Notebook and data

The notebook comes from Assignment 3 of *Deep Learning for Text Data* at HSE University's Faculty of Computer Science. It includes the original tasks, code and saved results. The GitHub copy omits links to personal Weights & Biases runs.

The experiments use PyTorch, Transformers, Datasets, Accelerate, Hugging Face Hub, NumPy and seqeval. The data come from `eriktks/conll2003`. The first example calls `align_labels_with_tokens` before its definition appears in the notebook. A fresh session requires the label mappings and function definition to run before that example. Training can run without Weights & Biases by setting `report_to="none"` in the Trainer arguments and skipping the logging cells.
