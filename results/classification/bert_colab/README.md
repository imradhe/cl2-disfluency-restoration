# BERT training on Colab

The full-corpus BERT fine-tuning is **complete**: all twenty fits (ten conversation-separated folds, binary
and ten-class tasks, two epochs each) over all 3,085,832 lexical examples. Final tables are in
[the results report](../../../reports/bert_finetuning_results.md) and in `comparison.csv` and `per_class.csv`.

- [Colab notebook](https://colab.research.google.com/drive/1GoAW49oGxYgYWhQbmgBqS-WXo_iYrRpa)
- [Live progress](https://drive.google.com/file/d/1RoNT_yAbUdghG80Fnkuno143xrK_Lwca/view)
- [Reports and final results](https://drive.google.com/drive/folders/1nfzxa7MxWEuY9ekGBj3P8X05yDv_ImV0)

Each fold started from pretrained BERT, resuming from Colab checkpoints after restarts. The interrupted Mac run and its first binary-fold score are preserved separately; they are not combined into the Colab cross-validation average.
