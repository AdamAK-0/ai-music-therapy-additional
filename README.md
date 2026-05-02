# AI Music Therapy Additional Training

This folder contains Colab-ready experiments that are separate from the deployed
`ai-music-therapy-server2` project.

## Notebook

- `stream_v3_loss_reduction_colab.ipynb`
- `stream_v5_augmented_colab.ipynb`
- `stream_v6_high_ceiling_colab.ipynb`

The notebook trains a stronger real-time stream model candidate named
`stream_v4_colab` and evaluates it against the current `stream_v3` checkpoint.

It is designed for Google Colab with GPU runtime:

1. Clone `ai-music-therapy-server2`.
2. Download the processed EMOPIA/AILabs co-representation dataset.
3. Build a larger sliding-window note dataset while splitting by song first.
4. Pretrain on AILabs.
5. Fine-tune on EMOPIA.
6. Evaluate held-out test cross-entropy, perplexity, top-1, and top-5.
7. Generate MIDI samples for each emotion.
8. Save a zipped model artifact that can later be copied into `models/`.

The main metric for minimizing Stream V3 loss is held-out total cross-entropy
over pitch, duration, and velocity. Top-5 accuracy and perplexity are included
because music has many valid next-note continuations.

## Next Experiment

`stream_v5_augmented_colab.ipynb` tries to improve beyond the downloaded
`stream_v4_colab` artifact. It adds EMOPIA pitch-transposition augmentation,
lower fine-tuning learning rates, stronger regularization, and a direct
comparison against both the current server `stream_v3` and the uploaded
`stream_v4_colab` zip when available.

`stream_v6_high_ceiling_colab.ipynb` is the more ambitious run. It uses
dynamic training windows, train-only random transposition, optional V5
warm-start refinement, and a larger causal Transformer-GRU model. It compares
against uploaded V4/V5 artifacts and only promotes V6 if held-out test metrics
actually improve.
