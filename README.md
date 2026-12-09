# Autoregressive Repetition Loops in Digit Copying

Llama 3.2 Instruct 3B started with `000` on none of 9,000 digit-copy prompts. After eight supplied copies on prompts selected for 1B loops, it reached the rollout cap on 28 of 35.

[Paper](paper/paper.pdf) · [Results](evidence/paper.json) · [Reproduce](REPRODUCE.md) · [Native adapter](https://huggingface.co/jrderez24/Llama-3.2-1B-Instruct-numeric-copy-native) · [Digit adapter](https://huggingface.co/jrderez24/Llama-3.2-1B-Instruct-numeric-copy-digit)

## Replay one prompt

Install CUDA PyTorch for your GPU and obtain access to Llama 3.2 Instruct. The demo uses BF16 CUDA and the pinned 1B revision.

```bash
python -m pip install -e .
hf download jrderez24/Llama-3.2-1B-Instruct-numeric-copy-native --local-dir runs/adapters/native
hf download jrderez24/Llama-3.2-1B-Instruct-numeric-copy-digit --local-dir runs/adapters/digit
python -m scripts.adapter_demo --adapters-dir runs/adapters
```

After one supplied `000`, frozen, native-target, and digit-target 1B produced 47, 1, and 0 additional leading copies on the [archived example](data/loop-example.json). A BF16 replay on an RTX 5070 Laptop GPU matched all three token traces exactly.

**Built with Llama.**
