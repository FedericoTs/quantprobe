"""quantprobe - probe-then-quantize for LLMs on commodity hardware.

Fifteen commands, all grounded in measured laws (see LAWS.md in the repo); `quantprobe --help`
lists them. The core three:
  quantprobe plan   - evaluate every bit/tier placement for a model on your machine, predict tok/s (Law 4)
  quantprobe probe  - measure a GGUF's depth-fragility curve, emit the depth-aware recipe (Law 3)
  quantprobe auto   - model in, running setup out: the optimizer picks the bits, the closest quant
                      is fetched, and the run command is printed

Every constant in `plan` is fitted from measurements published in the repo, including two
pre-registered hardware predictions confirmed within 8%.
"""

__version__ = "1.40.0"
