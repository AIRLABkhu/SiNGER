# Pinned offline SiNGER projector replay

An opt-in mathematical example comparing the published [ICLR 2026 paper](https://openreview.net/forum?id=exjrxVc2yT) Eq. 16 to the released adapter's threshold-based selection rule. Uses the actual historical adapter and a separate analytical projector on deliberately constructed matrices, not trained teacher data.

Tested with CPU PyTorch 2.6.0, NumPy 2.2.5, PyYAML and Python 3.12. The frozen script checks its protocol and the precise source revision. From the repository root containing this example, create a temporary replay layout:

```sh
replay_root=$(mktemp -d)
mkdir -p "$replay_root/lanes/REPLAY"
cp examples/singer_projector_replay/{replay.py,PROTOCOL.md} "$replay_root/lanes/REPLAY/"
git worktree add --detach "$replay_root/upstream" 81e0644e683cbc635b9a440bc894b524220ba0e7
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -B "$replay_root/lanes/REPLAY/replay.py" > "$replay_root/replay.json"
```

Expected: three aligned cases and one conditional overfull case; 32 numerical checks, 12 negative controls and two padding demonstrations. In the constructed overfull example, the native residual norm is 0.04 versus 0.03 for the paper-rule projector. This is a bounded algebraic comparison, not a conclusion about actual teacher weights, trained model behavior or published performance. No model checkpoint, data download, training, or production code change.

AI assistance was used in experiment design, implementation and review.
