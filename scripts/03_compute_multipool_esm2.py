#!/usr/bin/env python3
"""
03_compute_multipool_esm2.py

PhytoGuardDL v2.0 — 8x NVIDIA A100 Multi-GPU Parallel ESM-2 (650M) Extractor
============================================================================
Extracts 5,120-dimensional multi-pooling protein language model representations
for the expanded Stress & Defense 13-species dataset (`all_sequences_v2.faa`):
  - Mean pooling (1,280-D): global evolutionary & fold context
  - Max pooling  (1,280-D): prominent localized motifs (NB-ARC, Kinase, HSF, DREB, WRKY)
  - Std pooling  (1,280-D): conformational / sequence variation dynamics
  - Min pooling  (1,280-D): conserved hydrophobic core signatures

Supports checkpointing per GPU rank and seamless resume on DGX A100 clusters.
"""

import argparse
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.multiprocessing as mp


def parse_fasta(fasta_path: Path):
    seqs, hdr, parts = [], None, []
    with open(fasta_path, errors="replace") as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if hdr is not None:
                    seqs.append((hdr.split("|")[0], "".join(parts)))
                hdr, parts = line[1:], []
            elif line:
                parts.append(line)
        if hdr is not None:
            seqs.append((hdr.split("|")[0], "".join(parts)))
    return seqs


def gpu_worker(rank: int, world_size: int, all_seqs: list, args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    chunk_dir = Path(args.out) / "rank_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    rank_final = chunk_dir / f"rank_{rank}_final.npz"
    if rank_final.exists():
        print(f"[GPU {rank}] Already completed: {rank_final.name}")
        return

    import esm

    my_seqs = all_seqs[rank::world_size]
    print(f"[GPU {rank}] Loading {args.model} for {len(my_seqs):,} sequences...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(args.model)
    model = model.to(device).eval()
    if args.fp16:
        model = model.half()
    batch_converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers

    # Sort by length for minimal padding waste
    indexed = sorted(enumerate(my_seqs), key=lambda x: len(x[1][1]))
    out_emb = np.zeros((len(my_seqs), 5120), dtype=np.float32)
    out_ids = [s[0] for s in my_seqs]

    t0 = time.time()
    bs = args.batch
    with torch.no_grad():
        for i in range(0, len(indexed), bs):
            batch = indexed[i : i + bs]
            orig_idxs = [b[0] for b in batch]
            batch_data = [(b[1][0], b[1][1][: args.max_len]) for b in batch]
            _, _, tokens = batch_converter(batch_data)
            tokens = tokens.to(device, non_blocking=True)

            results = model(tokens, repr_layers=[repr_layer], return_contacts=False)
            reps = results["representations"][repr_layer].float()  # (B, L+2, 1280)

            for bi, orig_idx in enumerate(orig_idxs):
                seq_len = len(batch_data[bi][1])
                r = reps[bi, 1 : seq_len + 1, :]  # strip BOS/EOS
                mean_p = r.mean(dim=0)
                max_p = r.max(dim=0).values
                std_p = r.std(dim=0) if seq_len > 1 else torch.zeros_like(mean_p)
                min_p = r.min(dim=0).values
                vec = torch.cat([mean_p, max_p, std_p, min_p], dim=0)
                out_emb[orig_idx] = vec.cpu().numpy()

            if (i // bs) % 50 == 0 and i > 0:
                rate = i / (time.time() - t0)
                print(f"[GPU {rank}] {i:,}/{len(indexed):,} ({100*i/len(indexed):.1f}%) | {rate:.1f} seq/s")

    np.savez_compressed(rank_final, X=out_emb.astype(np.float16), seq_ids=np.array(out_ids))
    print(f"[GPU {rank}] Finished {len(my_seqs):,} sequences in {(time.time()-t0)/60:.1f} min.")


def merge_chunks(out_dir: Path, world_size: int, all_seqs: list):
    print("Merging GPU rank chunks into consolidated 5,120-D embedding matrix...")
    id_to_pos = {sid: idx for idx, (sid, _) in enumerate(all_seqs)}
    full_X = np.zeros((len(all_seqs), 5120), dtype=np.float16)
    for r in range(world_size):
        d = np.load(out_dir / f"rank_chunks/rank_{r}_final.npz", allow_pickle=True)
        for sid, vec in zip(d["seq_ids"], d["X"]):
            full_X[id_to_pos[str(sid)]] = vec
    np.save(out_dir / "esm2_v2_multipool_5120d.npy", full_X)
    np.save(out_dir / "seq_ids_v2.npy", np.array([s[0] for s in all_seqs]))
    print(f"Saved consolidated matrix: {full_X.shape} (float16) -> {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fasta", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="esm2_t33_650M_UR50D")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--max_len", type=int, default=1022)
    p.add_argument("--fp16", action="store_true", default=True)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_seqs = parse_fasta(Path(args.fasta))
    world_size = torch.cuda.device_count()
    print(f"Loaded {len(all_seqs):,} sequences | Detected {world_size} CUDA GPUs")
    if world_size == 0:
        raise RuntimeError("No CUDA GPUs detected. Run this script on the NVIDIA DGX A100 server.")

    mp.spawn(gpu_worker, args=(world_size, all_seqs, args), nprocs=world_size, join=True)
    merge_chunks(out_dir, world_size, all_seqs)


if __name__ == "__main__":
    main()
