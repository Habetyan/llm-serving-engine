"""Paged KV cache and the block manager that hands out its blocks.

Memory layout: for each layer one key tensor and one value tensor of shape [n_kv_heads, num_blocks * block_size,
head_dim]. Head-major, so keys gathered for a batch come out as [heads, batch, length, dim], the order the attention
matmuls want, without a reordering copy. A sequence owns a list of block ids (its block table); token at position p lives in slot
block_table[p // block_size] * block_size + p % block_size.

Prefix caching: when a block is completely filled with computed tokens, it is registered under a hash of its tokens
and of everything before it. A new sequence whose prompt starts with the same tokens reuses those blocks instead of
recomputing them. Freed blocks keep their hash until the block is handed out again, so a later identical prompt can
still hit (least recently freed blocks are reused first).
"""
from collections import OrderedDict

import torch


class KVCache:
    def __init__(self, cfg, num_blocks, block_size, device='cuda', dtype=torch.bfloat16):
        self.num_blocks, self.block_size = num_blocks, block_size
        shape = (cfg.num_key_value_heads, num_blocks * block_size, cfg.head_dim)
        self.k = [torch.empty(shape, device=device, dtype=dtype) for _ in range(cfg.num_hidden_layers)]
        self.v = [torch.empty(shape, device=device, dtype=dtype) for _ in range(cfg.num_hidden_layers)]

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


class BlockManager:
    def __init__(self, num_blocks, block_size, prefix_caching=False):
        self.block_size = block_size
        self.prefix_caching = prefix_caching
        self.ref = [0] * num_blocks
        self.free = OrderedDict((i, None) for i in range(num_blocks))   # insertion order = reuse order
        self.hash_to_block = {}
        self.block_hash = [None] * num_blocks
        self.hits = self.lookups = 0

    def num_free(self):
        return len(self.free)

    def _take(self):
        b, _ = self.free.popitem(last=False)
        h = self.block_hash[b]
        if h is not None:                       # the block is overwritten: forget what it held
            if self.hash_to_block.get(h) == b:
                del self.hash_to_block[h]
            self.block_hash[b] = None
        self.ref[b] = 1
        return b

    def blocks_needed(self, seq, upto_tokens):
        return max(0, -(-upto_tokens // self.block_size) - len(seq.blocks))

    def ensure(self, seq, upto_tokens):
        """Give seq enough blocks to hold upto_tokens tokens. False (and no change) if there is not enough room."""
        need = self.blocks_needed(seq, upto_tokens)
        if need > len(self.free):
            return False
        for _ in range(need):
            seq.blocks.append(self._take())
        return True

    def release(self, seq):
        for b in seq.blocks:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free[b] = None
        seq.blocks = []
        seq.hashed_blocks = 0
        seq.block_hashes = []

    # ---------------------------------------------------------------- prefix caching
    def _chain_hash(self, parent, tokens):
        return hash((parent, tuple(tokens)))

    def match_prefix(self, seq):
        """Before a waiting sequence first runs: reuse cached blocks for the longest matching prompt prefix.
        Stops before the block holding the last prompt token, so that token is always computed (its logits are
        needed) and new tokens never go into a shared block."""
        if not self.prefix_caching or seq.blocks:
            return 0
        bs = self.block_size
        usable = (len(seq.prompt_ids) - 1) // bs
        parent = None
        for i in range(usable):
            h = self._chain_hash(parent, seq.prompt_ids[i * bs:(i + 1) * bs])
            self.lookups += 1
            b = self.hash_to_block.get(h)
            if b is None:
                break
            self.hits += 1
            if self.ref[b] == 0:
                del self.free[b]
            self.ref[b] += 1
            seq.blocks.append(b)
            seq.block_hashes.append(h)
            parent = h
        seq.hashed_blocks = len(seq.blocks)
        seq.num_computed = len(seq.blocks) * bs
        seq.num_cached_tokens = seq.num_computed
        return seq.num_computed

    def register_full_blocks(self, seq):
        if not self.prefix_caching:
            return
        bs = self.block_size
        full = seq.num_computed // bs
        while seq.hashed_blocks < full:
            i = seq.hashed_blocks
            parent = seq.block_hashes[-1] if seq.block_hashes else None
            h = self._chain_hash(parent, seq.all_ids[i * bs:(i + 1) * bs])
            seq.block_hashes.append(h)
            b = seq.blocks[i]
            if h not in self.hash_to_block:
                self.hash_to_block[h] = b
                self.block_hash[b] = h
            seq.hashed_blocks += 1
