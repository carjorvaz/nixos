//! `ti-kv`: Paged DSA (`12L`, `BLOCK_SIZE = 16`, `Fp16`/`Q8`) + SWA (`30L`, `win = 512`)
//! KV allocator and `RadixPrefixTree` prefix reuse with LRU eviction.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

pub const KV_BLOCK_SIZE: usize = 16;
pub const MLA_ROW_F16_BYTES: usize = 576 * 2; // 1152 B/slot
pub const MLA_ROW_Q8_BYTES: usize = 512 + 16 + 128; // 656 B/slot

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    Fp16,
    Q8,
}

impl KvDtype {
    #[inline]
    pub const fn slot_bytes(self) -> usize {
        match self {
            Self::Fp16 => MLA_ROW_F16_BYTES,
            Self::Q8 => MLA_ROW_Q8_BYTES,
        }
    }

    #[inline]
    pub const fn is_q8(self) -> bool {
        matches!(self, Self::Q8)
    }
}

#[derive(Clone, Debug)]
pub struct PrefixMatch {
    pub matched_blocks: usize,
    pub cached_tokens: usize,
    pub block_ids: Vec<u32>,
    /// Per-16-token-block SWA snapshots `(logical_block_idx, n_swa_layers * 16 * slot_bytes)`
    /// for the trailing `min(matched_blocks, window / 16)` blocks.
    pub swa_blocks: Vec<(usize, Arc<Vec<u8>>)>,
}

#[derive(Default)]
struct RadixNode {
    children: HashMap<[i32; KV_BLOCK_SIZE], usize>,
    parent: Option<(usize, [i32; KV_BLOCK_SIZE])>,
    block_id: Option<u32>,
    last_used: u64,
    swa_block: Option<Arc<Vec<u8>>>,
}

/// Token-block (`BLOCK_SIZE = 16`) radix prefix tree for zero-recompute prompt prefix caching.
pub struct RadixPrefixTree {
    nodes: Vec<RadixNode>,
    clock: u64,
    block_to_node: HashMap<u32, usize>,
}

impl Default for RadixPrefixTree {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixPrefixTree {
    pub fn new() -> Self {
        Self {
            nodes: vec![RadixNode::default()],
            clock: 0,
            block_to_node: HashMap::new(),
        }
    }

    pub fn num_cached_blocks(&self) -> usize {
        self.block_to_node.len()
    }

    /// Match the longest cached prefix of 16-token blocks (`tokens` trimmed so >=1 token remains to run).
    /// When `require_swa` is true, clamps the match to a prefix whose trailing `<= win_blocks`
    /// all hold valid SWA ring snapshots so `d_swa_kv` never has stale slots.
    pub fn match_prefix(
        &mut self,
        tokens: &[i32],
        win_blocks: usize,
        require_swa: bool,
    ) -> PrefixMatch {
        if tokens.len() <= KV_BLOCK_SIZE {
            return PrefixMatch {
                matched_blocks: 0,
                cached_tokens: 0,
                block_ids: Vec::new(),
                swa_blocks: Vec::new(),
            };
        }
        // Always leave at least 1 trailing token so the forward pass produces next-token logits.
        let max_blocks = (tokens.len() - 1) / KV_BLOCK_SIZE;
        let mut cur = 0usize;
        let mut matched: Vec<(u32, Option<Arc<Vec<u8>>>)> = Vec::new();
        self.clock += 1;
        let now = self.clock;

        for b in 0..max_blocks {
            let mut key = [0i32; KV_BLOCK_SIZE];
            key.copy_from_slice(&tokens[b * KV_BLOCK_SIZE..(b + 1) * KV_BLOCK_SIZE]);
            let Some(&next) = self.nodes[cur].children.get(&key) else {
                break;
            };
            let Some(bid) = self.nodes[next].block_id else {
                break;
            };
            self.nodes[next].last_used = now;
            matched.push((bid, self.nodes[next].swa_block.clone()));
            cur = next;
        }

        let mut keep = matched.len();
        if require_swa {
            while keep > 0 {
                let tail_start = keep.saturating_sub(win_blocks.max(1));
                if matched[tail_start..keep]
                    .iter()
                    .all(|(_, swa)| swa.is_some())
                {
                    break;
                }
                keep -= 1;
            }
        }

        let tail_start = keep.saturating_sub(win_blocks.max(1));
        let mut swa_blocks = Vec::new();
        for b in tail_start..keep {
            if let Some(ref arc) = matched[b].1 {
                swa_blocks.push((b, Arc::clone(arc)));
            }
        }
        let block_ids: Vec<u32> = matched[..keep].iter().map(|&(bid, _)| bid).collect();
        PrefixMatch {
            matched_blocks: keep,
            cached_tokens: keep * KV_BLOCK_SIZE,
            block_ids,
            swa_blocks,
        }
    }

    /// Return logical block indices `b in 0..(tokens.len()/16)` that are missing from `radix` or lack `swa_block`.
    pub fn missing_swa_blocks(&self, tokens: &[i32]) -> Vec<usize> {
        let n_blk = tokens.len() / KV_BLOCK_SIZE;
        let mut missing = Vec::new();
        let mut cur = Some(0usize);
        for b in 0..n_blk {
            if let Some(c) = cur {
                let mut key = [0i32; KV_BLOCK_SIZE];
                key.copy_from_slice(&tokens[b * KV_BLOCK_SIZE..(b + 1) * KV_BLOCK_SIZE]);
                if let Some(&next) = self.nodes[c].children.get(&key) {
                    if self.nodes[next].block_id.is_some() {
                        if self.nodes[next].swa_block.is_none() {
                            missing.push(b);
                        }
                        cur = Some(next);
                        continue;
                    }
                }
            }
            cur = None;
            missing.push(b);
        }
        missing
    }

    /// Insert or update a sequence of full 16-token blocks and their per-block SWA snapshots.
    pub fn insert_prefix(
        &mut self,
        tokens: &[i32],
        block_ids: &[u32],
        swa_blocks: &[(usize, Arc<Vec<u8>>)],
    ) {
        let n_blk = (tokens.len() / KV_BLOCK_SIZE).min(block_ids.len());
        if n_blk == 0 {
            return;
        }
        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut node_path = Vec::with_capacity(n_blk);
        for b in 0..n_blk {
            let mut key = [0i32; KV_BLOCK_SIZE];
            key.copy_from_slice(&tokens[b * KV_BLOCK_SIZE..(b + 1) * KV_BLOCK_SIZE]);
            let next = if let Some(&ch) = self.nodes[cur].children.get(&key) {
                ch
            } else {
                let id = self.nodes.len();
                self.nodes.push(RadixNode {
                    children: HashMap::new(),
                    parent: Some((cur, key)),
                    block_id: None,
                    last_used: now,
                    swa_block: None,
                });
                self.nodes[cur].children.insert(key, id);
                id
            };
            if self.nodes[next].block_id.is_none() {
                self.nodes[next].block_id = Some(block_ids[b]);
                self.block_to_node.insert(block_ids[b], next);
            }
            self.nodes[next].last_used = now;
            node_path.push(next);
            cur = next;
        }
        for (b, arc) in swa_blocks {
            if *b < node_path.len() && self.nodes[node_path[*b]].swa_block.is_none() {
                self.nodes[node_path[*b]].swa_block = Some(Arc::clone(arc));
            }
        }
    }

    /// Evict the least-recently-used leaf block whose `block_id` has zero active references (`ref_counts[bid] == 0`).
    pub fn evict_lru_leaf(&mut self, ref_counts: &[u32]) -> Option<u32> {
        let mut victim_node: Option<usize> = None;
        let mut oldest = u64::MAX;
        for (&bid, &nid) in &self.block_to_node {
            let n = &self.nodes[nid];
            if n.children.is_empty()
                && n.block_id == Some(bid)
                && (bid as usize) < ref_counts.len()
                && ref_counts[bid as usize] == 0
                && n.last_used < oldest
            {
                oldest = n.last_used;
                victim_node = Some(nid);
            }
        }
        let nid = victim_node?;
        let bid = self.nodes[nid].block_id.take()?;
        self.block_to_node.remove(&bid);
        self.nodes[nid].swa_block = None;
        if let Some((parent_id, key)) = self.nodes[nid].parent.take() {
            self.nodes[parent_id].children.remove(&key);
        }
        Some(bid)
    }
}

/// Per-request KV state managed by `PagedKvPool`.
#[derive(Clone, Debug)]
pub struct SeqKvState {
    pub swa_ring_id: usize,
    pub seq_len: usize,
    pub block_table: Vec<u32>,
    pub cached_tokens: usize,
}

/// Hybrid KV pool: `DSA` paged block allocator (`12` sparse layers, `BLOCK_SIZE = 16`)
/// + `SWA` fixed ring allocator (`30` SWA layers, `window = 512`) + `RadixPrefixTree`.
pub struct PagedKvPool {
    pub is_swa: Vec<bool>,
    pub n_dsa_layers: usize,
    pub n_swa_layers: usize,
    pub window: usize,
    pub dtype: KvDtype,
    pub max_dsa_blocks: usize,
    pub max_swa_rings: usize,
    free_dsa_blocks: VecDeque<u32>,
    block_refs: Vec<u32>,
    free_swa_rings: VecDeque<usize>,
    pub radix: RadixPrefixTree,
    pub require_swa_snapshots: bool,
}

impl PagedKvPool {
    pub fn new(
        is_swa: Vec<bool>,
        window: usize,
        dtype: KvDtype,
        max_dsa_blocks: usize,
        max_swa_rings: usize,
    ) -> Self {
        let n_swa_layers = is_swa.iter().filter(|&&s| s).count();
        let n_dsa_layers = is_swa.len() - n_swa_layers;
        let free_dsa_blocks: VecDeque<u32> = (0..max_dsa_blocks as u32).collect();
        let block_refs = vec![0u32; max_dsa_blocks];
        let free_swa_rings: VecDeque<usize> = (0..max_swa_rings).collect();
        Self {
            is_swa,
            n_dsa_layers,
            n_swa_layers,
            window,
            dtype,
            max_dsa_blocks,
            max_swa_rings,
            free_dsa_blocks,
            block_refs,
            free_swa_rings,
            radix: RadixPrefixTree::new(),
            require_swa_snapshots: false,
        }
    }

    pub fn set_require_swa_snapshots(&mut self, require: bool) {
        self.require_swa_snapshots = require;
    }

    /// Total VRAM bytes needed for one DSA paged pool buffer + one SWA ring pool buffer across all layers.
    pub fn total_vram_bytes(&self) -> usize {
        let sb = self.dtype.slot_bytes();
        let dsa_bytes = self.n_dsa_layers * self.max_dsa_blocks * KV_BLOCK_SIZE * sb;
        let swa_bytes = self.n_swa_layers * self.max_swa_rings * self.window * sb;
        dsa_bytes + swa_bytes
    }

    pub fn free_dsa_blocks(&self) -> usize {
        self.free_dsa_blocks.len()
    }

    pub fn free_swa_rings(&self) -> usize {
        self.free_swa_rings.len()
    }

    fn alloc_one_dsa_block(&mut self) -> Result<u32, String> {
        if let Some(bid) = self.free_dsa_blocks.pop_front() {
            self.block_refs[bid as usize] = 1;
            return Ok(bid);
        }
        if let Some(evicted) = self.radix.evict_lru_leaf(&self.block_refs) {
            self.block_refs[evicted as usize] = 1;
            return Ok(evicted);
        }
        Err("PagedKvPool out of DSA blocks (even after LRU radix eviction)".to_string())
    }

    /// Allocate SWA ring + match radix prefix for a new sequence (`prompt_tokens`).
    pub fn allocate_seq(
        &mut self,
        prompt_tokens: &[i32],
    ) -> Result<(SeqKvState, Vec<(usize, Arc<Vec<u8>>)>), String> {
        let swa_ring_id = self
            .free_swa_rings
            .pop_front()
            .ok_or_else(|| "PagedKvPool out of SWA rings".to_string())?;

        let win_blocks = (self.window / KV_BLOCK_SIZE).max(1);
        let pm = self
            .radix
            .match_prefix(prompt_tokens, win_blocks, self.require_swa_snapshots);
        let mut block_table = Vec::new();
        for &bid in &pm.block_ids {
            if (bid as usize) < self.block_refs.len() {
                self.block_refs[bid as usize] += 1;
                block_table.push(bid);
            }
        }
        let seq_len = pm.cached_tokens;
        Ok((
            SeqKvState {
                swa_ring_id,
                seq_len,
                block_table,
                cached_tokens: pm.cached_tokens,
            },
            pm.swa_blocks,
        ))
    }

    /// Reserve DSA blocks needed to advance `seq` from `seq.seq_len` to `seq.seq_len + add_tokens`,
    /// returning the DSA physical slot ID for each newly written position.
    pub fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        let orig_blocks = seq.block_table.len();
        let mut slots = Vec::with_capacity(add_tokens);
        for off in 0..add_tokens {
            let pos = seq.seq_len + off;
            let blk_idx = pos / KV_BLOCK_SIZE;
            if blk_idx >= seq.block_table.len() {
                match self.alloc_one_dsa_block() {
                    Ok(bid) => seq.block_table.push(bid),
                    Err(e) => {
                        while seq.block_table.len() > orig_blocks {
                            if let Some(bid) = seq.block_table.pop() {
                                let idx = bid as usize;
                                if idx < self.block_refs.len() && self.block_refs[idx] > 0 {
                                    self.block_refs[idx] -= 1;
                                    if self.block_refs[idx] == 0
                                        && !self.radix.block_to_node.contains_key(&bid)
                                    {
                                        self.free_dsa_blocks.push_back(bid);
                                    }
                                }
                            }
                        }
                        return Err(e);
                    }
                }
            }
            let dsa_slot = (seq.block_table[blk_idx] as usize) * KV_BLOCK_SIZE + (pos % KV_BLOCK_SIZE);
            let swa_slot = seq.swa_ring_id * self.window + (pos % self.window);
            slots.push((dsa_slot, swa_slot));
        }
        seq.seq_len += add_tokens;
        Ok(slots)
    }

    /// Commit completed sequence blocks into the radix prefix tree with per-block SWA snapshots.
    pub fn commit_prefix(
        &mut self,
        seq: &SeqKvState,
        full_tokens: &[i32],
        swa_blocks: &[(usize, Arc<Vec<u8>>)],
    ) {
        let n_full = (full_tokens.len() / KV_BLOCK_SIZE).min(seq.block_table.len());
        if n_full > 0 {
            self.radix.insert_prefix(
                &full_tokens[..n_full * KV_BLOCK_SIZE],
                &seq.block_table[..n_full],
                swa_blocks,
            );
        }
    }

    /// Truncate `seq` back to `new_seq_len` (used on speculative decode rejection rollback),
    /// immediately reclaiming uncached tail DSA blocks above `ceil(new_seq_len / 16)`.
    pub fn rollback_seq(&mut self, seq: &mut SeqKvState, new_seq_len: usize) {
        if new_seq_len >= seq.seq_len {
            return;
        }
        seq.seq_len = new_seq_len;
        let keep_blocks = (new_seq_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        while seq.block_table.len() > keep_blocks {
            if let Some(bid) = seq.block_table.pop() {
                let idx = bid as usize;
                if idx < self.block_refs.len() && self.block_refs[idx] > 0 {
                    self.block_refs[idx] -= 1;
                    if self.block_refs[idx] == 0 && !self.radix.block_to_node.contains_key(&bid) {
                        self.free_dsa_blocks.push_back(bid);
                    }
                }
            }
        }
    }

    /// Release sequence references; blocks still referenced in `radix` stay alive with `ref_count == 0`
    /// until evicted via LRU, while uncached tail blocks return to `free_dsa_blocks` immediately.
    pub fn free_seq(&mut self, seq: SeqKvState) {
        self.free_swa_rings.push_back(seq.swa_ring_id);
        for bid in seq.block_table {
            let idx = bid as usize;
            if idx < self.block_refs.len() && self.block_refs[idx] > 0 {
                self.block_refs[idx] -= 1;
                if self.block_refs[idx] == 0 && !self.radix.block_to_node.contains_key(&bid) {
                    self.free_dsa_blocks.push_back(bid);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_is_swa() -> Vec<bool> {
        let sparse = [0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
        (0..42).map(|l| !sparse.contains(&l)).collect()
    }

    #[test]
    fn paged_kv_radix_reuse_and_lru_eviction() {
        let is_swa = test_is_swa();
        let mut pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, 6, 4);
        assert_eq!(pool.n_dsa_layers, 12);
        assert_eq!(pool.n_swa_layers, 30);

        // Sequence A: 40 tokens -> reserves 3 blocks (0..31 committed, 32..39 partial)
        let prompt_a: Vec<i32> = (100..140).collect();
        let (mut seq_a, _) = pool.allocate_seq(&prompt_a).unwrap();
        assert_eq!(seq_a.cached_tokens, 0);
        let slots_a = pool.reserve_positions(&mut seq_a, prompt_a.len()).unwrap();
        assert_eq!(slots_a.len(), 40);
        assert_eq!(seq_a.block_table.len(), 3);
        pool.commit_prefix(&seq_a, &prompt_a, &[]);
        pool.free_seq(seq_a);
        // Partial block 2 (uncached) returned -> 4 free blocks (blocks 0,1 cached in radix)
        assert_eq!(pool.free_dsa_blocks(), 4);

        // Sequence B sharing first 32 tokens hits radix cache!
        let mut prompt_b = prompt_a[..35].to_vec();
        prompt_b.extend(200..210);
        let (mut seq_b, _) = pool.allocate_seq(&prompt_b).unwrap();
        assert_eq!(seq_b.cached_tokens, 32);
        assert_eq!(seq_b.block_table.len(), 2);
        let rem_slots = pool.reserve_positions(&mut seq_b, prompt_b.len() - 32).unwrap();
        assert_eq!(rem_slots.len(), 13);
        pool.free_seq(seq_b);

        // Exhaust free blocks and ensure LRU eviction reclaims cached radix blocks cleanly
        let prompt_c: Vec<i32> = (1000..1080).collect(); // 5 blocks
        let (mut seq_c, _) = pool.allocate_seq(&prompt_c).unwrap();
        let slots_c = pool.reserve_positions(&mut seq_c, prompt_c.len()).unwrap();
        assert_eq!(slots_c.len(), 80);
        assert_eq!(seq_c.block_table.len(), 5);
        pool.free_seq(seq_c);
        assert_eq!(pool.free_dsa_blocks() + pool.radix.num_cached_blocks(), 6);
    }

    #[test]
    fn partial_prefix_hit_restores_per_block_swa_and_guards_missing() {
        let is_swa = test_is_swa();
        let mut pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, 16, 4);
        pool.set_require_swa_snapshots(true);

        // Commit 64 tokens (4 blocks) incrementally: blocks 0, 1, 2 have SWA snapshots; simulate block 3 missing
        let prompt_a: Vec<i32> = (0..64).collect();
        let (mut seq_a, _) = pool.allocate_seq(&prompt_a).unwrap();
        pool.reserve_positions(&mut seq_a, 64).unwrap();
        let mut snaps = Vec::new();
        for b in 0..3 {
            snaps.push((b, Arc::new(vec![(b + 1) as u8; 32])));
        }
        pool.commit_prefix(&seq_a, &prompt_a, &snaps);
        pool.free_seq(seq_a);

        // Shorter shared prefix (35 tokens -> 2 blocks) MUST return both block 0 and block 1 SWA blobs
        let mut short_follow = prompt_a[..35].to_vec();
        short_follow.push(999);
        let (seq_b, swa_b) = pool.allocate_seq(&short_follow).unwrap();
        assert_eq!(seq_b.cached_tokens, 32);
        assert_eq!(swa_b.len(), 2);
        assert_eq!(swa_b[0].0, 0);
        assert_eq!(swa_b[0].1[0], 1);
        assert_eq!(swa_b[1].0, 1);
        assert_eq!(swa_b[1].1[0], 2);
        pool.free_seq(seq_b);

        // Full 64-token + 1 prompt shares 4 blocks, but block 3 lacks SWA snapshot -> clamped safely to 3 blocks (48 tokens)!
        let mut long_follow = prompt_a.clone();
        long_follow.push(777);
        let (seq_c, swa_c) = pool.allocate_seq(&long_follow).unwrap();
        assert_eq!(seq_c.cached_tokens, 48);
        assert_eq!(swa_c.len(), 3);
        pool.free_seq(seq_c);
    }

    #[test]
    fn rollback_seq_reclaims_rejected_draft_tail_blocks() {
        let is_swa = test_is_swa();
        let mut pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, 8, 2);
        let prompt: Vec<i32> = (0..15).collect();
        let (mut seq, _) = pool.allocate_seq(&prompt).unwrap();
        pool.reserve_positions(&mut seq, 15).unwrap();
        assert_eq!(seq.block_table.len(), 1);
        assert_eq!(pool.free_dsa_blocks(), 7);

        // Speculatively reserve 1 + 7 = 8 positions (crosses block boundary 15 -> 23 -> 2 blocks)
        let slots = pool.reserve_positions(&mut seq, 8).unwrap();
        assert_eq!(slots.len(), 8);
        assert_eq!(seq.seq_len, 23);
        assert_eq!(seq.block_table.len(), 2);
        assert_eq!(pool.free_dsa_blocks(), 6);

        // Accept 0 draft tokens (+1 target token -> seq_len = 16 -> 1 block -> tail block freed!)
        pool.rollback_seq(&mut seq, 16);
        assert_eq!(seq.seq_len, 16);
        assert_eq!(seq.block_table.len(), 1);
        assert_eq!(pool.free_dsa_blocks(), 7);

        pool.free_seq(seq);
        assert_eq!(pool.free_dsa_blocks(), 8);
    }

    #[test]
    fn concurrent_duplicate_prefix_commit_and_evict() {
        let is_swa = test_is_swa();
        let mut pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, 6, 4);
        let prompt: Vec<i32> = (1..=32).collect();

        // Two concurrent requests start with cold prefix and write duplicate blocks for identical tokens.
        let (mut seq1, _) = pool.allocate_seq(&prompt).unwrap();
        let (mut seq2, _) = pool.allocate_seq(&prompt).unwrap();
        pool.reserve_positions(&mut seq1, 32).unwrap();
        pool.reserve_positions(&mut seq2, 32).unwrap();
        assert_eq!(pool.free_dsa_blocks(), 2);

        pool.commit_prefix(&seq1, &prompt, &[]);
        pool.commit_prefix(&seq2, &prompt, &[]);
        pool.free_seq(seq1);
        pool.free_seq(seq2);
        assert_eq!(pool.free_dsa_blocks(), 4);
        assert_eq!(pool.radix.num_cached_blocks(), 2);

        // Full 6-block (96-token) fresh sequence must evict both cached blocks without ghost leakage.
        let fresh: Vec<i32> = (1000..1096).collect();
        let (mut seq3, _) = pool.allocate_seq(&fresh).unwrap();
        let slots = pool.reserve_positions(&mut seq3, 96).unwrap();
        assert_eq!(slots.len(), 96);
        assert_eq!(pool.free_dsa_blocks(), 0);
        assert_eq!(pool.radix.num_cached_blocks(), 0);

        // Overflowing beyond pool capacity must cleanly fail atomically without leaking blocks.
        assert!(pool.reserve_positions(&mut seq3, 16).is_err());
        pool.free_seq(seq3);
        assert_eq!(pool.free_dsa_blocks(), 6);
    }
}
