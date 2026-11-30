use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

pub const KV_BLOCK_SIZE: usize = 16;
pub const MLA_ROW_F16_BYTES: usize = 576 * 2;
pub const MLA_ROW_Q8_BYTES: usize = 512 + 16 + 128;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvBlockState {
    Free,
    Active { refs: u32, cached: bool },
    CachedIdle,
}

#[derive(Clone, Debug)]
pub struct PrefixMatch {
    pub matched_blocks: usize,
    pub cached_tokens: usize,
    pub block_ids: Vec<u32>,
    pub swa_blocks: Vec<(usize, Arc<Vec<u8>>)>,
}

#[derive(Default)]
struct RadixNode {
    children: BTreeMap<[i32; KV_BLOCK_SIZE], usize>,
    parent: Option<(usize, [i32; KV_BLOCK_SIZE])>,
    block_id: Option<u32>,
    last_used: u64,
    swa_block: Option<Arc<Vec<u8>>>,
}

pub struct RadixPrefixTree {
    nodes: Vec<RadixNode>,
    clock: u64,
    block_to_node: BTreeMap<u32, usize>,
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
            block_to_node: BTreeMap::new(),
        }
    }

    pub fn num_cached_blocks(&self) -> usize {
        self.block_to_node.len()
    }

    pub fn contains_block(&self, bid: u32) -> bool {
        self.block_to_node.contains_key(&bid)
    }

    pub fn cached_block_ids(&self) -> Vec<u32> {
        self.block_to_node.keys().copied().collect()
    }

    pub fn check_invariants(&self, ref_counts: &[u32]) -> Result<(), String> {
        if self.nodes.is_empty() {
            return Err("radix tree missing root node".to_string());
        }
        if self.nodes[0].block_id.is_some() || self.nodes[0].parent.is_some() {
            return Err("radix root node must have no block_id and no parent".to_string());
        }
        let mut reachable = BTreeSet::new();
        let mut stack = vec![0usize];
        while let Some(nid) = stack.pop() {
            if !reachable.insert(nid) {
                return Err(format!("cycle detected in radix tree at node {nid}"));
            }
            let node = &self.nodes[nid];
            for (key, &child_id) in &node.children {
                if child_id == 0 || child_id >= self.nodes.len() {
                    return Err(format!("invalid child node id {child_id} under parent {nid}"));
                }
                let child = &self.nodes[child_id];
                if child.parent.as_ref() != Some(&(nid, *key)) {
                    return Err(format!("mismatched parent backlink for child {child_id}"));
                }
                let Some(bid) = child.block_id else {
                    return Err(format!("reachable non-root node {child_id} missing block_id"));
                };
                if (bid as usize) >= ref_counts.len() {
                    return Err(format!(
                        "radix block {bid} out of range for ref_counts len {}",
                        ref_counts.len()
                    ));
                }
                if self.block_to_node.get(&bid) != Some(&child_id) {
                    return Err(format!(
                        "block_to_node mismatch for block {bid}: expected node {child_id}"
                    ));
                }
                stack.push(child_id);
            }
        }
        let non_root_reachable = reachable.len().saturating_sub(1);
        if non_root_reachable != self.block_to_node.len() {
            return Err(format!(
                "radix reachable count {non_root_reachable} != block_to_node len {}",
                self.block_to_node.len()
            ));
        }
        for (&bid, &nid) in &self.block_to_node {
            if nid == 0 || nid >= self.nodes.len() || !reachable.contains(&nid) {
                return Err(format!("block_to_node entry ({bid} -> {nid}) not reachable"));
            }
            if (bid as usize) >= ref_counts.len() {
                return Err(format!("block_to_node block {bid} out of range"));
            }
            if self.nodes[nid].block_id != Some(bid) {
                return Err(format!("node {nid} block_id mismatch for {bid}"));
            }
        }
        Ok(())
    }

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
                let bid = block_ids[b];
                if self.block_to_node.contains_key(&bid) {
                    break;
                }
                let id = self.nodes.len();
                self.nodes.push(RadixNode {
                    children: BTreeMap::new(),
                    parent: Some((cur, key)),
                    block_id: Some(bid),
                    last_used: now,
                    swa_block: None,
                });
                self.nodes[cur].children.insert(key, id);
                self.block_to_node.insert(bid, id);
                id
            };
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
        let removed_map = self.block_to_node.remove(&bid);
        assert_eq!(removed_map, Some(nid));
        self.nodes[nid].swa_block = None;
        if let Some((parent_id, key)) = self.nodes[nid].parent.take() {
            let removed_child = self.nodes[parent_id].children.remove(&key);
            assert_eq!(removed_child, Some(nid));
        }
        Some(bid)
    }
}

#[derive(Clone, Debug)]
pub struct SeqKvState {
    pub swa_ring_id: usize,
    pub seq_len: usize,
    pub block_table: Vec<u32>,
    pub cached_tokens: usize,
}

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
        assert!(window > 0, "kv window must be > 0");
        assert!(
            max_dsa_blocks <= u32::MAX as usize,
            "max_dsa_blocks exceeds u32::MAX"
        );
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

    pub fn ref_counts(&self) -> &[u32] {
        &self.block_refs
    }

    pub fn free_dsa_block_ids(&self) -> Vec<u32> {
        self.free_dsa_blocks.iter().copied().collect()
    }

    pub fn block_ref_count(&self, bid: u32) -> u32 {
        self.block_refs.get(bid as usize).copied().unwrap_or(0)
    }

    pub fn block_state(&self, bid: u32) -> Option<KvBlockState> {
        let refs = *self.block_refs.get(bid as usize)?;
        let cached = self.radix.contains_block(bid);
        if refs > 0 {
            Some(KvBlockState::Active { refs, cached })
        } else if cached {
            Some(KvBlockState::CachedIdle)
        } else {
            Some(KvBlockState::Free)
        }
    }

    pub fn active_dsa_blocks(&self) -> usize {
        self.block_refs.iter().filter(|&&r| r > 0).count()
    }

    pub fn cached_idle_dsa_blocks(&self) -> usize {
        self.radix
            .block_to_node
            .keys()
            .filter(|&&bid| self.block_refs.get(bid as usize).copied().unwrap_or(0) == 0)
            .count()
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        if self.window == 0 {
            return Err("window must be > 0".to_string());
        }
        if self.n_dsa_layers + self.n_swa_layers != self.is_swa.len() {
            return Err("layer count mismatch".to_string());
        }
        if self.block_refs.len() != self.max_dsa_blocks {
            return Err("block_refs length != max_dsa_blocks".to_string());
        }
        self.radix.check_invariants(&self.block_refs)?;

        let mut free_set = BTreeSet::new();
        for &bid in &self.free_dsa_blocks {
            if (bid as usize) >= self.max_dsa_blocks {
                return Err(format!("free block id {bid} out of range"));
            }
            if !free_set.insert(bid) {
                return Err(format!("duplicate free block id {bid}"));
            }
            if self.block_refs[bid as usize] != 0 {
                return Err(format!("free block {bid} has non-zero refcount"));
            }
            if self.radix.contains_block(bid) {
                return Err(format!("free block {bid} is also in radix tree"));
            }
        }

        let mut swa_set = BTreeSet::new();
        for &rid in &self.free_swa_rings {
            if rid >= self.max_swa_rings {
                return Err(format!("free swa ring {rid} out of range"));
            }
            if !swa_set.insert(rid) {
                return Err(format!("duplicate free swa ring {rid}"));
            }
        }

        let mut active_cnt = 0usize;
        let mut cached_idle_cnt = 0usize;
        for bid_usize in 0..self.max_dsa_blocks {
            let bid = bid_usize as u32;
            let refs = self.block_refs[bid_usize];
            let in_free = free_set.contains(&bid);
            let in_radix = self.radix.contains_block(bid);
            if refs > 0 {
                if in_free {
                    return Err(format!("active block {bid} is in free list"));
                }
                active_cnt += 1;
            } else if in_radix {
                if in_free {
                    return Err(format!("cached block {bid} is in free list"));
                }
                cached_idle_cnt += 1;
            } else if !in_free {
                return Err(format!("leaked block {bid}: ref=0, not cached, not free"));
            }
        }

        let total = free_set.len() + active_cnt + cached_idle_cnt;
        if total != self.max_dsa_blocks {
            return Err(format!(
                "block conservation violated: {total} != {}",
                self.max_dsa_blocks
            ));
        }
        Ok(())
    }

    pub fn assert_invariants(&self) {
        if let Err(e) = self.check_invariants() {
            panic!("PagedKvPool invariant violation: {e}");
        }
    }

    fn alloc_one_dsa_block(&mut self) -> Result<u32, String> {
        if let Some(bid) = self.free_dsa_blocks.pop_front() {
            let idx = bid as usize;
            assert!(idx < self.block_refs.len());
            assert_eq!(self.block_refs[idx], 0);
            assert!(!self.radix.contains_block(bid));
            self.block_refs[idx] = 1;
            return Ok(bid);
        }
        if let Some(evicted) = self.radix.evict_lru_leaf(&self.block_refs) {
            let idx = evicted as usize;
            assert!(idx < self.block_refs.len());
            assert_eq!(self.block_refs[idx], 0);
            self.block_refs[idx] = 1;
            return Ok(evicted);
        }
        Err("PagedKvPool out of DSA blocks (even after LRU radix eviction)".to_string())
    }

    fn release_block_ref(&mut self, bid: u32) {
        let idx = bid as usize;
        assert!(
            idx < self.block_refs.len() && self.block_refs[idx] > 0,
            "invalid or double-free DSA block {bid}"
        );
        self.block_refs[idx] -= 1;
        if self.block_refs[idx] == 0 && !self.radix.block_to_node.contains_key(&bid) {
            self.free_dsa_blocks.push_back(bid);
        }
    }

    pub fn allocate_seq(
        &mut self,
        prompt_tokens: &[i32],
    ) -> Result<(SeqKvState, Vec<(usize, Arc<Vec<u8>>)>), String> {
        let swa_ring_id = self
            .free_swa_rings
            .pop_front()
            .ok_or_else(|| "PagedKvPool out of SWA rings".to_string())?;
        assert!(swa_ring_id < self.max_swa_rings);

        let win_blocks = (self.window / KV_BLOCK_SIZE).max(1);
        let pm = self
            .radix
            .match_prefix(prompt_tokens, win_blocks, self.require_swa_snapshots);
        let mut block_table = Vec::with_capacity(pm.block_ids.len());
        for &bid in &pm.block_ids {
            assert!((bid as usize) < self.block_refs.len());
            self.block_refs[bid as usize] += 1;
            block_table.push(bid);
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

    pub fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        assert!(seq.swa_ring_id < self.max_swa_rings);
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
                                self.release_block_ref(bid);
                            }
                        }
                        return Err(e);
                    }
                }
            }
            let dsa_slot =
                (seq.block_table[blk_idx] as usize) * KV_BLOCK_SIZE + (pos % KV_BLOCK_SIZE);
            let swa_slot = seq.swa_ring_id * self.window + (pos % self.window);
            slots.push((dsa_slot, swa_slot));
        }
        seq.seq_len += add_tokens;
        Ok(slots)
    }

    pub fn commit_prefix(
        &mut self,
        seq: &SeqKvState,
        full_tokens: &[i32],
        swa_blocks: &[(usize, Arc<Vec<u8>>)],
    ) {
        let n_full = (full_tokens.len() / KV_BLOCK_SIZE).min(seq.block_table.len());
        if n_full > 0 {
            for &bid in &seq.block_table[..n_full] {
                assert!((bid as usize) < self.block_refs.len());
            }
            self.radix.insert_prefix(
                &full_tokens[..n_full * KV_BLOCK_SIZE],
                &seq.block_table[..n_full],
                swa_blocks,
            );
        }
    }

    pub fn rollback_seq(&mut self, seq: &mut SeqKvState, new_seq_len: usize) {
        if new_seq_len >= seq.seq_len {
            return;
        }
        seq.seq_len = new_seq_len;
        let keep_blocks = (new_seq_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        while seq.block_table.len() > keep_blocks {
            if let Some(bid) = seq.block_table.pop() {
                self.release_block_ref(bid);
            }
        }
    }

    pub fn free_seq(&mut self, seq: SeqKvState) {
        assert!(seq.swa_ring_id < self.max_swa_rings);
        self.free_swa_rings.push_back(seq.swa_ring_id);
        for bid in seq.block_table {
            self.release_block_ref(bid);
        }
    }
}
