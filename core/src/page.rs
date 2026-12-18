//! Page allocator: one pool of fixed-size chunks per device.
//!
//! Every byte a model touches comes from here: weights are pinned runs of
//! chunks, KV cache and other per-session state are pages of a slab class
//! carved from chunks.  Memory therefore flows between models on the same
//! device instead of being partitioned up front.  A class or a run lives in
//! one pool; chunks never move between pools.
//!
//! This is bookkeeping only.  The engine owns the actual buffer; the arena
//! decides which byte ranges belong to whom and never touches the bytes.

use std::collections::{BTreeSet, HashMap};

/// Chunks are numbered over all pools, pool after pool.
pub type ChunkId = u32;
/// Index of a page of a class within its pool: the page lives in the pool's
/// chunk `page / pages_per_chunk`, slot `page % pages_per_chunk`.
pub type PageId = u32;
pub type ClassId = usize;
pub type PoolId = usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutOfMemory;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Chunk {
    Free,
    /// First chunk of a pinned run of `len` chunks.
    Run {
        len: u32,
    },
    RunTail,
    /// Slab of one class; `used` counts live pages in it.
    Slab {
        class: ClassId,
        used: u32,
    },
}

pub struct Class {
    pub name: String,
    pub page_bytes: usize,
    pub pages_per_chunk: u32,
    pub pool: PoolId,
    free: Vec<PageId>,
    /// Reference count per page over the pool; 0 means not allocated.
    refs: Vec<u32>,
}

/// The chunks of one device: `base..base + len`.
struct Pool {
    base: ChunkId,
    len: u32,
    free: Vec<ChunkId>,
}

struct Entry {
    class: ClassId,
    pages: Vec<PageId>,
    last_use: u64,
}

// A single hot, exactly matched instruction prefix. Its attention pages
// and the recurrent state at their boundary are evicted together.
struct Prefix {
    owner: usize,
    tokens: Vec<i32>,
    kv: (ClassId, Vec<PageId>),
    state: (ClassId, Vec<PageId>),
}

pub struct Arena {
    prefix: Option<Prefix>,
    chunk_bytes: usize,
    chunks: Vec<Chunk>,
    pools: Vec<Pool>,
    classes: Vec<Class>,
    /// Content hash -> pages.  The index holds one reference on each page.
    index: HashMap<u64, Entry>,
    /// (last_use, hash), oldest first.
    lru: BTreeSet<(u64, u64)>,
    tick: u64,
}

impl Arena {
    /// An arena with one pool of `bytes`.
    pub fn new(bytes: usize, chunk_bytes: usize) -> Arena {
        assert!(chunk_bytes > 0);
        let mut a = Arena {
            chunk_bytes,
            chunks: Vec::new(),
            pools: Vec::new(),
            classes: Vec::new(),
            prefix: None,
            index: HashMap::new(),
            lru: BTreeSet::new(),
            tick: 0,
        };
        a.pool(bytes);
        a
    }

    /// Add a pool of `bytes` (another device).  Returns its id.
    pub fn pool(&mut self, bytes: usize) -> PoolId {
        assert!(bytes >= self.chunk_bytes);
        let base = self.chunks.len() as u32;
        let len = (bytes / self.chunk_bytes) as u32;
        self.chunks.resize((base + len) as usize, Chunk::Free);
        self.pools.push(Pool {
            base,
            len,
            free: (base..base + len).rev().collect(),
        });
        self.pools.len() - 1
    }

    /// First chunk of a pool.
    pub fn base(&self, pool: PoolId) -> ChunkId {
        self.pools[pool].base
    }

    fn pool_of(&self, chunk: ChunkId) -> PoolId {
        self.pools
            .iter()
            .position(|p| chunk >= p.base && chunk < p.base + p.len)
            .expect("chunk outside every pool")
    }

    /// The chunk holding a page.
    fn chunk_of(&self, class: ClassId, page: PageId) -> usize {
        let c = &self.classes[class];
        (self.pools[c.pool].base + page / c.pages_per_chunk) as usize
    }

    pub fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    pub fn n_chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn free_chunks(&self) -> usize {
        self.pools.iter().map(|p| p.free.len()).sum()
    }

    /// Each pool's chunks, and how many of them nothing holds: a device's arena, and what is left of it.
    pub fn pools(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pools.iter().map(|p| (p.len as usize, p.free.len()))
    }

    /// Register a page class in pool 0.
    pub fn class(&mut self, name: &str, page_bytes: usize) -> ClassId {
        self.class_in(name, page_bytes, 0)
    }

    /// Register a page class in `pool`.  Pages are packed from the start of
    /// each chunk; a page's bytes start, from the start of the pool, at
    /// `(page / pages_per_chunk) * chunk_bytes + (page % pages_per_chunk) * page_bytes`.
    pub fn class_in(&mut self, name: &str, page_bytes: usize, pool: PoolId) -> ClassId {
        assert!(page_bytes > 0 && page_bytes <= self.chunk_bytes);
        let ppc = (self.chunk_bytes / page_bytes) as u32;
        self.classes.push(Class {
            name: name.to_string(),
            page_bytes,
            pages_per_chunk: ppc,
            pool,
            free: Vec::new(),
            refs: vec![0; self.pools[pool].len as usize * ppc as usize],
        });
        self.classes.len() - 1
    }

    pub fn classes(&self) -> &[Class] {
        &self.classes
    }

    /// Pin a contiguous run of `n` chunks (weights) in pool 0.
    pub fn reserve(&mut self, n: u32) -> Result<ChunkId, OutOfMemory> {
        self.reserve_in(n, 0)
    }

    /// Pin a contiguous run of `n` chunks in `pool`.  Returns the first chunk.
    pub fn reserve_in(&mut self, n: u32, pool: PoolId) -> Result<ChunkId, OutOfMemory> {
        if n == 0 {
            return Err(OutOfMemory);
        }
        let start = self.find_run(n, pool).ok_or(OutOfMemory)?;
        self.chunks[start as usize] = Chunk::Run { len: n };
        for c in start + 1..start + n {
            self.chunks[c as usize] = Chunk::RunTail;
        }
        self.pools[pool]
            .free
            .retain(|&c| c < start || c >= start + n);
        Ok(start)
    }

    fn find_run(&self, n: u32, pool: PoolId) -> Option<ChunkId> {
        let Pool { base, len, .. } = self.pools[pool];
        let mut run = 0u32;
        for i in base..base + len {
            run = if self.chunks[i as usize] == Chunk::Free {
                run + 1
            } else {
                0
            };
            if run == n {
                return Some(i + 1 - n);
            }
        }
        None
    }

    pub fn release(&mut self, start: ChunkId) {
        let Chunk::Run { len } = self.chunks[start as usize] else {
            panic!("release of chunk {start} which is not the start of a run");
        };
        let pool = self.pool_of(start);
        for c in start..start + len {
            self.chunks[c as usize] = Chunk::Free;
            self.pools[pool].free.push(c);
        }
    }

    /// Pages the class can still hand out without evicting anything.
    pub fn available(&self, class: ClassId) -> usize {
        let c = &self.classes[class];
        c.free.len() + self.pools[c.pool].free.len() * c.pages_per_chunk as usize
    }

    /// Whether the classes could each hand out that many pages more, all of them together: `pages` is
    /// (class, how many), a class as often as it likes.  What a class's free pages do not cover comes out of
    /// its pool's free chunks, which the pool's classes share.  Nothing is evicted or reclaimed for the
    /// answer, so where it errs it says no.
    pub fn fits(&self, pages: &[(ClassId, usize)]) -> bool {
        let mut want = vec![0; self.classes.len()];
        for &(class, n) in pages {
            want[class] += n;
        }
        let mut chunks = vec![0; self.pools.len()];
        for (c, n) in self.classes.iter().zip(want) {
            chunks[c.pool] += n
                .saturating_sub(c.free.len())
                .div_ceil(c.pages_per_chunk as usize);
        }
        chunks
            .iter()
            .zip(&self.pools)
            .all(|(n, p)| *n <= p.free.len())
    }

    /// Allocate `n` pages with refcount 1.  Fails without side effects.
    pub fn alloc(&mut self, class: ClassId, n: usize) -> Result<Vec<PageId>, OutOfMemory> {
        if self.available(class) < n {
            self.reclaim();
            if self.available(class) < n {
                return Err(OutOfMemory);
            }
        }
        let pool = self.classes[class].pool;
        let base = self.pools[pool].base;
        while self.classes[class].free.len() < n {
            let chunk = self.pools[pool].free.pop().expect("available() lied");
            self.chunks[chunk as usize] = Chunk::Slab { class, used: 0 };
            let c = &mut self.classes[class];
            let first = (chunk - base) * c.pages_per_chunk;
            c.free.extend((first..first + c.pages_per_chunk).rev());
        }
        let c = &mut self.classes[class];
        let pages: Vec<PageId> = c.free.drain(c.free.len() - n..).collect();
        for &p in &pages {
            c.refs[p as usize] = 1;
            let Chunk::Slab { used, .. } =
                &mut self.chunks[(base + p / c.pages_per_chunk) as usize]
            else {
                unreachable!()
            };
            *used += 1;
        }
        Ok(pages)
    }

    /// Like `alloc`, but evicts index entries (least recently used first)
    /// until the session fits or nothing evictable is left.
    pub fn alloc_or_evict(&mut self, class: ClassId, n: usize) -> Result<Vec<PageId>, OutOfMemory> {
        loop {
            match self.alloc(class, n) {
                Ok(pages) => return Ok(pages),
                Err(OutOfMemory) if self.evict_one() => continue,
                Err(e) => return Err(e),
            }
        }
    }

    /// Take one more reference on a page (sharing between sessions).
    pub fn share(&mut self, class: ClassId, page: PageId) {
        let r = &mut self.classes[class].refs[page as usize];
        assert!(*r > 0, "share of unallocated page {page}");
        *r += 1;
    }

    pub fn refcount(&self, class: ClassId, page: PageId) -> u32 {
        self.classes[class].refs[page as usize]
    }

    /// Drop one reference; the page returns to the free list at zero.
    pub fn free(&mut self, class: ClassId, page: PageId) {
        let chunk = self.chunk_of(class, page);
        let c = &mut self.classes[class];
        let r = &mut c.refs[page as usize];
        assert!(*r > 0, "free of unallocated page {page}");
        *r -= 1;
        if *r == 0 {
            c.free.push(page);
            let Chunk::Slab { used, .. } = &mut self.chunks[chunk] else {
                unreachable!()
            };
            *used -= 1;
        }
    }

    pub fn free_all(&mut self, class: ClassId, pages: &[PageId]) {
        for &p in pages {
            self.free(class, p);
        }
    }

    /// Return fully free slabs to the chunk pool so other classes can use them.
    fn reclaim(&mut self) {
        for pool in &mut self.pools {
            for i in pool.base..pool.base + pool.len {
                let chunk = &mut self.chunks[i as usize];
                if let Chunk::Slab { class, used: 0 } = *chunk {
                    *chunk = Chunk::Free;
                    pool.free.push(i);
                    let c = &mut self.classes[class];
                    let ppc = c.pages_per_chunk;
                    c.free.retain(|&p| pool.base + p / ppc != i);
                }
            }
        }
    }

    pub(crate) fn drop_prefix(&mut self) -> bool {
        let Some(p) = self.prefix.take() else {
            return false;
        };
        self.free_all(p.kv.0, &p.kv.1);
        self.free_all(p.state.0, &p.state.1);
        true
    }

    /// Save a reference to fully computed pages only. The writer must
    /// continue on private state and must not append into a shared KV page.
    pub(crate) fn remember_prefix(
        &mut self,
        owner: usize,
        tokens: &[i32],
        kv: (ClassId, &[PageId]),
        state: (ClassId, &[PageId]),
    ) {
        self.drop_prefix();
        for (class, pages) in [kv, state] {
            for &page in pages {
                self.share(class, page);
            }
        }
        self.prefix = Some(Prefix {
            owner,
            tokens: tokens.to_vec(),
            kv: (kv.0, kv.1.to_vec()),
            state: (state.0, state.1.to_vec()),
        });
    }

    /// The reader owns references until it releases its pages. Reserve
    /// enough room for its own writable state and the first KV page.
    pub(crate) fn read_prefix(
        &mut self,
        owner: usize,
        tokens: &[i32],
    ) -> Option<(Vec<PageId>, Vec<PageId>)> {
        let p = self.prefix.as_ref()?;
        if p.owner != owner
            || p.tokens != tokens
            || !self.fits(&[(p.state.0, p.state.1.len()), (p.kv.0, 1)])
        {
            return None;
        }
        let (kv, state) = (p.kv.clone(), p.state.clone());
        for (class, pages) in [&kv, &state] {
            for &page in pages {
                self.share(*class, page);
            }
        }
        Some((kv.1, state.1))
    }

    /// Remember `pages` under `hash`.  The index takes its own reference.
    pub fn insert(&mut self, hash: u64, class: ClassId, pages: &[PageId]) {
        if self.index.contains_key(&hash) {
            return;
        }
        for &p in pages {
            self.share(class, p);
        }
        self.tick += 1;
        self.lru.insert((self.tick, hash));
        self.index.insert(
            hash,
            Entry {
                class,
                pages: pages.to_vec(),
                last_use: self.tick,
            },
        );
    }

    /// Look up `hash`, marking it recently used.  The caller must `share`
    /// the pages it keeps.
    pub fn lookup(&mut self, hash: u64) -> Option<(ClassId, &[PageId])> {
        let e = self.index.get_mut(&hash)?;
        self.lru.remove(&(e.last_use, hash));
        self.tick += 1;
        e.last_use = self.tick;
        self.lru.insert((self.tick, hash));
        Some((e.class, &e.pages))
    }

    pub fn index_len(&self) -> usize {
        self.index.len()
    }

    /// Drop the optional hybrid checkpoint first, then the oldest idle KV entry.
    pub fn evict_one(&mut self) -> bool {
        if self.drop_prefix() {
            return true;
        }
        let victim = self.lru.iter().copied().find(|&(_, h)| {
            let e = &self.index[&h];
            e.pages
                .iter()
                .all(|&p| self.classes[e.class].refs[p as usize] == 1)
        });
        let Some(key) = victim else { return false };
        self.lru.remove(&key);
        let e = self.index.remove(&key.1).unwrap();
        self.free_all(e.class, &e.pages);
        true
    }

    pub fn evict(&mut self, hash: u64) {
        if let Some(e) = self.index.remove(&hash) {
            self.lru.remove(&(e.last_use, hash));
            self.free_all(e.class, &e.pages);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;

    fn arena() -> Arena {
        Arena::new(8 * MB, 2 * MB)
    }

    #[test]
    fn alloc_free_roundtrip() {
        let mut a = arena();
        let kv = a.class("kv", 512 * 1024);
        assert_eq!(a.available(kv), 16);
        let pages = a.alloc(kv, 5).unwrap();
        assert_eq!(pages.len(), 5);
        assert_eq!(a.available(kv), 11);
        assert_eq!(a.free_chunks(), 2);
        for &p in &pages {
            assert_eq!(a.refcount(kv, p), 1);
        }
        a.free_all(kv, &pages);
        assert_eq!(a.available(kv), 16);
        assert!(pages.iter().all(|&p| a.refcount(kv, p) == 0));
    }

    #[test]
    fn page_ids_map_to_distinct_byte_ranges() {
        let mut a = arena();
        // 768 KB pages: two per 2 MB chunk, half a megabyte wasted per chunk.
        let kv = a.class("kv", 768 * 1024);
        assert_eq!(a.classes()[kv].pages_per_chunk, 2);
        assert_eq!(a.available(kv), 8);
        let pages = a.alloc(kv, 8).unwrap();
        let mut offsets: Vec<usize> = pages
            .iter()
            .map(|&p| (p as usize / 2) * 2 * MB + (p as usize % 2) * 768 * 1024)
            .collect();
        offsets.sort();
        offsets.dedup();
        assert_eq!(offsets.len(), 8);
        assert!(offsets.windows(2).all(|w| w[0] + 768 * 1024 <= w[1]));
        assert!(offsets.iter().all(|&o| o + 768 * 1024 <= 8 * MB));
    }

    #[test]
    fn out_of_memory_has_no_side_effects() {
        let mut a = arena();
        let kv = a.class("kv", MB);
        assert_eq!(a.alloc(kv, 9), Err(OutOfMemory));
        assert_eq!(a.available(kv), 8);
        let p = a.alloc(kv, 8).unwrap();
        assert_eq!(a.alloc(kv, 1), Err(OutOfMemory));
        a.free_all(kv, &p);
    }

    #[test]
    fn chunks_flow_between_classes() {
        let mut a = arena();
        let big = a.class("latent", 2 * MB);
        let small = a.class("kv", 256 * 1024);
        let s = a.alloc(small, 32).unwrap();
        assert_eq!(a.alloc(big, 1), Err(OutOfMemory));
        a.free_all(small, &s);
        // Slabs are empty but still owned by `small` until reclaimed.
        assert_eq!(a.free_chunks(), 0);
        let b = a.alloc(big, 4).unwrap();
        assert_eq!(b.len(), 4);
        assert_eq!(a.available(small), 0);
        a.free_all(big, &b);
        assert_eq!(a.alloc(small, 32).unwrap().len(), 32);
    }

    #[test]
    fn classes_fit_together_or_not_at_all() {
        // Four chunks: four pages of the one class a chunk, eight of the other.
        let mut a = arena();
        let kv = a.class("kv", 512 * 1024);
        let small = a.class("pages", 256 * 1024);
        assert!(a.fits(&[(kv, 16)]));
        assert!(a.fits(&[(small, 32)]));
        assert!(!a.fits(&[(kv, 17)]));
        // Each alone has room for these; the chunks are the pool's, and both do not.
        assert!(a.fits(&[(kv, 8), (small, 16)]));
        assert!(!a.fits(&[(kv, 9), (small, 16)]));
        // A class named twice wants the sum.
        assert!(!a.fits(&[(kv, 9), (small, 8), (small, 8)]));
        // What a class holds free is its own: a page of an open slab costs no chunk.
        let held = a.alloc(kv, 1).unwrap();
        assert!(a.fits(&[(kv, 3), (small, 24)]));
        assert!(!a.fits(&[(kv, 4), (small, 24)]));
        a.free_all(kv, &held);
        // Another pool's chunks are another device's.
        let other = a.pool(2 * MB);
        let there = a.class_in("there", MB, other);
        assert!(a.fits(&[(kv, 16), (there, 2)]));
        assert!(!a.fits(&[(there, 3)]));
    }

    #[test]
    fn reclaim_keeps_partially_used_slabs() {
        let mut a = arena();
        let big = a.class("latent", 2 * MB);
        let small = a.class("kv", MB);
        let s = a.alloc(small, 8).unwrap();
        a.free_all(small, &s[1..]);
        assert_eq!(a.alloc(big, 3).unwrap().len(), 3);
        assert_eq!(a.alloc(big, 1), Err(OutOfMemory));
        assert_eq!(a.refcount(small, s[0]), 1);
        assert_eq!(a.available(small), 1);
    }

    #[test]
    fn runs_are_contiguous_and_pinned() {
        let mut a = arena();
        let kv = a.class("kv", MB);
        let w = a.reserve(3).unwrap();
        assert_eq!(w, 0);
        assert_eq!(a.free_chunks(), 1);
        assert_eq!(a.alloc(kv, 2).unwrap().len(), 2);
        assert_eq!(a.reserve(1), Err(OutOfMemory));
        a.release(w);
        assert_eq!(a.reserve(2).unwrap(), 0);
        assert_eq!(a.reserve(2), Err(OutOfMemory));
        assert_eq!(a.reserve(1).unwrap(), 2);
    }

    #[test]
    fn pools_keep_their_chunks() {
        let mut a = arena();
        let other = a.pool(4 * MB);
        assert_eq!((a.base(0), a.base(other)), (0, 4));
        let here = a.class("kv", MB);
        let there = a.class_in("kv", MB, other);
        assert_eq!((a.available(here), a.available(there)), (8, 4));
        let w = a.reserve_in(1, other).unwrap();
        assert_eq!(w, 4);
        // Pages count from the start of their pool: chunk 5 holds pages 2 and 3.
        let mut p = a.alloc(there, 2).unwrap();
        p.sort();
        assert_eq!(p, [2, 3]);
        assert_eq!(a.alloc(there, 1), Err(OutOfMemory));
        assert_eq!(a.available(here), 8);
        assert_eq!(a.reserve_in(1, other), Err(OutOfMemory));
        a.free_all(there, &p);
        a.release(w);
        assert_eq!(a.alloc(there, 4).unwrap().len(), 4);
        assert_eq!(a.free_chunks(), 4);
    }

    #[test]
    fn index_holds_pages_and_evicts_lru() {
        let mut a = arena();
        let kv = a.class("kv", MB);
        let p1 = a.alloc(kv, 4).unwrap();
        let p2 = a.alloc(kv, 4).unwrap();
        a.insert(1, kv, &p1);
        a.insert(2, kv, &p2);
        a.free_all(kv, &p1);
        a.free_all(kv, &p2);
        // Both entries alive, arena full.
        assert_eq!(a.alloc(kv, 1), Err(OutOfMemory));
        // Touch 1 so 2 becomes the eviction victim.
        assert!(a.lookup(1).is_some());
        let q = a.alloc_or_evict(kv, 4).unwrap();
        assert_eq!(q.len(), 4);
        assert!(a.lookup(2).is_none());
        assert!(a.lookup(1).is_some());
        // 1 is still referenced by the index only; a live holder blocks eviction.
        let (_, pages) = a.lookup(1).unwrap();
        let held = pages[0];
        a.share(kv, held);
        assert!(!a.evict_one());
        a.free(kv, held);
        assert!(a.evict_one());
        assert_eq!(a.index_len(), 0);
        a.free_all(kv, &q);
        assert_eq!(a.available(kv), 8);
    }

    #[test]
    fn prefix_replacement_and_eviction_respect_active_readers() {
        let mut a = Arena::new(8 * MB, MB);
        let kv = a.class("kv", MB);
        let state = a.class("state", MB);
        let k = a.alloc(kv, 2).unwrap();
        let r = a.alloc(state, 2).unwrap();
        a.remember_prefix(1, &[7, 8], (kv, &k), (state, &r));
        a.free_all(kv, &k);
        a.free_all(state, &r);
        assert!(a.read_prefix(2, &[7, 8]).is_none());
        assert!(a.read_prefix(1, &[7, 9]).is_none());
        let (pages, source) = a.read_prefix(1, &[7, 8]).unwrap();
        assert_eq!(pages, k);
        assert_eq!(source, r);
        let next = a.alloc(kv, 1).unwrap();
        a.remember_prefix(1, &[9], (kv, &next), (state, &r));
        a.free_all(kv, &next);
        assert!(a.evict_one());
        assert!(!a.evict_one());
        for p in &pages {
            assert_eq!(a.refcount(kv, *p), 1);
        }
        for p in &source {
            assert_eq!(a.refcount(state, *p), 1);
        }
        a.free_all(kv, &pages);
        a.free_all(state, &source);
        assert!(a.alloc(kv, 8).is_ok());
    }

    #[test]
    fn insert_is_idempotent() {
        let mut a = arena();
        let kv = a.class("kv", MB);
        let p = a.alloc(kv, 1).unwrap();
        a.insert(7, kv, &p);
        a.insert(7, kv, &p);
        assert_eq!(a.refcount(kv, p[0]), 2);
        a.evict(7);
        assert_eq!(a.refcount(kv, p[0]), 1);
    }
}
