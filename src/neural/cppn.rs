use rand::RngExt;
use serde::{Deserialize, Serialize};
use wide::f32x8;

use super::activation::{tanh_fast_scalar, tanh_fast_simd};
use crate::*;

// ─── Sprint 105: HyperNEAT CPPN scaffolding ─────────────────────────────────
//
// CPPN (Compositional Pattern-Producing Network) je malá heterogenní NN
// s diverse activation functions. V S106 bude generovat Brain weights na
// základě geometric coords substrate neuronů. V S105 je standalone — datová
// struktura, mutace, crossover, forward pass, tests.

/// Activation functions for CPPN nodes. HyperNEAT-classic library —
/// rozmanité tvary vedou k symetrickým / periodic patterns ve weight space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActivationFn {
    Linear,
    Sigmoid,
    Tanh,
    Gaussian,
    Sine,
    Abs,
    Step,
}

impl ActivationFn {
    pub fn apply(&self, x: f32) -> f32 {
        match self {
            ActivationFn::Linear => x,
            ActivationFn::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            // Padé approximation, matches the SIMD lane to keep
            // `Cppn::forward` and `forward_batch_x8` bit-identical.
            ActivationFn::Tanh => tanh_fast_scalar(x),
            ActivationFn::Gaussian => (-x * x).exp(),
            ActivationFn::Sine => x.sin(),
            ActivationFn::Abs => x.abs(),
            ActivationFn::Step => {
                if x >= 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    /// f32x8 lane-parallel version of `apply`. Same activation applied to
    /// 8 batched samples that all share the node (so dispatch is once per
    /// node, not per lane).
    #[inline]
    fn apply_simd(&self, x: f32x8) -> f32x8 {
        match self {
            ActivationFn::Linear => x,
            ActivationFn::Sigmoid => f32x8::splat(1.0) / (f32x8::splat(1.0) + (-x).exp()),
            ActivationFn::Tanh => tanh_fast_simd(x),
            ActivationFn::Gaussian => (-(x * x)).exp(),
            ActivationFn::Sine => x.sin(),
            ActivationFn::Abs => x.abs(),
            // wide 1.3 has no `cmp_ge`; scalar fallback for the rare Step
            // case avoids a flaky bit-hack that would mishandle negative
            // zero (`-0.0 >= 0.0` is true in IEEE-754).
            ActivationFn::Step => {
                let arr = x.to_array();
                let mut out = [0.0_f32; 8];
                for i in 0..8 {
                    out[i] = if arr[i] >= 0.0 { 1.0 } else { 0.0 };
                }
                f32x8::new(out)
            }
        }
    }

    pub fn random(rng: &mut impl RngExt) -> Self {
        match rng.random_range(0..7) {
            0 => ActivationFn::Linear,
            1 => ActivationFn::Sigmoid,
            2 => ActivationFn::Tanh,
            3 => ActivationFn::Gaussian,
            4 => ActivationFn::Sine,
            5 => ActivationFn::Abs,
            _ => ActivationFn::Step,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CppnNode {
    pub id: u32,
    pub activation: ActivationFn,
    pub bias: f32,
    /// Layer index pro topological sort. Inputs = 0, outputs = max_layer,
    /// hidden ∈ (0, max_layer). Add_node split insertem dostane layer mezi
    /// from a to.
    pub layer: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CppnLink {
    /// Innovation id — monotonic per-Cppn. Per-Cppn lokální (ne globální
    /// jako v classic NEAT). Stačí pro speciation distance v rámci jedné
    /// linie; cross-population alignment je proxy via crossover.
    pub innovation: u32,
    pub from: u32,
    pub to: u32,
    pub weight: f32,
    pub enabled: bool,
}

/// Sprint 105: CPPN config. CPPN_INPUTS=6 stačí pro 3D substrate (x1,y1,z1,
/// x2,y2,z2 = coords obou neuronů co spojuje). Plus volitelný bias input
/// (1.0 const). CPPN_OUTPUTS=2: weight + link_existence (gate via threshold).
pub const CPPN_INPUTS: usize = 7; // 6 coords + 1 bias-const
pub const CPPN_OUTPUTS: usize = 2; // weight + link_exists
/// Initial CPPN nodes count při random init: CPPN_INPUTS + CPPN_OUTPUTS
/// + 1 hidden neuron na startup. Growable přes add_node mutace.
pub const CPPN_INITIAL_HIDDEN: usize = 1;
/// Maximum CPPN nodes celkem. Soft cap k zabránění memory blow-up. 64 dává
/// (CPPN_INPUTS + CPPN_OUTPUTS + ~55 hidden), což pokryje phenotype rozsah
/// většiny HyperNEAT studií.
pub const CPPN_MAX_NODES: usize = 64;
/// Maximum CPPN links — quadratic-ish growth s nodes, soft cap.
pub const CPPN_MAX_LINKS: usize = 256;

/// Sprint 106: fixed-size arrays místo Vec — preserves Copy trait pro Genome.
/// Packed layout: nodes[0..num_nodes], links[0..num_links] valid; zbytek None.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Cppn {
    #[serde(with = "serde_arr_cppn_nodes")]
    pub nodes: [Option<CppnNode>; CPPN_MAX_NODES],
    #[serde(with = "serde_arr_cppn_links")]
    pub links: [Option<CppnLink>; CPPN_MAX_LINKS],
    pub num_nodes: u8,
    pub num_links: u16,
    pub next_innovation: u32,
}

mod serde_arr_cppn_nodes {
    use super::{CppnNode, CPPN_MAX_NODES};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(
        a: &[Option<CppnNode>; CPPN_MAX_NODES],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        a.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<[Option<CppnNode>; CPPN_MAX_NODES], D::Error> {
        let v: Vec<Option<CppnNode>> = Vec::deserialize(d)?;
        if v.len() != CPPN_MAX_NODES {
            return Err(serde::de::Error::custom("cppn nodes length mismatch"));
        }
        let mut a: [Option<CppnNode>; CPPN_MAX_NODES] = [None; CPPN_MAX_NODES];
        for (i, x) in v.into_iter().enumerate() {
            a[i] = x;
        }
        Ok(a)
    }
}

mod serde_arr_cppn_links {
    use super::{CppnLink, CPPN_MAX_LINKS};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(
        a: &[Option<CppnLink>; CPPN_MAX_LINKS],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        a.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<[Option<CppnLink>; CPPN_MAX_LINKS], D::Error> {
        let v: Vec<Option<CppnLink>> = Vec::deserialize(d)?;
        if v.len() != CPPN_MAX_LINKS {
            return Err(serde::de::Error::custom("cppn links length mismatch"));
        }
        let mut a: [Option<CppnLink>; CPPN_MAX_LINKS] = [None; CPPN_MAX_LINKS];
        for (i, x) in v.into_iter().enumerate() {
            a[i] = x;
        }
        Ok(a)
    }
}

// ─── Compatibility metric support (sorted link keys) ────────────────────────
//
// `classify_species` compares every cell against every species representative
// (O(N × S) distance calls, S reaches 600–800 in mature populations). The
// metric used to rebuild two `FxHashMap`s per call; these helpers index each
// genome once (sorted, innovation-unique keys) so a comparison is a single
// allocation-free merge-join over two sorted slices.

/// A CPPN link reduced to what the NEAT compatibility metric reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkKey {
    pub innovation: u32,
    pub from: u32,
    pub to: u32,
    pub weight: f32,
}

impl LinkKey {
    pub const ZERO: LinkKey = LinkKey {
        innovation: 0,
        from: 0,
        to: 0,
        weight: 0.0,
    };
}

/// Writes the innovation-sorted, innovation-unique link keys of `cppn` into
/// `out` and returns `(len, max_innovation)`. No heap allocation: the sort runs
/// in place on the caller's buffers.
///
/// Dedup rule: if several links share an innovation id (possible after
/// crossover between lineages with independent numbering) the **last** one in
/// `iter_links()` order wins — the rule the earlier `FxHashMap<u32, _>`
/// implementation applied implicitly through `collect()`.
pub fn link_keys_sorted(cppn: &Cppn, out: &mut [LinkKey; CPPN_MAX_LINKS]) -> (usize, u32) {
    // (innovation, slot) pairs: the slot makes the unstable sort deterministic
    // and identifies the last occurrence of each innovation.
    let mut order = [(0u32, 0u16); CPPN_MAX_LINKS];
    let mut n = 0usize;
    let mut max_inv = 0u32;
    for (slot, l) in cppn.links.iter().take(cppn.num_links as usize).enumerate() {
        if let Some(l) = l {
            order[n] = (l.innovation, slot as u16);
            n += 1;
            max_inv = max_inv.max(l.innovation);
        }
    }
    order[..n].sort_unstable();
    let mut len = 0usize;
    for i in 0..n {
        let (inv, slot) = order[i];
        if i + 1 < n && order[i + 1].0 == inv {
            continue; // a later link with the same innovation overrides this one
        }
        let l = cppn.links[slot as usize]
            .as_ref()
            .expect("slot was collected from a Some link above");
        out[len] = LinkKey {
            innovation: inv,
            from: l.from,
            to: l.to,
            weight: l.weight,
        };
        len += 1;
    }
    (len, max_inv)
}

#[inline]
fn count_unmatched(innovation: u32, cutoff: u32, excess: &mut u32, disjoint: &mut u32) {
    if innovation > cutoff {
        *excess += 1;
    } else {
        *disjoint += 1;
    }
}

/// Sorted, innovation-unique keys of the *functional* gene set: enabled links
/// whose endpoints both lie on an input→output path. Disabled splits and
/// dead-end add_link bloat (which only ever accumulate — there is no remove
/// mutation) therefore cannot found or separate a species. Returns
/// `(len, max_innovation)`; `len` doubles as the normalising gene count.
pub fn functional_link_keys_sorted(
    cppn: &Cppn,
    out: &mut [LinkKey; CPPN_MAX_LINKS],
) -> (usize, u32) {
    let (from_in, to_out) = cppn.path_masks();
    let mut order = [(0u32, 0u16); CPPN_MAX_LINKS];
    let mut n = 0usize;
    for (slot, l) in cppn.links.iter().take(cppn.num_links as usize).enumerate() {
        if let Some(l) = l {
            order[n] = (l.innovation, slot as u16);
            n += 1;
        }
    }
    order[..n].sort_unstable();
    let mut len = 0usize;
    let mut max_inv = 0u32;
    for i in 0..n {
        let (inv, slot) = order[i];
        if i + 1 < n && order[i + 1].0 == inv {
            continue; // a later link with the same innovation overrides this one
        }
        let l = cppn.links[slot as usize]
            .as_ref()
            .expect("slot was collected from a Some link above");
        if !Cppn::link_on_path(l, &from_in, &to_out) {
            continue;
        }
        out[len] = LinkKey {
            innovation: inv,
            from: l.from,
            to: l.to,
            weight: l.weight,
        };
        len += 1;
        max_inv = max_inv.max(inv);
    }
    (len, max_inv)
}

/// NEAT compatibility distance over two sorted key slices — see
/// [`Cppn::compatibility_distance`] for the formula. `a_num` / `b_num` are the
/// raw `num_links` counters, which normalise the gene terms exactly as before.
pub fn compatibility_distance_keys(
    a: &[LinkKey],
    a_max: u32,
    a_num: u16,
    b: &[LinkKey],
    b_max: u32,
    b_num: u16,
) -> f32 {
    const C_EXCESS: f32 = 1.0;
    const C_DISJOINT: f32 = 1.0;
    const C_WEIGHT: f32 = 0.4;
    let cutoff = a_max.min(b_max);
    let mut excess: u32 = 0;
    let mut disjoint: u32 = 0;
    let mut matching: u32 = 0;
    let mut weight_diff_sum: f32 = 0.0;
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (ka, kb) = (&a[i], &b[j]);
        if ka.innovation == kb.innovation {
            if ka.from == kb.from && ka.to == kb.to {
                weight_diff_sum += (ka.weight - kb.weight).abs();
                matching += 1;
            } else {
                // Same id, different endpoints: unmatched on both sides.
                count_unmatched(ka.innovation, cutoff, &mut excess, &mut disjoint);
                count_unmatched(kb.innovation, cutoff, &mut excess, &mut disjoint);
            }
            i += 1;
            j += 1;
        } else if ka.innovation < kb.innovation {
            count_unmatched(ka.innovation, cutoff, &mut excess, &mut disjoint);
            i += 1;
        } else {
            count_unmatched(kb.innovation, cutoff, &mut excess, &mut disjoint);
            j += 1;
        }
    }
    for k in &a[i..] {
        count_unmatched(k.innovation, cutoff, &mut excess, &mut disjoint);
    }
    for k in &b[j..] {
        count_unmatched(k.innovation, cutoff, &mut excess, &mut disjoint);
    }
    let n = (a_num.max(b_num) as f32).max(1.0);
    let w_avg = if matching > 0 {
        weight_diff_sum / matching as f32
    } else {
        0.0
    };
    C_EXCESS * (excess as f32) / n + C_DISJOINT * (disjoint as f32) / n + C_WEIGHT * w_avg
}

/// Cheap lower bound on [`compatibility_distance_keys`] (never above the true
/// value): every link whose innovation lies beyond the other genome's maximum
/// is unmatched, and so is at least the difference in key counts. Lets the
/// speciation loop skip hopeless pairs without touching the full merge-join.
pub fn compatibility_distance_lower_bound(
    a: &[LinkKey],
    a_max: u32,
    a_num: u16,
    b: &[LinkKey],
    b_max: u32,
    b_num: u16,
) -> f32 {
    let beyond = if a_max > b_max {
        a.len() - a.partition_point(|k| k.innovation <= b_max)
    } else if b_max > a_max {
        b.len() - b.partition_point(|k| k.innovation <= a_max)
    } else {
        0
    };
    let count_gap = a.len().abs_diff(b.len());
    let n = (a_num.max(b_num) as f32).max(1.0);
    beyond.max(count_gap) as f32 / n
}

#[derive(Clone, Copy, Debug)]
struct IndexSpan {
    start: u32,
    len: u16,
    num_links: u16,
    max_innovation: u32,
}

/// Functional link keys of a whole population, built once per
/// `classify_species` so the O(N × S) comparison loop never touches a `Cppn`
/// again. Contiguous storage, one `Vec` for all cells. Speciation runs over
/// the functional gene set (`functional_link_keys_sorted`): the raw genome's
/// bloat would both inflate the normaliser and let inert genes separate
/// species.
#[derive(Clone, Debug, Default)]
pub struct CppnPopulationIndex {
    keys: Vec<LinkKey>,
    spans: Vec<IndexSpan>,
}

impl CppnPopulationIndex {
    pub fn build<'a>(cppns: impl Iterator<Item = &'a Cppn>) -> Self {
        let mut keys: Vec<LinkKey> = Vec::new();
        let mut spans: Vec<IndexSpan> = Vec::new();
        let mut buf = [LinkKey::ZERO; CPPN_MAX_LINKS];
        for c in cppns {
            let (len, max_inv) = functional_link_keys_sorted(c, &mut buf);
            spans.push(IndexSpan {
                start: keys.len() as u32,
                len: len as u16,
                num_links: len as u16,
                max_innovation: max_inv,
            });
            keys.extend_from_slice(&buf[..len]);
        }
        Self { keys, spans }
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    #[inline]
    fn entry(&self, i: usize) -> (&[LinkKey], u32, u16) {
        let s = self.spans[i];
        let start = s.start as usize;
        (
            &self.keys[start..start + s.len as usize],
            s.max_innovation,
            s.num_links,
        )
    }

    /// Exact compatibility distance between genomes `i` and `j`.
    pub fn distance(&self, i: usize, j: usize) -> f32 {
        let (a, am, an) = self.entry(i);
        let (b, bm, bn) = self.entry(j);
        compatibility_distance_keys(a, am, an, b, bm, bn)
    }

    /// Lower bound of [`Self::distance`] — see [`compatibility_distance_lower_bound`].
    pub fn lower_bound(&self, i: usize, j: usize) -> f32 {
        let (a, am, an) = self.entry(i);
        let (b, bm, bn) = self.entry(j);
        compatibility_distance_lower_bound(a, am, an, b, bm, bn)
    }

    /// `true` when genomes `i` and `j` are indistinguishable for the metric
    /// (same keys, same `num_links`), so they have identical distances to
    /// every other genome. NaN weights never compare equal — callers then
    /// simply fall back to the full comparison.
    pub fn same_content(&self, i: usize, j: usize) -> bool {
        let (a, _, an) = self.entry(i);
        let (b, _, bn) = self.entry(j);
        an == bn && a == b
    }

    /// Hash of what [`Self::same_content`] compares. Deterministic (FxHasher).
    pub fn content_hash(&self, i: usize) -> u64 {
        use std::hash::Hasher;
        let (a, _, an) = self.entry(i);
        let mut h = rustc_hash::FxHasher::default();
        h.write_u16(an);
        for k in a {
            h.write_u32(k.innovation);
            h.write_u32(k.from);
            h.write_u32(k.to);
            h.write_u32(k.weight.to_bits());
        }
        h.finish()
    }
}

/// Classification of a crossover child's links against its two parents, with
/// the same excess/disjoint cutoff as `compatibility_distance`. A link is
/// `matched` only when both parents carry its innovation with the same
/// endpoints — innovation numbers are per-lineage, so a shared number alone
/// does not make two links homologous.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrossoverHomology {
    pub matched: u32,
    pub disjoint: u32,
    pub excess: u32,
}

impl CrossoverHomology {
    pub fn of(a: &Cppn, b: &Cppn, child: &Cppn) -> Self {
        let ends = |c: &Cppn| -> rustc_hash::FxHashMap<u32, (u32, u32)> {
            c.iter_links()
                .map(|l| (l.innovation, (l.from, l.to)))
                .collect()
        };
        let (ea, eb) = (ends(a), ends(b));
        let max_inv = |c: &Cppn| c.iter_links().map(|l| l.innovation).max().unwrap_or(0);
        let cutoff = max_inv(a).min(max_inv(b));
        let mut h = Self::default();
        for l in child.iter_links() {
            match (ea.get(&l.innovation), eb.get(&l.innovation)) {
                (Some(x), Some(y)) if x == y => h.matched += 1,
                _ if l.innovation > cutoff => h.excess += 1,
                _ => h.disjoint += 1,
            }
        }
        h
    }

    pub fn links(&self) -> u32 {
        self.matched + self.disjoint + self.excess
    }
}

impl Cppn {
    /// Active nodes iterator (skip None slots).
    pub fn iter_nodes(&self) -> impl Iterator<Item = &CppnNode> {
        self.nodes
            .iter()
            .take(self.num_nodes as usize)
            .filter_map(|n| n.as_ref())
    }

    /// Active links iterator.
    pub fn iter_links(&self) -> impl Iterator<Item = &CppnLink> {
        self.links
            .iter()
            .take(self.num_links as usize)
            .filter_map(|l| l.as_ref())
    }

    fn push_node(&mut self, n: CppnNode) -> bool {
        if (self.num_nodes as usize) >= CPPN_MAX_NODES {
            return false;
        }
        self.nodes[self.num_nodes as usize] = Some(n);
        self.num_nodes += 1;
        true
    }

    fn push_link(&mut self, l: CppnLink) -> bool {
        if (self.num_links as usize) >= CPPN_MAX_LINKS {
            return false;
        }
        self.links[self.num_links as usize] = Some(l);
        self.num_links += 1;
        true
    }
}

impl Cppn {
    /// Random init: CPPN_INPUTS input nodes (Linear, layer 0) +
    /// CPPN_OUTPUTS output nodes (Tanh, layer 2) + 1 hidden (random fn,
    /// layer 1). Initial links: každý input → hidden + hidden → output
    /// s random gaussian weight.
    pub fn random(rng: &mut impl RngExt) -> Self {
        let mut cppn = Cppn {
            nodes: [None; CPPN_MAX_NODES],
            links: [None; CPPN_MAX_LINKS],
            num_nodes: 0,
            num_links: 0,
            next_innovation: 0,
        };
        let mut next_id: u32 = 0;
        // Inputs (layer 0).
        let mut input_ids: [u32; CPPN_INPUTS] = [0; CPPN_INPUTS];
        for slot in input_ids.iter_mut() {
            cppn.push_node(CppnNode {
                id: next_id,
                activation: ActivationFn::Linear,
                bias: 0.0,
                layer: 0,
            });
            *slot = next_id;
            next_id += 1;
        }
        // Outputs (layer 2). Tanh dává weights ∈ [-1,1] a link_exists ∈ [-1,1].
        let mut output_ids: [u32; CPPN_OUTPUTS] = [0; CPPN_OUTPUTS];
        for slot in output_ids.iter_mut() {
            cppn.push_node(CppnNode {
                id: next_id,
                activation: ActivationFn::Tanh,
                bias: 0.0,
                layer: 2,
            });
            *slot = next_id;
            next_id += 1;
        }
        // Hidden seed neurons (layer 1).
        let mut hidden_ids: [u32; CPPN_INITIAL_HIDDEN] = [0; CPPN_INITIAL_HIDDEN];
        for slot in hidden_ids.iter_mut() {
            cppn.push_node(CppnNode {
                id: next_id,
                activation: ActivationFn::random(rng),
                bias: gaussian(rng) * 0.5,
                layer: 1,
            });
            *slot = next_id;
            next_id += 1;
        }
        // Initial bipartite links.
        let mut innovation: u32 = 0;
        for &i in &input_ids {
            for &h in &hidden_ids {
                cppn.push_link(CppnLink {
                    innovation,
                    from: i,
                    to: h,
                    weight: gaussian(rng),
                    enabled: true,
                });
                innovation += 1;
            }
        }
        for &h in &hidden_ids {
            for &o in &output_ids {
                cppn.push_link(CppnLink {
                    innovation,
                    from: h,
                    to: o,
                    weight: gaussian(rng),
                    enabled: true,
                });
                innovation += 1;
            }
        }
        cppn.next_innovation = innovation;
        cppn
    }

    /// Forward pass — feed-forward by layer. Inputs are mapped do prvních
    /// CPPN_INPUTS nodů. Outputs returned ze posledních CPPN_OUTPUTS.
    /// Layer-wise computation; cycles unsupported (add_link mutace
    /// preventuje cykly — viz `mutate_add_link`).
    ///
    /// Activations are stored in a flat `[f32; CPPN_MAX_NODES]` indexed by
    /// node id — `mutate_add_node` only ever assigns ids in `[0, num_nodes)`
    /// and `num_nodes ≤ CPPN_MAX_NODES`, so the index is always in range.
    /// Replaces a per-call `FxHashMap` heap allocation that dominated
    /// `Brain::from_cppn` (~4200 forwards per child).
    pub fn forward(&self, inputs: [f32; CPPN_INPUTS]) -> [f32; CPPN_OUTPUTS] {
        let mut activations = [0.0_f32; CPPN_MAX_NODES];
        for i in 0..CPPN_INPUTS {
            if let Some(n) = self.nodes[i] {
                activations[n.id as usize] = inputs[i];
            }
        }
        let max_layer = self.iter_nodes().map(|n| n.layer).max().unwrap_or(0);
        for layer in 1..=max_layer {
            for n in self.iter_nodes() {
                if n.layer != layer {
                    continue;
                }
                let mut sum = n.bias;
                for link in self.iter_links() {
                    if !link.enabled || link.to != n.id {
                        continue;
                    }
                    sum += link.weight * activations[link.from as usize];
                }
                activations[n.id as usize] = n.activation.apply(sum);
            }
        }
        let mut out = [0.0; CPPN_OUTPUTS];
        for o in 0..CPPN_OUTPUTS {
            if let Some(n) = self.nodes[CPPN_INPUTS + o] {
                out[o] = activations[n.id as usize];
            }
        }
        out
    }

    /// Batch forward — evaluates 8 input vectors through the same topology
    /// using `f32x8` lanes. Activation functions are applied per-node
    /// (one dispatch, all 8 lanes vectorised). `Brain::from_cppn` chunks its
    /// 4197 weight queries into groups of 8 for ~6× speedup vs scalar.
    pub fn forward_batch_x8(&self, inputs: &[[f32; CPPN_INPUTS]; 8]) -> [[f32; CPPN_OUTPUTS]; 8] {
        let mut activations = [f32x8::ZERO; CPPN_MAX_NODES];
        for i in 0..CPPN_INPUTS {
            if let Some(n) = self.nodes[i] {
                activations[n.id as usize] = f32x8::new([
                    inputs[0][i],
                    inputs[1][i],
                    inputs[2][i],
                    inputs[3][i],
                    inputs[4][i],
                    inputs[5][i],
                    inputs[6][i],
                    inputs[7][i],
                ]);
            }
        }
        let max_layer = self.iter_nodes().map(|n| n.layer).max().unwrap_or(0);
        for layer in 1..=max_layer {
            for n in self.iter_nodes() {
                if n.layer != layer {
                    continue;
                }
                let mut sum = f32x8::splat(n.bias);
                for link in self.iter_links() {
                    if !link.enabled || link.to != n.id {
                        continue;
                    }
                    sum += f32x8::splat(link.weight) * activations[link.from as usize];
                }
                activations[n.id as usize] = n.activation.apply_simd(sum);
            }
        }
        let mut out = [[0.0_f32; CPPN_OUTPUTS]; 8];
        for o in 0..CPPN_OUTPUTS {
            if let Some(n) = self.nodes[CPPN_INPUTS + o] {
                let lanes = activations[n.id as usize].to_array();
                for b in 0..8 {
                    out[b][o] = lanes[b];
                }
            }
        }
        out
    }

    /// Mutate weight of random enabled link gaussian-style.
    pub fn mutate_weight(&mut self, rng: &mut impl RngExt, sigma: f32) {
        let active: Vec<usize> = (0..self.num_links as usize)
            .filter(|&i| self.links[i].as_ref().map_or(false, |l| l.enabled))
            .collect();
        if active.is_empty() {
            return;
        }
        let pick = active[rng.random_range(0..active.len())];
        if let Some(l) = self.links[pick].as_mut() {
            l.weight += gaussian(rng) * sigma;
        }
    }

    /// Add_node: split random enabled link, insert nový hidden node.
    pub fn mutate_add_node(&mut self, rng: &mut impl RngExt) {
        if (self.num_nodes as usize) >= CPPN_MAX_NODES
            || (self.num_links as usize) + 2 > CPPN_MAX_LINKS
        {
            return;
        }
        let active: Vec<usize> = (0..self.num_links as usize)
            .filter(|&i| self.links[i].as_ref().map_or(false, |l| l.enabled))
            .collect();
        if active.is_empty() {
            return;
        }
        let pick = active[rng.random_range(0..active.len())];
        let original = match self.links[pick] {
            Some(l) => l,
            None => return,
        };
        let from_layer = self
            .iter_nodes()
            .find(|n| n.id == original.from)
            .map(|n| n.layer)
            .unwrap_or(0);
        let to_layer = self
            .iter_nodes()
            .find(|n| n.id == original.to)
            .map(|n| n.layer)
            .unwrap_or(0);
        let new_layer = if from_layer + 1 < to_layer {
            from_layer + 1
        } else {
            let new_l = from_layer + 1;
            for slot in self.nodes.iter_mut() {
                if let Some(n) = slot.as_mut() {
                    if n.layer >= new_l {
                        n.layer += 1;
                    }
                }
            }
            new_l
        };
        let new_id = self.iter_nodes().map(|n| n.id).max().unwrap_or(0) + 1;
        self.push_node(CppnNode {
            id: new_id,
            activation: ActivationFn::random(rng),
            bias: 0.0,
            layer: new_layer,
        });
        if let Some(l) = self.links[pick].as_mut() {
            l.enabled = false;
        }
        let inv1 = self.next_innovation;
        let inv2 = self.next_innovation + 1;
        self.next_innovation += 2;
        self.push_link(CppnLink {
            innovation: inv1,
            from: original.from,
            to: new_id,
            weight: 1.0,
            enabled: true,
        });
        self.push_link(CppnLink {
            innovation: inv2,
            from: new_id,
            to: original.to,
            weight: original.weight,
            enabled: true,
        });
    }

    /// Add_link: pick random pair (from, to) with from.layer < to.layer.
    pub fn mutate_add_link(&mut self, rng: &mut impl RngExt, sigma: f32) {
        if (self.num_links as usize) >= CPPN_MAX_LINKS {
            return;
        }
        if self.num_nodes < 2 {
            return;
        }
        let n = self.num_nodes as usize;
        for _ in 0..16 {
            let i_idx = rng.random_range(0..n);
            let j_idx = rng.random_range(0..n);
            if i_idx == j_idx {
                continue;
            }
            let from_node = match self.nodes[i_idx] {
                Some(x) => x,
                None => continue,
            };
            let to_node = match self.nodes[j_idx] {
                Some(x) => x,
                None => continue,
            };
            if from_node.layer >= to_node.layer {
                continue;
            }
            let exists = self
                .iter_links()
                .any(|l| l.from == from_node.id && l.to == to_node.id);
            if exists {
                continue;
            }
            let inv = self.next_innovation;
            self.next_innovation += 1;
            self.push_link(CppnLink {
                innovation: inv,
                from: from_node.id,
                to: to_node.id,
                weight: gaussian(rng) * sigma,
                enabled: true,
            });
            return;
        }
    }

    /// Toggle enable/disable bit of random link.
    pub fn mutate_toggle_link(&mut self, rng: &mut impl RngExt) {
        if self.num_links == 0 {
            return;
        }
        let pick = rng.random_range(0..self.num_links as usize);
        if let Some(l) = self.links[pick].as_mut() {
            l.enabled = !l.enabled;
        }
    }

    /// Mutate activation function of a random hidden node. Selected by id:
    /// `mutate_add_node` shifts layer indices, so the layer is not a stable
    /// way to tell hidden nodes from outputs.
    pub fn mutate_activation(&mut self, rng: &mut impl RngExt) {
        let hidden: Vec<usize> = (0..self.num_nodes as usize)
            .filter(|&i| {
                self.nodes[i]
                    .as_ref()
                    .is_some_and(|n| n.id >= CPPN_FIRST_HIDDEN_ID)
            })
            .collect();
        if hidden.is_empty() {
            return;
        }
        let pick = hidden[rng.random_range(0..hidden.len())];
        if let Some(n) = self.nodes[pick].as_mut() {
            n.activation = ActivationFn::random(rng);
        }
    }

    pub fn mutate(&self, rng: &mut impl RngExt, cfg: &CppnMutationConfig) -> Self {
        let mut out = *self;
        if rng.random::<f32>() < cfg.weight_rate {
            out.mutate_weight(rng, cfg.sigma_weight);
        }
        if rng.random::<f32>() < cfg.add_node_rate {
            out.mutate_add_node(rng);
        }
        if rng.random::<f32>() < cfg.add_link_rate {
            out.mutate_add_link(rng, cfg.sigma_weight);
        }
        if rng.random::<f32>() < cfg.toggle_link_rate {
            out.mutate_toggle_link(rng);
        }
        if rng.random::<f32>() < cfg.activation_rate {
            out.mutate_activation(rng);
        }
        out
    }

    /// Sprint 107: NEAT compatibility distance metric. Speciation gate.
    ///   δ(a, b) = c1 × E/N + c2 × D/N + c3 × W̄
    /// kde:
    ///   E = excess gene count (innovations beyond max in other parent)
    ///   D = disjoint gene count (within range, not matching)
    ///   N = max(genome size) — normalizace
    ///   W̄ = average |weight diff| pro matching genes
    /// Constants follow classical NEAT defaults.
    ///
    /// Innovation numbers are per-lineage, so two links only match when
    /// the innovation AND the `(from, to)` pair agree; a same-numbered link
    /// with different endpoints counts as disjoint/excess on both sides.
    /// Node ids reachable from an input over enabled links, and node ids from
    /// which an output is reachable. A gene is functional when both hold for
    /// both endpoints.
    pub fn path_masks(&self) -> ([bool; CPPN_MAX_NODES], [bool; CPPN_MAX_NODES]) {
        let mut from_in = [false; CPPN_MAX_NODES];
        let mut to_out = [false; CPPN_MAX_NODES];
        for i in 0..CPPN_INPUTS {
            if let Some(n) = self.nodes[i] {
                if (n.id as usize) < CPPN_MAX_NODES {
                    from_in[n.id as usize] = true;
                }
            }
        }
        for o in 0..CPPN_OUTPUTS {
            if let Some(n) = self.nodes[CPPN_INPUTS + o] {
                if (n.id as usize) < CPPN_MAX_NODES {
                    to_out[n.id as usize] = true;
                }
            }
        }
        loop {
            let mut changed = false;
            for l in self.iter_links() {
                if !l.enabled {
                    continue;
                }
                let (f, t) = (l.from as usize, l.to as usize);
                if f >= CPPN_MAX_NODES || t >= CPPN_MAX_NODES {
                    continue;
                }
                if from_in[f] && !from_in[t] {
                    from_in[t] = true;
                    changed = true;
                }
                if to_out[t] && !to_out[f] {
                    to_out[f] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        (from_in, to_out)
    }

    #[inline]
    fn link_on_path(
        l: &CppnLink,
        from_in: &[bool; CPPN_MAX_NODES],
        to_out: &[bool; CPPN_MAX_NODES],
    ) -> bool {
        let (f, t) = (l.from as usize, l.to as usize);
        l.enabled
            && f < CPPN_MAX_NODES
            && t < CPPN_MAX_NODES
            && from_in[f]
            && to_out[f]
            && from_in[t]
            && to_out[t]
    }

    /// Enabled links whose both endpoints lie on an input→output path.
    pub fn functional_link_count(&self) -> u32 {
        let (from_in, to_out) = self.path_masks();
        self.iter_links()
            .filter(|l| Self::link_on_path(l, &from_in, &to_out))
            .count() as u32
    }

    /// Nodes on an enabled input→output path — the de-bloated counterpart
    /// to `num_nodes`.
    pub fn functional_node_count(&self) -> u32 {
        let (from_in, to_out) = self.path_masks();
        self.iter_nodes()
            .filter(|n| {
                let id = n.id as usize;
                id < CPPN_MAX_NODES && from_in[id] && to_out[id]
            })
            .count() as u32
    }

    /// Compatibility distance over the functional gene set only — what
    /// `classify_species` uses. See `functional_link_keys_sorted`.
    pub fn functional_compatibility_distance(a: &Cppn, b: &Cppn) -> f32 {
        let mut ka = [LinkKey::ZERO; CPPN_MAX_LINKS];
        let mut kb = [LinkKey::ZERO; CPPN_MAX_LINKS];
        let (la, ma) = functional_link_keys_sorted(a, &mut ka);
        let (lb, mb) = functional_link_keys_sorted(b, &mut kb);
        compatibility_distance_keys(&ka[..la], ma, la as u16, &kb[..lb], mb, lb as u16)
    }

    pub fn compatibility_distance(a: &Cppn, b: &Cppn) -> f32 {
        // Allocation-free: both key sets live on the stack. Hot loops that
        // compare one genome against many should use `CppnPopulationIndex`
        // instead, which sorts every genome exactly once.
        let mut ka = [LinkKey::ZERO; CPPN_MAX_LINKS];
        let mut kb = [LinkKey::ZERO; CPPN_MAX_LINKS];
        let (la, ma) = link_keys_sorted(a, &mut ka);
        let (lb, mb) = link_keys_sorted(b, &mut kb);
        compatibility_distance_keys(&ka[..la], ma, a.num_links, &kb[..lb], mb, b.num_links)
    }

    /// Pre-2026-10 hash-map implementation of the same metric, kept as the
    /// reference the merge-join version is tested against. The two differ
    /// only in floating-point summation order of the matching-weight term.
    #[cfg(test)]
    pub(crate) fn compatibility_distance_reference(a: &Cppn, b: &Cppn) -> f32 {
        const C_EXCESS: f32 = 1.0;
        const C_DISJOINT: f32 = 1.0;
        const C_WEIGHT: f32 = 0.4;
        let max_inv_a = a.iter_links().map(|l| l.innovation).max().unwrap_or(0);
        let max_inv_b = b.iter_links().map(|l| l.innovation).max().unwrap_or(0);
        let cutoff = max_inv_a.min(max_inv_b);
        let mut excess: u32 = 0;
        let mut disjoint: u32 = 0;
        let mut weight_diff_sum: f32 = 0.0;
        let mut matching: u32 = 0;
        let a_links: rustc_hash::FxHashMap<u32, &CppnLink> =
            a.iter_links().map(|l| (l.innovation, l)).collect();
        let b_links: rustc_hash::FxHashMap<u32, &CppnLink> =
            b.iter_links().map(|l| (l.innovation, l)).collect();
        let same_endpoints = |x: &CppnLink, y: &CppnLink| x.from == y.from && x.to == y.to;
        for (inv, la) in a_links.iter() {
            match b_links.get(inv) {
                Some(lb) if same_endpoints(la, lb) => {
                    weight_diff_sum += (la.weight - lb.weight).abs();
                    matching += 1;
                }
                _ if *inv > cutoff => excess += 1,
                _ => disjoint += 1,
            }
        }
        for (inv, lb) in b_links.iter() {
            if a_links.get(inv).is_some_and(|la| same_endpoints(la, lb)) {
                continue;
            }
            if *inv > cutoff {
                excess += 1;
            } else {
                disjoint += 1;
            }
        }
        let n = (a.num_links.max(b.num_links) as f32).max(1.0);
        let w_avg = if matching > 0 {
            weight_diff_sum / matching as f32
        } else {
            0.0
        };
        C_EXCESS * (excess as f32) / n + C_DISJOINT * (disjoint as f32) / n + C_WEIGHT * w_avg
    }

    /// Crossover: align matching innovations + nodes by id. Random pick on
    /// matching, inherit from both on disjoint. Caps respected (CPPN_MAX_*).
    ///
    /// Innovation numbers and node ids are per-lineage, so the two parents
    /// can disagree on what a number means and the naive merge can yield
    /// duplicate `(from, to)` pairs, cycles, links out of outputs and
    /// inconsistent layers. The merged link set is repaired into a DAG and
    /// the layers are re-derived before the child is returned.
    pub fn crossover(a: &Cppn, b: &Cppn, rng: &mut impl RngExt) -> Cppn {
        Self::crossover_with_homology(a, b, rng).0
    }

    /// `crossover` plus the homology census of the child's links. Same RNG
    /// draws as `crossover`.
    pub fn crossover_with_homology(
        a: &Cppn,
        b: &Cppn,
        rng: &mut impl RngExt,
    ) -> (Cppn, CrossoverHomology) {
        let mut nodes_map: rustc_hash::FxHashMap<u32, CppnNode> = rustc_hash::FxHashMap::default();
        for n in a.iter_nodes() {
            nodes_map.insert(n.id, *n);
        }
        for n in b.iter_nodes() {
            match nodes_map.get(&n.id) {
                Some(_) if rng.random::<bool>() => {
                    nodes_map.insert(n.id, *n);
                }
                None => {
                    nodes_map.insert(n.id, *n);
                }
                _ => {}
            }
        }
        let mut sorted_nodes: Vec<CppnNode> = nodes_map.into_values().collect();
        sorted_nodes.sort_by_key(|n| n.id);

        let mut links_map: rustc_hash::FxHashMap<u32, CppnLink> = rustc_hash::FxHashMap::default();
        for l in a.iter_links() {
            links_map.insert(l.innovation, *l);
        }
        for l in b.iter_links() {
            match links_map.get(&l.innovation) {
                Some(_) if rng.random::<bool>() => {
                    links_map.insert(l.innovation, *l);
                }
                None => {
                    links_map.insert(l.innovation, *l);
                }
                _ => {}
            }
        }
        let mut sorted_links: Vec<CppnLink> = links_map.into_values().collect();
        sorted_links.sort_by_key(|l| l.innovation);

        let next_innovation = sorted_links
            .iter()
            .map(|l| l.innovation + 1)
            .max()
            .unwrap_or(0);

        let mut out = Cppn {
            nodes: [None; CPPN_MAX_NODES],
            links: [None; CPPN_MAX_LINKS],
            num_nodes: 0,
            num_links: 0,
            next_innovation,
        };
        for n in sorted_nodes.into_iter().take(CPPN_MAX_NODES) {
            out.push_node(n);
        }
        for l in out
            .repair_links(sorted_links)
            .into_iter()
            .take(CPPN_MAX_LINKS)
        {
            out.push_link(l);
        }
        out.recompute_layers();
        let homology = CrossoverHomology::of(a, b, &out);
        (out, homology)
    }

    /// Filters a merged, innovation-sorted link list down to a DAG over this
    /// CPPN's nodes: drops links out of outputs / into inputs / to missing
    /// nodes, keeps the lowest innovation per `(from, to)`, and drops any
    /// link (enabled or not — a toggle may re-enable it) that would close a
    /// cycle with the links accepted so far.
    fn repair_links(&self, sorted_links: Vec<CppnLink>) -> Vec<CppnLink> {
        let mut present = [false; CPPN_MAX_NODES];
        for n in self.iter_nodes() {
            if (n.id as usize) < CPPN_MAX_NODES {
                present[n.id as usize] = true;
            }
        }
        // Per-node bitsets over node ids: `reach[v]` = transitive successors
        // of `v`, `seen[f]` = targets already paired with `f`.
        let mut reach = [0u64; CPPN_MAX_NODES];
        let mut seen = [0u64; CPPN_MAX_NODES];
        let mut kept = Vec::with_capacity(sorted_links.len());
        for l in sorted_links {
            let (f, t) = (l.from as usize, l.to as usize);
            if f >= CPPN_MAX_NODES || t >= CPPN_MAX_NODES || !present[f] || !present[t] {
                continue;
            }
            if is_output_id(l.from) || is_input_id(l.to) {
                continue;
            }
            if seen[f] & (1 << t) != 0 {
                continue;
            }
            seen[f] |= 1 << t;
            if f == t || reach[t] & (1 << f) != 0 {
                continue;
            }
            let closure = reach[t] | (1 << t);
            for (w, successors) in reach.iter_mut().enumerate() {
                if w == f || *successors & (1 << f) != 0 {
                    *successors |= closure;
                }
            }
            kept.push(l);
        }
        kept
    }

    /// Re-derives `layer` as the longest path from the inputs over all links
    /// (disabled ones included, so a later toggle keeps `from.layer <
    /// to.layer`). Hidden nodes with no incoming links sit at 1; outputs sit
    /// one past the deepest hidden node so every hidden node can still gain
    /// a link to them. Requires an acyclic link set.
    fn recompute_layers(&mut self) {
        let mut layer = [0u32; CPPN_MAX_NODES];
        for n in self.iter_nodes() {
            if n.id >= CPPN_FIRST_HIDDEN_ID {
                layer[n.id as usize] = 1;
            }
        }
        for _ in 0..CPPN_MAX_NODES {
            let mut changed = false;
            for l in self.iter_links() {
                if is_output_id(l.to) || is_input_id(l.to) {
                    continue;
                }
                let candidate = layer[l.from as usize] + 1;
                if candidate > layer[l.to as usize] {
                    layer[l.to as usize] = candidate;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let max_hidden = self
            .iter_nodes()
            .filter(|n| n.id >= CPPN_FIRST_HIDDEN_ID)
            .map(|n| layer[n.id as usize])
            .max()
            .unwrap_or(0);
        let output_layer = (max_hidden + 1).max(2);
        for slot in self.nodes.iter_mut().take(self.num_nodes as usize) {
            if let Some(n) = slot.as_mut() {
                n.layer = if is_input_id(n.id) {
                    0
                } else if is_output_id(n.id) {
                    output_layer
                } else {
                    layer[n.id as usize]
                };
            }
        }
    }
}

/// First hidden node id: ids `0..CPPN_INPUTS` are inputs, the next
/// `CPPN_OUTPUTS` are outputs, everything above is hidden.
pub const CPPN_FIRST_HIDDEN_ID: u32 = (CPPN_INPUTS + CPPN_OUTPUTS) as u32;
// `repair_links` packs node ids into u64 bitsets.
const _: () = assert!(CPPN_MAX_NODES <= 64);

fn is_input_id(id: u32) -> bool {
    id < CPPN_INPUTS as u32
}

fn is_output_id(id: u32) -> bool {
    id >= CPPN_INPUTS as u32 && id < CPPN_FIRST_HIDDEN_ID
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CppnMutationConfig {
    pub weight_rate: f32,
    pub sigma_weight: f32,
    pub add_node_rate: f32,
    pub add_link_rate: f32,
    pub toggle_link_rate: f32,
    pub activation_rate: f32,
}

pub const CPPN_MUTATION_CONFIG: CppnMutationConfig = CppnMutationConfig {
    weight_rate: 0.8, // time per child má change weight
    sigma_weight: 0.5,
    add_node_rate: 0.03, // structural growth, NEAT default ~0.03
    add_link_rate: 0.05, // higher than node — more new connections than nodes
    toggle_link_rate: 0.01,
    activation_rate: 0.02,
};

// ─── Sprint 106: HyperNEAT substrate + Brain phenotype generation ───────────
//
// Substrate je geometrické rozložení sensor / hidden / output neuronů ve
// 3D prostoru. CPPN (S105) přijímá coords obou neuronů jako 6 vstupů +
// 1 bias a vrací [weight, link_exists]. Brain::from_cppn projde všechny
// possible (input, hidden) a (hidden, output) páry, populuje weights.
//
// Substrate je jednoduchý 1D: každá vrstva má z-coord (input z=-1, hidden
// z=0, output z=+1) a x-coord normalizován do [-1, 1] podle slot indexu.
// y-coord = 0 (1D substrate, scope-reduced).

/// Spočítá substrate coords pro brain input slot. Slot < BRAIN_INPUTS_SENSORY
/// jsou sensory inputs (mapovány do x-axis); slot ≥ BRAIN_INPUTS_SENSORY
/// jsou recurrent inputs (sdílí coord s hidden neuronem stejného indexu —
/// recurrent slot k mapuje na hidden neuron k coords).
pub fn substrate_input_coords(slot: usize) -> [f32; 3] {
    if slot < BRAIN_INPUTS_SENSORY {
        let x = -1.0 + 2.0 * (slot as f32) / (BRAIN_INPUTS_SENSORY as f32 - 1.0).max(1.0);
        [x, 0.0, -1.0]
    } else {
        let h_idx = slot - BRAIN_INPUTS_SENSORY;
        substrate_hidden_coords(h_idx)
    }
}

pub fn substrate_hidden_coords(slot: usize) -> [f32; 3] {
    let x = -1.0 + 2.0 * (slot as f32) / (BRAIN_HIDDEN as f32 - 1.0).max(1.0);
    [x, 0.0, 0.0]
}

pub fn substrate_output_coords(slot: usize) -> [f32; 3] {
    let x = -1.0 + 2.0 * (slot as f32) / (BRAIN_OUTPUTS as f32 - 1.0).max(1.0);
    [x, 0.0, 1.0]
}

/// CPPN_LINK_EXISTS_THRESHOLD: pokud CPPN output[1] < threshold, link je
/// "expressed off" — weight = 0 (no connection). 0.0 (Tanh midpoint) dává
/// ~50 % links by default. Posun threshold mění density derived networks.
pub const CPPN_LINK_EXISTS_THRESHOLD: f32 = 0.0;
