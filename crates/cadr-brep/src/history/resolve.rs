//! Deterministic multi-step entity resolution and 4-tier lexicographic disambiguation.

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::arena::{EdgeId, FaceId, VertexId};
use crate::error::BrepError;
use crate::topology::BrepModel;

use super::provenance::{EntityTables, EvolutionHistory, EvolutionKind, PersistentRef, TopoTag};
use super::signatures::{
    EdgeSignature, FaceSignature, VertexSignature, canonical_f64, for_each_edge_face,
};

/// Decision tier at which a candidate entity won deterministic disambiguation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DisambiguationStage {
    /// Only a single compatible candidate survived at the final step.
    Unambiguous,
    /// Selected by stronger semantic [`PersistentRef`] provenance match.
    SemanticProvenance,
    /// Selected by stronger topological neighbor overlap (`PersistentRef` / `TopoTag` adjacency).
    Adjacency,
    /// Selected by smaller geometric signature distance.
    GeometricSignature,
    /// Selected by deterministic total order on signature and entity handle after an exact tie.
    DeterministicTieBreak,
}

/// Outcome of resolving an entity query across an [`EvolutionHistory`] chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveStatus<Id> {
    /// Target entity resolved to live `id` at disambiguation tier `stage`.
    Resolved {
        /// Resolved handle in the target model.
        id: Id,
        /// Disambiguation tier that separated `id` from other compatible candidates.
        stage: DisambiguationStage,
        /// Count of geometrically compatible candidates evaluated at the final step.
        candidates: usize,
    },
    /// Every tracked lineage branch was deleted at step `at_step`.
    Deleted {
        /// Zero-based index into the history slice where the last surviving branch terminated.
        at_step: usize,
    },
    /// History chain was empty, missed an active frontier tag, or referenced no live entity.
    MissingHistory,
    /// Surviving entities exist in history, but all fail geometric compatibility checks.
    IncompatibleGeometry,
}

/// Query specification for resolving a topological entity across an evolution history chain.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolveQuery<S> {
    /// Starting topological tag at step `0` (optional when resolving by `persistent_ref` alone).
    pub source: Option<TopoTag>,
    /// Optional expected semantic provenance reference for Tier-1 disambiguation and seeding.
    pub persistent_ref: Option<PersistentRef>,
    /// Expected neighboring semantic references for Tier-2 adjacency disambiguation.
    pub expected_adjacency: BTreeSet<PersistentRef>,
    /// Expected neighboring topological tags for Tier-2 adjacency matching.
    pub expected_tag_adjacency: BTreeSet<TopoTag>,
    /// Optional geometric signature for compatibility filtering and Tier-3 disambiguation.
    pub signature: Option<S>,
    /// Optional per-step source model IDs for steps `>= 1` (defaults to `0` at every step).
    pub step_sources: Vec<u32>,
}

impl<S> Default for ResolveQuery<S> {
    fn default() -> Self {
        Self {
            source: None,
            persistent_ref: None,
            expected_adjacency: BTreeSet::new(),
            expected_tag_adjacency: BTreeSet::new(),
            signature: None,
            step_sources: Vec::new(),
        }
    }
}

impl<S> ResolveQuery<S> {
    /// Creates a query starting from `source` at step `0`.
    pub fn new(source: TopoTag) -> Self {
        Self {
            source: Some(source),
            ..Self::default()
        }
    }

    /// Creates a query seeded purely from semantic provenance `persistent_ref`.
    pub fn from_ref(persistent_ref: PersistentRef) -> Self {
        Self {
            persistent_ref: Some(persistent_ref),
            ..Self::default()
        }
    }

    /// Attaches an expected semantic [`PersistentRef`] to this query.
    pub fn with_persistent_ref(mut self, persistent_ref: PersistentRef) -> Self {
        self.persistent_ref = Some(persistent_ref);
        self
    }

    /// Adds expected neighboring [`PersistentRef`] handles for Tier-2 adjacency disambiguation.
    pub fn with_adjacency<I>(mut self, adjacent: I) -> Self
    where
        I: IntoIterator,
        I::Item: Borrow<PersistentRef>,
    {
        for adj in adjacent {
            self.expected_adjacency.insert(*adj.borrow());
        }
        self
    }

    /// Adds expected neighboring [`TopoTag`] handles for Tier-2 adjacency disambiguation.
    pub fn with_tag_adjacency<I>(mut self, adjacent: I) -> Self
    where
        I: IntoIterator,
        I::Item: Borrow<TopoTag>,
    {
        for adj in adjacent {
            self.expected_tag_adjacency.insert(*adj.borrow());
        }
        self
    }

    /// Attaches a geometric signature for compatibility checking and Tier-3 disambiguation.
    pub fn with_signature(mut self, signature: S) -> Self {
        self.signature = Some(signature);
        self
    }

    /// Sets per-step source model identifiers (`step_sources[k]` applies to `history[k]` for `k >= 1`).
    pub fn with_step_sources(mut self, step_sources: Vec<u32>) -> Self {
        self.step_sources = step_sources;
        self
    }
}

/// Persistent naming resolution query targeting a topological face.
pub type FaceQuery = ResolveQuery<FaceSignature>;
/// Persistent naming resolution query targeting a topological edge.
pub type EdgeQuery = ResolveQuery<EdgeSignature>;
/// Persistent naming resolution query targeting a topological vertex.
pub type VertexQuery = ResolveQuery<VertexSignature>;

trait SignatureMetric: Sized {
    fn sig_distance(&self, other: &Self) -> Option<f64>;
    fn sig_cmp_deterministic(&self, other: &Self) -> Ordering;
    fn extend_adj_refs(&self, _out: &mut BTreeSet<PersistentRef>) {}
    fn extend_adj_tags(&self, _out: &mut BTreeSet<TopoTag>) {}
}

impl SignatureMetric for FaceSignature {
    fn sig_distance(&self, other: &Self) -> Option<f64> {
        self.distance(other)
    }

    fn sig_cmp_deterministic(&self, other: &Self) -> Ordering {
        self.cmp_deterministic(other)
    }
}

impl SignatureMetric for EdgeSignature {
    fn sig_distance(&self, other: &Self) -> Option<f64> {
        self.distance(other)
    }

    fn sig_cmp_deterministic(&self, other: &Self) -> Ordering {
        self.cmp_deterministic(other)
    }

    fn extend_adj_refs(&self, out: &mut BTreeSet<PersistentRef>) {
        out.extend(self.adjacent_face_refs.iter().copied());
    }

    fn extend_adj_tags(&self, out: &mut BTreeSet<TopoTag>) {
        out.extend(self.adjacent_faces.iter().copied());
    }
}

impl SignatureMetric for VertexSignature {
    fn sig_distance(&self, other: &Self) -> Option<f64> {
        self.distance(other)
    }

    fn sig_cmp_deterministic(&self, other: &Self) -> Ordering {
        self.cmp_deterministic(other)
    }

    fn extend_adj_refs(&self, out: &mut BTreeSet<PersistentRef>) {
        out.extend(self.incident_edge_refs.iter().copied());
        out.extend(self.incident_face_refs.iter().copied());
    }

    fn extend_adj_tags(&self, out: &mut BTreeSet<TopoTag>) {
        out.extend(self.incident_edges.iter().copied());
        out.extend(self.incident_faces.iter().copied());
    }
}

trait EntityAdapter {
    type Id: Ord + Copy + 'static;
    type Sig: SignatureMetric + Clone;

    fn tag_from_id(source: u32, id: Self::Id) -> TopoTag;
    fn tables(hist: &EvolutionHistory) -> &EntityTables<Self::Id, Self::Sig>;
    fn for_each_step_record<'a>(
        hist: &'a EvolutionHistory,
        tag: TopoTag,
        f: impl FnMut(EvolutionKind, &'a [Self::Id]),
    );
    fn is_live(model: &BrepModel, id: Self::Id) -> bool;
    fn signature_from_model(
        model: &BrepModel,
        source: u32,
        id: Self::Id,
    ) -> Result<Self::Sig, BrepError>;
    fn model_neighbors(
        model: &BrepModel,
        hist: &EvolutionHistory,
        source: u32,
        id: Self::Id,
    ) -> Result<(BTreeSet<PersistentRef>, BTreeSet<TopoTag>), BrepError>;
}

struct FaceAdapter;
struct EdgeAdapter;
struct VertexAdapter;

impl EntityAdapter for FaceAdapter {
    type Id = FaceId;
    type Sig = FaceSignature;

    fn tag_from_id(source: u32, id: Self::Id) -> TopoTag {
        TopoTag::from_face(source, id)
    }

    fn tables(hist: &EvolutionHistory) -> &EntityTables<Self::Id, Self::Sig> {
        hist.face_tables()
    }

    fn for_each_step_record<'a>(
        hist: &'a EvolutionHistory,
        tag: TopoTag,
        mut f: impl FnMut(EvolutionKind, &'a [Self::Id]),
    ) {
        for entry in &hist.faces {
            if entry.source == tag {
                f(entry.kind, &entry.results);
            }
        }
    }

    fn is_live(model: &BrepModel, id: Self::Id) -> bool {
        model.faces.contains(id)
    }

    fn signature_from_model(
        model: &BrepModel,
        _source: u32,
        id: Self::Id,
    ) -> Result<Self::Sig, BrepError> {
        FaceSignature::from_model(model, id)
    }

    fn model_neighbors(
        model: &BrepModel,
        hist: &EvolutionHistory,
        source: u32,
        id: Self::Id,
    ) -> Result<(BTreeSet<PersistentRef>, BTreeSet<TopoTag>), BrepError> {
        let face = model
            .faces
            .get(id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {id:?}")))?;
        let mut refs = BTreeSet::new();
        let mut tags = BTreeSet::new();
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            for ce_id in model.loop_coedges(lid)? {
                let ce = model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                for_each_edge_face(model, ce.edge, |adj_face| {
                    if adj_face != id {
                        tags.insert(TopoTag::from_face(source, adj_face));
                        if let Some(pref) = hist.face_result_ref(adj_face) {
                            refs.insert(pref);
                        }
                    }
                })?;
            }
        }
        Ok((refs, tags))
    }
}

impl EntityAdapter for EdgeAdapter {
    type Id = EdgeId;
    type Sig = EdgeSignature;

    fn tag_from_id(source: u32, id: Self::Id) -> TopoTag {
        TopoTag::from_edge(source, id)
    }

    fn tables(hist: &EvolutionHistory) -> &EntityTables<Self::Id, Self::Sig> {
        hist.edge_tables()
    }

    fn for_each_step_record<'a>(
        hist: &'a EvolutionHistory,
        tag: TopoTag,
        mut f: impl FnMut(EvolutionKind, &'a [Self::Id]),
    ) {
        for entry in &hist.edges {
            if entry.source == tag {
                f(entry.kind, &entry.results);
            }
        }
    }

    fn is_live(model: &BrepModel, id: Self::Id) -> bool {
        model.edges.contains(id)
    }

    fn signature_from_model(
        model: &BrepModel,
        source: u32,
        id: Self::Id,
    ) -> Result<Self::Sig, BrepError> {
        EdgeSignature::from_model(model, source, id)
    }

    fn model_neighbors(
        model: &BrepModel,
        hist: &EvolutionHistory,
        source: u32,
        id: Self::Id,
    ) -> Result<(BTreeSet<PersistentRef>, BTreeSet<TopoTag>), BrepError> {
        let mut refs = BTreeSet::new();
        let mut tags = BTreeSet::new();
        for_each_edge_face(model, id, |fid| {
            tags.insert(TopoTag::from_face(source, fid));
            if let Some(pref) = hist.face_result_ref(fid) {
                refs.insert(pref);
            }
        })?;
        Ok((refs, tags))
    }
}

impl EntityAdapter for VertexAdapter {
    type Id = VertexId;
    type Sig = VertexSignature;

    fn tag_from_id(source: u32, id: Self::Id) -> TopoTag {
        TopoTag::from_vertex(source, id)
    }

    fn tables(hist: &EvolutionHistory) -> &EntityTables<Self::Id, Self::Sig> {
        hist.vertex_tables()
    }

    fn for_each_step_record<'a>(
        hist: &'a EvolutionHistory,
        tag: TopoTag,
        mut f: impl FnMut(EvolutionKind, &'a [Self::Id]),
    ) {
        for entry in &hist.vertices {
            if entry.source == tag {
                f(entry.kind, &entry.results);
            }
        }
    }

    fn is_live(model: &BrepModel, id: Self::Id) -> bool {
        model.vertices.contains(id)
    }

    fn signature_from_model(
        model: &BrepModel,
        source: u32,
        id: Self::Id,
    ) -> Result<Self::Sig, BrepError> {
        VertexSignature::from_model(model, source, id)
    }

    fn model_neighbors(
        model: &BrepModel,
        hist: &EvolutionHistory,
        source: u32,
        id: Self::Id,
    ) -> Result<(BTreeSet<PersistentRef>, BTreeSet<TopoTag>), BrepError> {
        let mut refs = BTreeSet::new();
        let mut tags = BTreeSet::new();
        for (eid, edge) in model.edges.iter() {
            if edge.start == id || edge.end == id {
                tags.insert(TopoTag::from_edge(source, eid));
                if let Some(epref) = hist.edge_result_ref(eid) {
                    refs.insert(epref);
                }
                for_each_edge_face(model, eid, |fid| {
                    tags.insert(TopoTag::from_face(source, fid));
                    if let Some(fpref) = hist.face_result_ref(fid) {
                        refs.insert(fpref);
                    }
                })?;
            }
        }
        Ok((refs, tags))
    }
}

/// Resolves a face query across `history` without requiring a live [`BrepModel`].
pub fn resolve_face(history: &[EvolutionHistory], query: &FaceQuery) -> ResolveStatus<FaceId> {
    match resolve_chain::<FaceAdapter>(None, history, query) {
        Ok(status) => status,
        Err(_) => ResolveStatus::MissingHistory,
    }
}

/// Resolves an edge query across `history` without requiring a live [`BrepModel`].
pub fn resolve_edge(history: &[EvolutionHistory], query: &EdgeQuery) -> ResolveStatus<EdgeId> {
    match resolve_chain::<EdgeAdapter>(None, history, query) {
        Ok(status) => status,
        Err(_) => ResolveStatus::MissingHistory,
    }
}

/// Resolves a vertex query across `history` without requiring a live [`BrepModel`].
pub fn resolve_vertex(
    history: &[EvolutionHistory],
    query: &VertexQuery,
) -> ResolveStatus<VertexId> {
    match resolve_chain::<VertexAdapter>(None, history, query) {
        Ok(status) => status,
        Err(_) => ResolveStatus::MissingHistory,
    }
}

/// Resolves a face query across `history` and checks/extracts signatures against live `model`.
pub fn resolve_face_in_model(
    model: &BrepModel,
    history: &[EvolutionHistory],
    query: &FaceQuery,
) -> Result<ResolveStatus<FaceId>, BrepError> {
    resolve_chain::<FaceAdapter>(Some(model), history, query)
}

/// Resolves an edge query across `history` and checks/extracts signatures against live `model`.
pub fn resolve_edge_in_model(
    model: &BrepModel,
    history: &[EvolutionHistory],
    query: &EdgeQuery,
) -> Result<ResolveStatus<EdgeId>, BrepError> {
    resolve_chain::<EdgeAdapter>(Some(model), history, query)
}

/// Resolves a vertex query across `history` and checks/extracts signatures against live `model`.
pub fn resolve_vertex_in_model(
    model: &BrepModel,
    history: &[EvolutionHistory],
    query: &VertexQuery,
) -> Result<ResolveStatus<VertexId>, BrepError> {
    resolve_chain::<VertexAdapter>(Some(model), history, query)
}

fn score_persistent_ref(cand: &PersistentRef, target: &PersistentRef) -> u8 {
    if cand == target {
        3
    } else if cand.same_root(target) {
        2
    } else if cand.origin.feature_id == target.origin.feature_id
        && cand.kind == target.kind
        && cand.role == target.role
    {
        1
    } else {
        0
    }
}

fn best_ref_matches<K: Ord + Copy>(
    refs: &BTreeMap<K, PersistentRef>,
    target: &PersistentRef,
) -> BTreeSet<K> {
    let mut best_score = 0u8;
    let mut matches = BTreeSet::new();
    for (&key, pref) in refs {
        let s = score_persistent_ref(pref, target);
        if s > best_score {
            best_score = s;
            matches.clear();
            matches.insert(key);
        } else if s > 0 && s == best_score {
            matches.insert(key);
        }
    }
    matches
}

enum SeedState<Id> {
    AtSource {
        step: usize,
        frontier: BTreeSet<TopoTag>,
    },
    FromResult {
        step: usize,
        results: BTreeSet<Id>,
        lineage: BTreeMap<Id, BTreeSet<PersistentRef>>,
    },
}

fn seed_frontier<A: EntityAdapter>(
    history: &[EvolutionHistory],
    query: &ResolveQuery<A::Sig>,
) -> Option<SeedState<A::Id>> {
    if let Some(src) = query.source {
        let mut frontier = BTreeSet::new();
        frontier.insert(src);
        return Some(SeedState::AtSource { step: 0, frontier });
    }
    let q_ref = query.persistent_ref?;
    for (step, hist) in history.iter().enumerate() {
        let tables = A::tables(hist);
        let src_matches = best_ref_matches(&tables.source_refs, &q_ref);
        if !src_matches.is_empty() {
            return Some(SeedState::AtSource {
                step,
                frontier: src_matches,
            });
        }

        let res_matches = best_ref_matches(&tables.result_refs, &q_ref);
        if !res_matches.is_empty() {
            let mut lineage = BTreeMap::new();
            for &id in &res_matches {
                let mut set = BTreeSet::new();
                if let Some(p) = tables.result_ref(id) {
                    set.insert(p);
                }
                lineage.insert(id, set);
            }
            return Some(SeedState::FromResult {
                step,
                results: res_matches,
                lineage,
            });
        }
    }
    None
}

struct RankedCandidate<A: EntityAdapter> {
    id: A::Id,
    prov_score: (u8, u8),
    adj_score: (usize, usize, isize),
    geom_rank: (u8, f64),
    sig: Option<A::Sig>,
}

#[inline]
fn cmp_geom_rank(a: (u8, f64), b: (u8, f64)) -> Ordering {
    a.0.cmp(&b.0)
        .then_with(|| canonical_f64(a.1).total_cmp(&canonical_f64(b.1)))
}

fn cmp_candidate<A: EntityAdapter>(a: &RankedCandidate<A>, b: &RankedCandidate<A>) -> Ordering {
    b.prov_score
        .cmp(&a.prov_score)
        .then_with(|| b.adj_score.cmp(&a.adj_score))
        .then_with(|| cmp_geom_rank(a.geom_rank, b.geom_rank))
        .then_with(|| match (&a.sig, &b.sig) {
            (Some(sa), Some(sb)) => sa.sig_cmp_deterministic(sb),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        })
        .then_with(|| a.id.cmp(&b.id))
}

struct FrontierState<Id> {
    final_step: usize,
    candidates: BTreeSet<Id>,
    lineage: BTreeMap<Id, BTreeSet<PersistentRef>>,
}

struct ProvenanceAdjacencyRank {
    prov_score: (u8, u8),
    adj_score: (usize, usize, isize),
}

fn propagate_frontier<A: EntityAdapter>(
    history: &[EvolutionHistory],
    query: &ResolveQuery<A::Sig>,
    start_step: usize,
    mut cur_frontier: BTreeSet<TopoTag>,
    mut cur_lineage: BTreeMap<TopoTag, BTreeSet<PersistentRef>>,
) -> Result<FrontierState<A::Id>, ResolveStatus<A::Id>> {
    for (step_idx, hist) in history.iter().enumerate().skip(start_step) {
        let tables = A::tables(hist);
        let mut next_results: BTreeSet<A::Id> = BTreeSet::new();
        let mut result_lineage: BTreeMap<A::Id, BTreeSet<PersistentRef>> = BTreeMap::new();
        let mut saw_record = false;
        let mut saw_deleted = false;

        for &tag in &cur_frontier {
            let mut parent_refs = cur_lineage.remove(&tag).unwrap_or_default();
            if let Some(src_pref) = tables.source_ref(tag) {
                parent_refs.insert(src_pref);
            }

            A::for_each_step_record(hist, tag, |kind, results| {
                saw_record = true;
                if kind == EvolutionKind::Deleted || results.is_empty() {
                    saw_deleted = true;
                } else {
                    for &res_id in results {
                        next_results.insert(res_id);
                        let entry = result_lineage.entry(res_id).or_default();
                        entry.extend(parent_refs.iter().copied());
                        if let Some(res_pref) = tables.result_ref(res_id) {
                            entry.insert(res_pref);
                        }
                    }
                }
            });

            for (&res_id, merged_sources) in &tables.merges {
                if merged_sources.contains(&tag) {
                    saw_record = true;
                    next_results.insert(res_id);
                    let entry = result_lineage.entry(res_id).or_default();
                    entry.extend(parent_refs.iter().copied());
                    for &msrc in merged_sources {
                        if let Some(mpref) = tables.source_ref(msrc) {
                            entry.insert(mpref);
                        }
                    }
                    if let Some(res_pref) = tables.result_ref(res_id) {
                        entry.insert(res_pref);
                    }
                }
            }
        }

        if next_results.is_empty() {
            return Err(if saw_deleted || saw_record {
                ResolveStatus::Deleted { at_step: step_idx }
            } else {
                ResolveStatus::MissingHistory
            });
        }

        if step_idx + 1 == history.len() {
            return Ok(FrontierState {
                final_step: step_idx,
                candidates: next_results,
                lineage: result_lineage,
            });
        }

        let next_source = query.step_sources.get(step_idx + 1).copied().unwrap_or(0);
        let mut next_frontier = BTreeSet::new();
        let mut next_lineage: BTreeMap<TopoTag, BTreeSet<PersistentRef>> = BTreeMap::new();
        for res_id in next_results {
            let next_tag = A::tag_from_id(next_source, res_id);
            next_frontier.insert(next_tag);
            let entry = next_lineage.entry(next_tag).or_default();
            if let Some(refs) = result_lineage.remove(&res_id) {
                entry.extend(refs);
            }
            if let Some(res_pref) = tables.result_ref(res_id) {
                entry.insert(res_pref);
            }
        }
        cur_frontier = next_frontier;
        cur_lineage = next_lineage;
    }

    Err(ResolveStatus::MissingHistory)
}

fn score_candidate_tiers<A: EntityAdapter>(
    model: Option<&BrepModel>,
    last_hist: &EvolutionHistory,
    final_source: u32,
    cand_id: A::Id,
    cand_sig: &Option<A::Sig>,
    query: &ResolveQuery<A::Sig>,
    final_lineage: &BTreeMap<A::Id, BTreeSet<PersistentRef>>,
) -> Result<ProvenanceAdjacencyRank, BrepError> {
    let last_tables = A::tables(last_hist);
    let prov_score = if let Some(q_ref) = &query.persistent_ref {
        let direct = last_tables
            .result_ref(cand_id)
            .map_or(0, |r| score_persistent_ref(&r, q_ref));
        let lineage_best = final_lineage
            .get(&cand_id)
            .into_iter()
            .flat_map(|set| set.iter())
            .map(|r| score_persistent_ref(r, q_ref))
            .max()
            .unwrap_or(0);
        (direct, lineage_best)
    } else {
        (0, 0)
    };

    let check_adj =
        !query.expected_adjacency.is_empty() || !query.expected_tag_adjacency.is_empty();
    let adj_score = if check_adj {
        let mut adj_refs = last_tables.adjacency(cand_id).cloned().unwrap_or_default();
        let mut adj_tags = BTreeSet::new();
        if let Some(c_sig) = cand_sig {
            c_sig.extend_adj_refs(&mut adj_refs);
            c_sig.extend_adj_tags(&mut adj_tags);
        }
        if let Some(m) = model {
            let (m_refs, m_tags) = A::model_neighbors(m, last_hist, final_source, cand_id)?;
            adj_refs.extend(m_refs);
            adj_tags.extend(m_tags);
        }

        let exact_hits = query
            .expected_adjacency
            .iter()
            .filter(|r| adj_refs.contains(r))
            .count();
        let root_hits = query
            .expected_adjacency
            .iter()
            .filter(|qr| adj_refs.iter().any(|cr| cr.same_root(qr)))
            .count();
        let tag_hits = query
            .expected_tag_adjacency
            .iter()
            .filter(|t| adj_tags.contains(t))
            .count();
        let sym_diff_refs = adj_refs
            .symmetric_difference(&query.expected_adjacency)
            .count();
        let sym_diff_tags = adj_tags
            .symmetric_difference(&query.expected_tag_adjacency)
            .count();
        (
            exact_hits,
            root_hits + tag_hits,
            -((sym_diff_refs + sym_diff_tags) as isize),
        )
    } else {
        (0, 0, 0)
    };

    Ok(ProvenanceAdjacencyRank {
        prov_score,
        adj_score,
    })
}

fn resolve_chain<A: EntityAdapter>(
    model: Option<&BrepModel>,
    history: &[EvolutionHistory],
    query: &ResolveQuery<A::Sig>,
) -> Result<ResolveStatus<A::Id>, BrepError> {
    if history.is_empty() {
        return Ok(ResolveStatus::MissingHistory);
    }

    let Some(seed) = seed_frontier::<A>(history, query) else {
        return Ok(ResolveStatus::MissingHistory);
    };

    let frontier_state = match seed {
        SeedState::AtSource { step, frontier } => {
            let Some(step_hist) = history.get(step) else {
                return Ok(ResolveStatus::MissingHistory);
            };
            let mut lin: BTreeMap<TopoTag, BTreeSet<PersistentRef>> = BTreeMap::new();
            let tables = A::tables(step_hist);
            for &tag in &frontier {
                let mut set = BTreeSet::new();
                if let Some(pref) = tables.source_ref(tag) {
                    set.insert(pref);
                }
                lin.insert(tag, set);
            }
            match propagate_frontier::<A>(history, query, step, frontier, lin) {
                Ok(out) => out,
                Err(status) => return Ok(status),
            }
        }
        SeedState::FromResult {
            step,
            results,
            mut lineage,
        } => {
            if step + 1 >= history.len() {
                FrontierState {
                    final_step: step,
                    candidates: results,
                    lineage,
                }
            } else {
                let next_source = query.step_sources.get(step + 1).copied().unwrap_or(0);
                let mut next_frontier = BTreeSet::new();
                let mut next_lin = BTreeMap::new();
                for id in results {
                    let tag = A::tag_from_id(next_source, id);
                    next_frontier.insert(tag);
                    let set = lineage.remove(&id).unwrap_or_default();
                    next_lin.insert(tag, set);
                }
                match propagate_frontier::<A>(history, query, step + 1, next_frontier, next_lin) {
                    Ok(out) => out,
                    Err(status) => return Ok(status),
                }
            }
        }
    };

    let final_step_idx = frontier_state.final_step;
    let final_candidates = frontier_state.candidates;
    let final_lineage = frontier_state.lineage;

    let Some(last_hist) = history.get(final_step_idx) else {
        return Ok(ResolveStatus::MissingHistory);
    };
    let last_tables = A::tables(last_hist);
    let final_source = query.step_sources.get(final_step_idx).copied().unwrap_or(0);

    if let Some(q_sig) = &query.signature
        && q_sig.sig_distance(q_sig).is_none()
    {
        return Ok(ResolveStatus::IncompatibleGeometry);
    }

    let live_ids: Vec<A::Id> = match model {
        Some(m) => final_candidates
            .into_iter()
            .filter(|&id| A::is_live(m, id))
            .collect(),
        None => final_candidates.into_iter().collect(),
    };
    if live_ids.is_empty() {
        return Ok(ResolveStatus::MissingHistory);
    }

    select_best_candidate::<A>(
        model,
        last_hist,
        last_tables,
        final_source,
        live_ids,
        query,
        &final_lineage,
    )
}

fn select_best_candidate<A: EntityAdapter>(
    model: Option<&BrepModel>,
    last_hist: &EvolutionHistory,
    last_tables: &EntityTables<A::Id, A::Sig>,
    final_source: u32,
    live_ids: Vec<A::Id>,
    query: &ResolveQuery<A::Sig>,
    final_lineage: &BTreeMap<A::Id, BTreeSet<PersistentRef>>,
) -> Result<ResolveStatus<A::Id>, BrepError> {
    let mut ranked: Vec<RankedCandidate<A>> = Vec::with_capacity(live_ids.len());
    let mut saw_any_cand_sig = false;

    for cand_id in live_ids {
        let mut cand_sig = last_tables.signature(cand_id).cloned();
        if cand_sig.is_none()
            && let Some(m) = model
        {
            cand_sig = Some(A::signature_from_model(m, final_source, cand_id)?);
        }

        let geom_rank = match (&query.signature, &cand_sig) {
            (Some(q_sig), Some(c_sig)) => {
                saw_any_cand_sig = true;
                let Some(dist) = q_sig.sig_distance(c_sig) else {
                    continue;
                };
                (0u8, dist)
            }
            (Some(_), None) => (1u8, f64::INFINITY),
            (None, _) => (0u8, 0.0),
        };

        let tier_rank = score_candidate_tiers::<A>(
            model,
            last_hist,
            final_source,
            cand_id,
            &cand_sig,
            query,
            final_lineage,
        )?;

        ranked.push(RankedCandidate {
            id: cand_id,
            prov_score: tier_rank.prov_score,
            adj_score: tier_rank.adj_score,
            geom_rank,
            sig: cand_sig,
        });
    }

    if ranked.is_empty() {
        return Ok(if saw_any_cand_sig {
            ResolveStatus::IncompatibleGeometry
        } else {
            ResolveStatus::MissingHistory
        });
    }

    ranked.sort_by(cmp_candidate);
    let count = ranked.len();
    match ranked.as_slice() {
        [] => Ok(ResolveStatus::MissingHistory),
        [only] => Ok(ResolveStatus::Resolved {
            id: only.id,
            stage: DisambiguationStage::Unambiguous,
            candidates: 1,
        }),
        [best, second, ..] => {
            let stage = if best.prov_score > second.prov_score {
                DisambiguationStage::SemanticProvenance
            } else if best.adj_score > second.adj_score {
                DisambiguationStage::Adjacency
            } else if cmp_geom_rank(best.geom_rank, second.geom_rank) == Ordering::Less {
                DisambiguationStage::GeometricSignature
            } else {
                DisambiguationStage::DeterministicTieBreak
            };

            Ok(ResolveStatus::Resolved {
                id: best.id,
                stage,
                candidates: count,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::f64::consts::{FRAC_PI_2, TAU};

    use cadr_predicates::ExactRational;

    use super::{
        DisambiguationStage, EdgeQuery, FaceQuery, ResolveStatus, VertexQuery, resolve_edge,
        resolve_edge_in_model, resolve_face, resolve_face_in_model, resolve_vertex,
        resolve_vertex_in_model,
    };
    use crate::arena::{EdgeId, FaceId, SolidId, VertexId};
    use crate::boolean::{BooleanOp, boolean_solids};
    use crate::error::BrepError;
    use crate::history::{
        EdgeEvolution, EdgeSignature, EntityKind, EvolutionHistory, EvolutionKind, FaceEvolution,
        FaceSignature, LocalRole, OriginFeature, PersistentRef, TopoTag, VertexEvolution,
        VertexSignature,
    };
    use crate::surface::{Curve, CurveKind, SurfaceKind};
    use crate::topology::{BrepModel, Edge};

    fn extract_solid_faces(model: &BrepModel, solid: SolidId) -> Result<Vec<FaceId>, BrepError> {
        let s = model
            .solids
            .get(solid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing solid".to_string()))?;
        let sh = model
            .shells
            .get(s.outer_shell)
            .ok_or_else(|| BrepError::InvalidEntityId("missing shell".to_string()))?;
        Ok(sh.faces.clone())
    }

    fn extract_solid_edges_and_verts(
        model: &BrepModel,
        faces: &[FaceId],
    ) -> Result<(BTreeSet<EdgeId>, BTreeSet<VertexId>), BrepError> {
        let mut edges = BTreeSet::new();
        let mut verts = BTreeSet::new();
        for &fid in faces {
            let f = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId("missing face".to_string()))?;
            for ce_id in model.loop_coedges(f.outer_loop)? {
                let ce = model
                    .coedges
                    .get(ce_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing coedge".to_string()))?;
                let e = model
                    .edges
                    .get(ce.edge)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
                edges.insert(ce.edge);
                verts.insert(e.start);
                verts.insert(e.end);
            }
        }
        Ok((edges, verts))
    }

    fn find_top_face(model: &BrepModel, faces: &[FaceId]) -> Result<FaceId, BrepError> {
        for &fid in faces {
            let sig = FaceSignature::from_model(model, fid)?;
            if sig.normal[2] > 0.9 {
                return Ok(fid);
            }
        }
        Err(BrepError::BooleanError("missing top face".to_string()))
    }

    #[test]
    fn scenario_1_arena_index_shift_survival() -> Result<(), BrepError> {
        let mut model_a = BrepModel::new();
        let solid_a = model_a.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let faces_a = extract_solid_faces(&model_a, solid_a)?;
        let top_a = find_top_face(&model_a, &faces_a)?;
        let top_sig_a = FaceSignature::from_model(&model_a, top_a)?;
        let (edges_a, verts_a) = extract_solid_edges_and_verts(&model_a, &faces_a)?;
        let first_edge_a = *edges_a
            .first()
            .ok_or_else(|| BrepError::BooleanError("no edge in box A".to_string()))?;
        let first_vert_a = *verts_a
            .first()
            .ok_or_else(|| BrepError::BooleanError("no vertex in box A".to_string()))?;
        let edge_sig_a = EdgeSignature::from_model(&model_a, 0, first_edge_a)?;
        let vert_sig_a = VertexSignature::from_model(&model_a, 0, first_vert_a)?;

        // Build model_b with prior dummy solids removed to shift arena indices and generations.
        let mut model_b = BrepModel::new();
        let dummy1 = model_b.make_box([100.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let dummy2 = model_b.make_box([200.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let d_faces = extract_solid_faces(&model_b, dummy1)?;
        for df in d_faces {
            model_b.faces.remove(df);
        }
        let d2_faces = extract_solid_faces(&model_b, dummy2)?;
        for df in d2_faces {
            model_b.faces.remove(df);
        }

        let solid_b = model_b.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let faces_b = extract_solid_faces(&model_b, solid_b)?;
        let top_b = find_top_face(&model_b, &faces_b)?;
        assert_ne!(top_a, top_b);

        let op = OriginFeature::new(1, 0);
        let top_ref = PersistentRef::root(op, EntityKind::Face, LocalRole::CapEnd { index: 0 });
        let edge_ref = PersistentRef::root(op, EntityKind::Edge, LocalRole::Side { index: 0 });
        let vert_ref = PersistentRef::root(op, EntityKind::Vertex, LocalRole::Corner { index: 0 });

        let (edges_b, verts_b) = extract_solid_edges_and_verts(&model_b, &faces_b)?;
        let mut matching_edge_b = None;
        for eb in edges_b {
            let es = EdgeSignature::from_model(&model_b, 0, eb)?;
            if es.distance(&edge_sig_a).is_some_and(|d| d < 1e-12) {
                matching_edge_b = Some(eb);
                break;
            }
        }
        let edge_b = matching_edge_b
            .ok_or_else(|| BrepError::BooleanError("missing matching edge in B".to_string()))?;
        assert_ne!(first_edge_a, edge_b);

        let mut matching_vert_b = None;
        for vb in verts_b {
            let vs = VertexSignature::from_model(&model_b, 0, vb)?;
            if vs.distance(&vert_sig_a).is_some_and(|d| d < 1e-12) {
                matching_vert_b = Some(vb);
                break;
            }
        }
        let vert_b = matching_vert_b
            .ok_or_else(|| BrepError::BooleanError("missing matching vertex in B".to_string()))?;

        let mut hist = EvolutionHistory::new();
        let src_face_tag = TopoTag::from_face(0, top_a);
        hist.push_face(FaceEvolution {
            source: src_face_tag,
            kind: EvolutionKind::Modified,
            results: vec![top_b],
            signature: Some(top_sig_a.clone()),
        });
        hist.record_face_source_ref(src_face_tag, top_ref);
        hist.record_face_result_ref(top_b, top_ref);

        let src_edge_tag = TopoTag::from_edge(0, first_edge_a);
        hist.push_edge(EdgeEvolution {
            source: src_edge_tag,
            kind: EvolutionKind::Modified,
            results: vec![edge_b],
            signature: Some(edge_sig_a.clone()),
        });
        hist.record_edge_source_ref(src_edge_tag, edge_ref);
        hist.record_edge_result_ref(edge_b, edge_ref);

        let src_vert_tag = TopoTag::from_vertex(0, first_vert_a);
        hist.push_vertex(VertexEvolution {
            source: src_vert_tag,
            kind: EvolutionKind::Modified,
            results: vec![vert_b],
            signature: Some(vert_sig_a.clone()),
        });
        hist.record_vertex_source_ref(src_vert_tag, vert_ref);
        hist.record_vertex_result_ref(vert_b, vert_ref);

        let fq = FaceQuery::from_ref(top_ref).with_signature(top_sig_a);
        assert_eq!(
            resolve_face_in_model(&model_b, &[hist.clone()], &fq)?,
            ResolveStatus::Resolved {
                id: top_b,
                stage: DisambiguationStage::Unambiguous,
                candidates: 1,
            }
        );

        let eq = EdgeQuery::from_ref(edge_ref).with_signature(edge_sig_a);
        assert_eq!(
            resolve_edge_in_model(&model_b, &[hist.clone()], &eq)?,
            ResolveStatus::Resolved {
                id: edge_b,
                stage: DisambiguationStage::Unambiguous,
                candidates: 1,
            }
        );

        let vq = VertexQuery::from_ref(vert_ref).with_signature(vert_sig_a);
        assert_eq!(
            resolve_vertex_in_model(&model_b, &[hist], &vq)?,
            ResolveStatus::Resolved {
                id: vert_b,
                stage: DisambiguationStage::Unambiguous,
                candidates: 1,
            }
        );

        // Also test live Boolean operation history resolution across real model shift.
        let mut bool_model_b = BrepModel::new();
        let cutter = bool_model_b.make_box([2.0, 2.0, -2.0], [6.0, 6.0, 14.0])?;
        let (out_model, bool_hist) = boolean_solids(
            &model_a,
            solid_a,
            &bool_model_b,
            cutter,
            BooleanOp::Difference,
        )?;
        let top_sig_query = FaceSignature::from_model(&model_a, top_a)?;
        let res = resolve_face_in_model(
            &out_model,
            &[bool_hist],
            &FaceQuery::new(TopoTag::from_face(0, top_a)).with_signature(top_sig_query),
        )?;
        assert!(matches!(res, ResolveStatus::Resolved { .. }));
        Ok(())
    }

    #[test]
    fn scenario_2_edge_signature_flip_and_closed_circle_normalization() -> Result<(), BrepError> {
        let mut model = BrepModel::new();

        // 1. Line edge forward vs reversed with -0.0 coordinates.
        let va0 = model.add_vertex([-0.0, 2.0, 3.0])?;
        let va1 = model.add_vertex([4.0, -0.0, 3.0])?;
        let c_fwd = Curve::line([0.0, 2.0, 3.0], [4.0, -2.0, 0.0])?;
        assert_eq!(c_fwd.kind(), CurveKind::Line);
        let len_line = (16.0_f64 + 4.0).sqrt();
        let e_fwd = model.edges.insert(Edge {
            start: va0,
            end: va1,
            curve: c_fwd,
            t_range: (0.0, len_line),
            radial_head: None,
        });

        let c_rev = Curve::line([4.0, 0.0, 3.0], [-4.0, 2.0, 0.0])?;
        let e_rev = model.edges.insert(Edge {
            start: va1,
            end: va0,
            curve: c_rev,
            t_range: (0.0, len_line),
            radial_head: None,
        });

        let sig_fwd = EdgeSignature::from_model(&model, 0, e_fwd)?;
        let sig_rev = EdgeSignature::from_model(&model, 0, e_rev)?;
        for p in sig_fwd.endpoints.iter().chain(sig_fwd.tangents.iter()) {
            for &coord in p {
                assert_ne!(coord.to_bits(), (-0.0_f64).to_bits());
            }
        }
        assert_eq!(sig_fwd.endpoints, sig_rev.endpoints);
        assert_eq!(sig_fwd.tangents, sig_rev.tangents);
        assert_eq!(sig_fwd.midpoint, sig_rev.midpoint);
        assert_eq!(sig_fwd.distance(&sig_rev), Some(0.0));

        // 2. Quarter circle arc forward vs reversed.
        let r = 3.0;
        let vc0 = model.add_vertex([r, 0.0, 0.0])?;
        let vc1 = model.add_vertex([0.0, r, 0.0])?;
        let arc_fwd = Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), r)?;
        assert_eq!(arc_fwd.kind(), CurveKind::Circle);
        let arc_rev = Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], Some([0.0, 1.0, 0.0]), r)?;
        let e_arc_fwd = model.edges.insert(Edge {
            start: vc0,
            end: vc1,
            curve: arc_fwd,
            t_range: (0.0, FRAC_PI_2),
            radial_head: None,
        });
        let e_arc_rev = model.edges.insert(Edge {
            start: vc1,
            end: vc0,
            curve: arc_rev,
            t_range: (0.0, FRAC_PI_2),
            radial_head: None,
        });
        let sa_fwd = EdgeSignature::from_model(&model, 0, e_arc_fwd)?;
        let sa_rev = EdgeSignature::from_model(&model, 0, e_arc_rev)?;
        assert!(sa_fwd.distance(&sa_rev).is_some_and(|d| d < 1e-12));

        // 3. Closed full circle with opposite axis orientations (+Z vs -Z).
        let v_seam = model.add_vertex([r, 0.0, 0.0])?;
        let full_fwd = Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), r)?;
        let full_rev = Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], Some([1.0, 0.0, 0.0]), r)?;
        let e_full_fwd = model.edges.insert(Edge {
            start: v_seam,
            end: v_seam,
            curve: full_fwd,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let e_full_rev = model.edges.insert(Edge {
            start: v_seam,
            end: v_seam,
            curve: full_rev,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let sf_fwd = EdgeSignature::from_model(&model, 0, e_full_fwd)?;
        let sf_rev = EdgeSignature::from_model(&model, 0, e_full_rev)?;
        assert!(sf_fwd.tangents[0][1] > 0.999);
        assert!(sf_rev.tangents[0][1] > 0.999);
        assert!(sf_fwd.distance(&sf_rev).is_some_and(|d| d < 1e-12));

        // 4. Ellipse and NURBS kind tags plus Line vs Circle incompatibility.
        let ell = Curve::ellipse([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 4.0, 2.0)?;
        assert_eq!(ell.kind(), CurveKind::Ellipse);
        assert!(sig_fwd.distance(&sf_fwd).is_none());
        Ok(())
    }

    #[test]
    fn scenario_3_vertex_exact_rational_and_incident_sets() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let solid = model.make_box([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])?;
        let faces = extract_solid_faces(&model, solid)?;
        let (_, verts) = extract_solid_edges_and_verts(&model, &faces)?;
        assert_eq!(verts.len(), 8);

        let corner_v = *verts
            .first()
            .ok_or_else(|| BrepError::BooleanError("missing corner vertex".to_string()))?;
        let sig = VertexSignature::from_model(&model, 0, corner_v)?;
        assert!(sig.exact_position.is_some());
        assert_eq!(sig.incident_edges.len(), 3);
        assert_eq!(sig.incident_faces.len(), 3);

        // Exact rational equality yields 0.0 even when cached f64 differs slightly.
        let mut perturbed = sig.clone();
        perturbed.position[0] += 1e-6;
        assert_eq!(sig.distance(&perturbed), Some(0.0));

        // Different exact rationals fall back to Euclidean f64 distance.
        let third = ExactRational::new(1_i64.into(), 3_i64.into())?;
        let v_a =
            model.add_vertex_exact([third.clone(), ExactRational::zero(), ExactRational::zero()]);
        let v_b = model.add_vertex_exact([
            ExactRational::from(4),
            ExactRational::from(3),
            ExactRational::zero(),
        ]);
        let va_sig = VertexSignature::from_model(&model, 0, v_a)?;
        let vb_sig = VertexSignature::from_model(&model, 0, v_b)?;
        let expected_d = (4.0_f64 - (1.0 / 3.0)).hypot(3.0);
        let d = va_sig
            .distance(&vb_sig)
            .ok_or_else(|| BrepError::BooleanError("expected vertex distance".to_string()))?;
        assert!((d - expected_d).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn scenario_4_split_partial_delete_and_m_to_1_merge_chains() -> Result<(), BrepError> {
        let f0 = FaceId::new(1, 0);
        let f1 = FaceId::new(2, 0);
        let f2 = FaceId::new(3, 0);
        let f3 = FaceId::new(4, 0);

        // Step 0: f0 splits into [f1, f2].
        let mut h0 = EvolutionHistory::new();
        h0.push_face(FaceEvolution {
            source: TopoTag::from_face(0, f0),
            kind: EvolutionKind::Modified,
            results: vec![f1, f2],
            signature: None,
        });

        // Step 1: f1 is deleted, f2 survives as f3.
        let mut h1 = EvolutionHistory::new();
        h1.push_face(FaceEvolution {
            source: TopoTag::from_face(0, f1),
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: None,
        });
        h1.push_face(FaceEvolution {
            source: TopoTag::from_face(0, f2),
            kind: EvolutionKind::Modified,
            results: vec![f3],
            signature: None,
        });

        let res = resolve_face(
            &[h0.clone(), h1.clone()],
            &FaceQuery::new(TopoTag::from_face(0, f0)),
        );
        assert_eq!(
            res,
            ResolveStatus::Resolved {
                id: f3,
                stage: DisambiguationStage::Unambiguous,
                candidates: 1,
            }
        );

        // Step 2: f3 deleted -> Deleted { at_step: 2 }.
        let mut h2 = EvolutionHistory::new();
        h2.push_face(FaceEvolution {
            source: TopoTag::from_face(0, f3),
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: None,
        });
        assert_eq!(
            resolve_face(&[h0, h1, h2], &FaceQuery::new(TopoTag::from_face(0, f0))),
            ResolveStatus::Deleted { at_step: 2 }
        );

        // M -> 1 merge chain for faces, edges, and vertices.
        let op0 = OriginFeature::new(7, 0);
        let op1 = OriginFeature::new(8, 1);
        let ref_a = PersistentRef::root(op0, EntityKind::Face, LocalRole::Side { index: 0 });
        let ref_b = PersistentRef::root(op0, EntityKind::Face, LocalRole::Side { index: 1 });
        let fa = FaceId::new(10, 0);
        let fb = FaceId::new(11, 0);
        let f_merged = FaceId::new(12, 0);
        let f_split0 = FaceId::new(13, 0);
        let f_split1 = FaceId::new(14, 0);

        let mut hm0 = EvolutionHistory::new();
        let ta = TopoTag::from_face(0, fa);
        let tb = TopoTag::from_face(0, fb);
        hm0.record_face_source_ref(ta, ref_a);
        hm0.record_face_source_ref(tb, ref_b);
        hm0.push_face(FaceEvolution {
            source: ta,
            kind: EvolutionKind::Modified,
            results: vec![f_merged],
            signature: None,
        });
        hm0.push_face(FaceEvolution {
            source: tb,
            kind: EvolutionKind::Modified,
            results: vec![f_merged],
            signature: None,
        });
        hm0.record_face_merge(f_merged, [ta, tb]);
        hm0.record_face_result_ref(f_merged, ref_a);

        // Querying ref_b resolves cleanly through M -> 1 merge to single deduplicated f_merged.
        assert_eq!(
            resolve_face(&[hm0.clone()], &FaceQuery::from_ref(ref_b)),
            ResolveStatus::Resolved {
                id: f_merged,
                stage: DisambiguationStage::Unambiguous,
                candidates: 1,
            }
        );

        // Next step splits f_merged into f_split0 and f_split1.
        let mut hm1 = EvolutionHistory::new();
        hm1.push_face(FaceEvolution {
            source: TopoTag::from_face(0, f_merged),
            kind: EvolutionKind::Modified,
            results: vec![f_split0, f_split1],
            signature: None,
        });
        hm1.record_face_result_ref(f_split0, ref_a.derive_split(op1, 0));
        hm1.record_face_result_ref(f_split1, ref_b.derive_split(op1, 1));

        assert_eq!(
            resolve_face(
                &[hm0, hm1],
                &FaceQuery::new(tb).with_persistent_ref(ref_b.derive_split(op1, 1)),
            ),
            ResolveStatus::Resolved {
                id: f_split1,
                stage: DisambiguationStage::SemanticProvenance,
                candidates: 2,
            }
        );

        // Edge & Vertex multi-step resolution.
        let e0 = EdgeId::new(1, 0);
        let e1 = EdgeId::new(2, 0);
        let mut he = EvolutionHistory::new();
        he.push_edge(EdgeEvolution {
            source: TopoTag::from_edge(0, e0),
            kind: EvolutionKind::Modified,
            results: vec![e1],
            signature: None,
        });
        assert_eq!(
            resolve_edge(&[he], &EdgeQuery::new(TopoTag::from_edge(0, e0))),
            ResolveStatus::Resolved {
                id: e1,
                stage: DisambiguationStage::Unambiguous,
                candidates: 1,
            }
        );

        let v0 = VertexId::new(1, 0);
        let v1 = VertexId::new(3, 0);
        let mut hv = EvolutionHistory::new();
        hv.push_vertex(VertexEvolution {
            source: TopoTag::from_vertex(0, v0),
            kind: EvolutionKind::Modified,
            results: vec![v1],
            signature: None,
        });
        assert_eq!(
            resolve_vertex(&[hv], &VertexQuery::new(TopoTag::from_vertex(0, v0))),
            ResolveStatus::Resolved {
                id: v1,
                stage: DisambiguationStage::Unambiguous,
                candidates: 1,
            }
        );
        Ok(())
    }

    #[test]
    fn scenario_5_symmetric_face_3_tier_disambiguation() -> Result<(), BrepError> {
        let op_root = OriginFeature::new(10, 0);
        let op_split = OriginFeature::new(11, 1);
        let root_ref =
            PersistentRef::root(op_root, EntityKind::Face, LocalRole::CapEnd { index: 0 });
        let ref_left = root_ref.derive_split(op_split, 0);
        let ref_right = root_ref.derive_split(op_split, 1);

        let adj_left = PersistentRef::root(op_root, EntityKind::Face, LocalRole::Side { index: 0 });
        let adj_right =
            PersistentRef::root(op_root, EntityKind::Face, LocalRole::Side { index: 2 });
        let adj_shared =
            PersistentRef::root(op_root, EntityKind::Face, LocalRole::Side { index: 1 });

        let f_src = FaceId::new(1, 0);
        let f_left = FaceId::new(20, 0);
        let f_right = FaceId::new(10, 0);
        let src_tag = TopoTag::from_face(0, f_src);

        let sig_left = FaceSignature {
            kind: SurfaceKind::Plane,
            normal: [0.0, 0.0, 1.0],
            centroid: [-5.0, 0.0, 10.0],
            area: 25.0,
        };
        let sig_right = FaceSignature {
            kind: SurfaceKind::Plane,
            normal: [0.0, 0.0, 1.0],
            centroid: [5.0, 0.0, 10.0],
            area: 25.0,
        };

        let mut hist = EvolutionHistory::new();
        hist.push_face(FaceEvolution {
            source: src_tag,
            kind: EvolutionKind::Modified,
            results: vec![f_left, f_right],
            signature: None,
        });
        hist.record_face_source_ref(src_tag, root_ref);
        hist.record_face_result_ref(f_left, ref_left);
        hist.record_face_result_ref(f_right, ref_right);
        hist.record_face_signature(f_left, sig_left.clone());
        hist.record_face_signature(f_right, sig_right.clone());
        hist.record_face_adjacency(f_left, [adj_left, adj_shared]);
        hist.record_face_adjacency(f_right, [adj_right, adj_shared]);

        // Tier 1 (SemanticProvenance): beats even geometry closer to f_right.
        let q_tier1 = FaceQuery::new(src_tag)
            .with_persistent_ref(ref_left)
            .with_adjacency([adj_right, adj_shared])
            .with_signature(sig_right.clone());
        assert_eq!(
            resolve_face(std::slice::from_ref(&hist), &q_tier1),
            ResolveStatus::Resolved {
                id: f_left,
                stage: DisambiguationStage::SemanticProvenance,
                candidates: 2,
            }
        );

        // Tier 2 (Adjacency): root_ref ties Tier 1, adj_left beats geometry closer to f_right.
        let q_tier2 = FaceQuery::new(src_tag)
            .with_persistent_ref(root_ref)
            .with_adjacency([adj_left, adj_shared])
            .with_signature(sig_right);
        assert_eq!(
            resolve_face(std::slice::from_ref(&hist), &q_tier2),
            ResolveStatus::Resolved {
                id: f_left,
                stage: DisambiguationStage::Adjacency,
                candidates: 2,
            }
        );

        // Tier 3 (GeometricSignature): Tier 1 & Tier 2 tie; geometry closer to f_left wins.
        let q_tier3 = FaceQuery::new(src_tag)
            .with_persistent_ref(root_ref)
            .with_adjacency([adj_shared])
            .with_signature(FaceSignature {
                kind: SurfaceKind::Plane,
                normal: [0.0, 0.0, 1.0],
                centroid: [-4.5, 0.0, 10.0],
                area: 25.0,
            });
        assert_eq!(
            resolve_face(std::slice::from_ref(&hist), &q_tier3),
            ResolveStatus::Resolved {
                id: f_left,
                stage: DisambiguationStage::GeometricSignature,
                candidates: 2,
            }
        );

        // Tier 4 (DeterministicTieBreak): symmetric query equidistant from [-5,0,10] and [5,0,10].
        let q_tier4 = FaceQuery::new(src_tag)
            .with_persistent_ref(root_ref)
            .with_adjacency([adj_shared])
            .with_signature(FaceSignature {
                kind: SurfaceKind::Plane,
                normal: [0.0, 0.0, 1.0],
                centroid: [0.0, 0.0, 10.0],
                area: 25.0,
            });
        let r_order_ab = resolve_face(std::slice::from_ref(&hist), &q_tier4);

        // Reversed results vector order must produce the exact same deterministic winner.
        let mut hist_rev = hist;
        if let Some(first) = hist_rev.faces.first_mut() {
            first.results = vec![f_right, f_left];
        } else {
            return Err(BrepError::BooleanError("missing face entry".to_string()));
        }
        let r_order_ba = resolve_face(&[hist_rev], &q_tier4);
        assert_eq!(r_order_ab, r_order_ba);
        assert_eq!(
            r_order_ab,
            ResolveStatus::Resolved {
                id: f_left,
                stage: DisambiguationStage::DeterministicTieBreak,
                candidates: 2,
            }
        );

        // Live BrepModel fallback extraction for Tier 2 adjacency & Tier 3 geometry.
        let mut live_model = BrepModel::new();
        let s_left = live_model.make_box([-10.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let s_right = live_model.make_box([8.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let fl_live = find_top_face(&live_model, &extract_solid_faces(&live_model, s_left)?)?;
        let fr_live = find_top_face(&live_model, &extract_solid_faces(&live_model, s_right)?)?;
        let mut side_left_opt = None;
        for f in extract_solid_faces(&live_model, s_left)? {
            if FaceSignature::from_model(&live_model, f)?.normal[2].abs() < 0.1 {
                side_left_opt = Some(f);
                break;
            }
        }
        let side_left = side_left_opt
            .ok_or_else(|| BrepError::BooleanError("missing left neighbor".to_string()))?;

        let mut h_live = EvolutionHistory::new();
        h_live.push_face(FaceEvolution {
            source: src_tag,
            kind: EvolutionKind::Modified,
            results: vec![fl_live, fr_live],
            signature: None,
        });
        h_live.record_face_result_ref(side_left, adj_left);

        assert_eq!(
            resolve_face_in_model(
                &live_model,
                std::slice::from_ref(&h_live),
                &FaceQuery::new(src_tag).with_adjacency([adj_left]),
            )?,
            ResolveStatus::Resolved {
                id: fl_live,
                stage: DisambiguationStage::Adjacency,
                candidates: 2,
            }
        );

        let right_sig = FaceSignature::from_model(&live_model, fr_live)?;
        assert_eq!(
            resolve_face_in_model(
                &live_model,
                &[h_live],
                &FaceQuery::new(src_tag).with_signature(right_sig),
            )?,
            ResolveStatus::Resolved {
                id: fr_live,
                stage: DisambiguationStage::GeometricSignature,
                candidates: 2,
            }
        );
        Ok(())
    }

    #[test]
    fn scenario_6_deleted_missing_and_incompatible_rejections() -> Result<(), BrepError> {
        let f0 = FaceId::new(0, 0);
        let f1 = FaceId::new(1, 0);
        let f2 = FaceId::new(2, 0);
        let tag0 = TopoTag::from_face(0, f0);

        // 1. Empty history -> MissingHistory.
        assert_eq!(
            resolve_face(&[], &FaceQuery::new(tag0)),
            ResolveStatus::MissingHistory
        );

        // 2. Missing source tag -> MissingHistory.
        let mut h_other = EvolutionHistory::new();
        h_other.push_face(FaceEvolution {
            source: TopoTag::from_face(0, f2),
            kind: EvolutionKind::Modified,
            results: vec![f1],
            signature: None,
        });
        assert_eq!(
            resolve_face(&[h_other], &FaceQuery::new(tag0)),
            ResolveStatus::MissingHistory
        );

        // 3. Unknown PersistentRef with source: None -> MissingHistory.
        let unknown_ref = PersistentRef::root(
            OriginFeature::new(99, 0),
            EntityKind::Face,
            LocalRole::Body { index: 0 },
        );
        assert_eq!(
            resolve_face(
                &[EvolutionHistory::new()],
                &FaceQuery::from_ref(unknown_ref)
            ),
            ResolveStatus::MissingHistory
        );

        // 4. Deleted at step 0 vs step 1.
        let mut h_del0 = EvolutionHistory::new();
        h_del0.push_face(FaceEvolution {
            source: tag0,
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: None,
        });
        assert_eq!(
            resolve_face(&[h_del0], &FaceQuery::new(tag0)),
            ResolveStatus::Deleted { at_step: 0 }
        );

        let mut h_step0 = EvolutionHistory::new();
        h_step0.push_face(FaceEvolution {
            source: tag0,
            kind: EvolutionKind::Modified,
            results: vec![f1],
            signature: None,
        });
        let mut h_step1_del = EvolutionHistory::new();
        h_step1_del.push_face(FaceEvolution {
            source: TopoTag::from_face(0, f1),
            kind: EvolutionKind::Modified,
            results: Vec::new(),
            signature: None,
        });
        assert_eq!(
            resolve_face(&[h_step0.clone(), h_step1_del], &FaceQuery::new(tag0)),
            ResolveStatus::Deleted { at_step: 1 }
        );

        // 5. Missing gap at step 1 -> MissingHistory.
        assert_eq!(
            resolve_face(
                &[h_step0.clone(), EvolutionHistory::new()],
                &FaceQuery::new(tag0),
            ),
            ResolveStatus::MissingHistory
        );

        // 6. Incompatible geometry: SurfaceKind mismatch and flipped normal (dot < 0.5).
        let mut h_geom = h_step0;
        h_geom.record_face_signature(
            f1,
            FaceSignature {
                kind: SurfaceKind::Cylinder,
                normal: [1.0, 0.0, 0.0],
                centroid: [0.0, 0.0, 0.0],
                area: 10.0,
            },
        );
        let q_plane = FaceQuery::new(tag0).with_signature(FaceSignature {
            kind: SurfaceKind::Plane,
            normal: [1.0, 0.0, 0.0],
            centroid: [0.0, 0.0, 0.0],
            area: 10.0,
        });
        assert_eq!(
            resolve_face(std::slice::from_ref(&h_geom), &q_plane),
            ResolveStatus::IncompatibleGeometry
        );

        h_geom.record_face_signature(
            f1,
            FaceSignature {
                kind: SurfaceKind::Plane,
                normal: [-1.0, 0.0, 0.0],
                centroid: [0.0, 0.0, 0.0],
                area: 10.0,
            },
        );
        assert_eq!(
            resolve_face(std::slice::from_ref(&h_geom), &q_plane),
            ResolveStatus::IncompatibleGeometry
        );

        // 7. Edge CurveKind mismatch -> IncompatibleGeometry.
        let e0 = EdgeId::new(0, 0);
        let e1 = EdgeId::new(1, 0);
        let mut h_edge = EvolutionHistory::new();
        h_edge.push_edge(EdgeEvolution {
            source: TopoTag::from_edge(0, e0),
            kind: EvolutionKind::Modified,
            results: vec![e1],
            signature: None,
        });
        h_edge.record_edge_signature(
            e1,
            EdgeSignature {
                kind: CurveKind::Circle,
                adjacent_faces: BTreeSet::new(),
                adjacent_face_refs: BTreeSet::new(),
                endpoints: [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                tangents: [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
                midpoint: [-1.0, 0.0, 0.0],
                length: TAU,
            },
        );
        let eq_line = EdgeQuery::new(TopoTag::from_edge(0, e0)).with_signature(EdgeSignature {
            kind: CurveKind::Line,
            adjacent_faces: BTreeSet::new(),
            adjacent_face_refs: BTreeSet::new(),
            endpoints: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            tangents: [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            midpoint: [0.5, 0.0, 0.0],
            length: 1.0,
        });
        assert_eq!(
            resolve_edge(&[h_edge], &eq_line),
            ResolveStatus::IncompatibleGeometry
        );

        // 8. Stale FaceId against live BrepModel -> MissingHistory.
        let model = BrepModel::new();
        assert_eq!(
            resolve_face_in_model(&model, &[h_geom], &FaceQuery::new(tag0))?,
            ResolveStatus::MissingHistory
        );
        Ok(())
    }
}
