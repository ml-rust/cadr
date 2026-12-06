//! Solid hole feature (`hole_feature`) supporting simple, drilled, counterbored, and countersunk holes.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

use crate::arena::{EdgeId, FaceId, SolidId};
use crate::boolean::{BooleanOp, boolean_solids};
use crate::error::BrepError;
use crate::history::{
    EdgeSignature, EntityKind, EvolutionHistory, FaceSignature, LocalRole, OriginFeature,
    PersistentRef, TopoTag, VertexSignature,
};
use crate::surface::{check_finite3, dot3, normalize3, orthonormal_basis, sub3};
use crate::topology::BrepModel;

use super::profile::{
    DEGEN_LEN_TOL, Profile2d, ProfileLoop2d, ProfileSegment2d, collect_solid_adjacency,
};
use super::revolve::{RevolveConfig, revolve_profile};

/// Semantic role for the primary cylindrical hole barrel face.
pub const HOLE_WALL_ROLE: LocalRole = LocalRole::Semantic {
    namespace: 1,
    code: 1,
};

/// Semantic role for the enlarged upper counterbore cylindrical wall face.
pub const HOLE_CBORE_WALL_ROLE: LocalRole = LocalRole::Semantic {
    namespace: 1,
    code: 2,
};

/// Semantic role for a counterbore annular seat plane or countersink conical seat face.
pub const HOLE_SEAT_ROLE: LocalRole = LocalRole::Semantic {
    namespace: 1,
    code: 3,
};

/// Semantic role for a flat-bottomed blind hole floor face.
pub const HOLE_BOTTOM_ROLE: LocalRole = LocalRole::Semantic {
    namespace: 1,
    code: 4,
};

/// Semantic role for a conical drill-tip bottom face on a blind hole.
pub const HOLE_TIP_ROLE: LocalRole = LocalRole::Semantic {
    namespace: 1,
    code: 5,
};

const SEG_TOP_CAP: u32 = 90;
const SEG_AXIS: u32 = 91;
const SEG_WALL: u32 = 1;
const SEG_CBORE_WALL: u32 = 2;
const SEG_SEAT: u32 = 3;
const SEG_BOTTOM: u32 = 4;
const SEG_TIP: u32 = 5;

/// Parametric hole profile family and dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HoleKind {
    /// Straight cylindrical hole, either through or blind with optional conical drill point.
    ///
    /// When `tip_angle` is `Some(alpha)` on a blind hole, `depth` specifies the cylindrical
    /// body length from `entry_point` and the conical drill tip extends an additional
    /// `(diameter / 2) / (alpha / 2).tan()`.
    Simple {
        /// Primary hole bore diameter (`> 0`).
        diameter: f64,
        /// Axial cylindrical depth from `entry_point` (`None` for through-hole, `Some(> 0)` for blind).
        depth: Option<f64>,
        /// Optional included conical drill-point angle in radians `(0, PI)` for blind holes.
        tip_angle: Option<f64>,
    },
    /// Two-diameter stepped hole with an enlarged flat-bottomed upper counterbore pocket.
    Counterbore {
        /// Lower bore diameter (`> 0`).
        diameter: f64,
        /// Optional total depth from `entry_point` (`None` for through, `Some(> cbore_depth)` for blind).
        depth: Option<f64>,
        /// Enlarged upper counterbore diameter (`> diameter`).
        cbore_diameter: f64,
        /// Axial counterbore depth measured from `entry_point` (`> 0`).
        cbore_depth: f64,
    },
    /// Straight hole chamfered at entry by a conical countersink frustum.
    Countersink {
        /// Lower bore diameter (`> 0`).
        diameter: f64,
        /// Optional total depth from `entry_point` (`None` for through, `Some(> csink_height)` for blind).
        depth: Option<f64>,
        /// Countersink diameter at the `entry_point` plane (`> diameter`).
        csink_diameter: f64,
        /// Included cone angle in radians `(0, PI)`.
        csink_angle: f64,
    },
}

impl HoleKind {
    /// Creates a flat-bottomed through [`HoleKind::Simple`].
    #[inline]
    pub const fn through(diameter: f64) -> Self {
        Self::Simple {
            diameter,
            depth: None,
            tip_angle: None,
        }
    }

    /// Creates a flat-bottomed blind [`HoleKind::Simple`].
    #[inline]
    pub const fn blind(diameter: f64, depth: f64) -> Self {
        Self::Simple {
            diameter,
            depth: Some(depth),
            tip_angle: None,
        }
    }

    /// Creates a blind [`HoleKind::Simple`] with conical drill point `tip_angle`.
    #[inline]
    pub const fn blind_drilled(diameter: f64, depth: f64, tip_angle: f64) -> Self {
        Self::Simple {
            diameter,
            depth: Some(depth),
            tip_angle: Some(tip_angle),
        }
    }

    /// Creates a [`HoleKind::Counterbore`].
    #[inline]
    pub const fn counterbore(
        diameter: f64,
        depth: Option<f64>,
        cbore_diameter: f64,
        cbore_depth: f64,
    ) -> Self {
        Self::Counterbore {
            diameter,
            depth,
            cbore_diameter,
            cbore_depth,
        }
    }

    /// Creates a [`HoleKind::Countersink`].
    #[inline]
    pub const fn countersink(
        diameter: f64,
        depth: Option<f64>,
        csink_diameter: f64,
        csink_angle: f64,
    ) -> Self {
        Self::Countersink {
            diameter,
            depth,
            csink_diameter,
            csink_angle,
        }
    }
}

/// Complete placement, kind, and semantic origin specification for [`hole_feature`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoleSpec {
    /// Point on the solid entry surface where hole depth and entry diameter are measured.
    pub entry_point: [f64; 3],
    /// Drilling direction pointing into the solid along the hole axis.
    pub direction: [f64; 3],
    /// Hole type and dimensional parameters.
    pub kind: HoleKind,
    /// Originating modeling feature and step recorded in [`EvolutionHistory`].
    pub origin: OriginFeature,
}

impl HoleSpec {
    /// Creates a [`HoleSpec`].
    #[inline]
    pub const fn new(
        entry_point: [f64; 3],
        direction: [f64; 3],
        kind: HoleKind,
        origin: OriginFeature,
    ) -> Self {
        Self {
            entry_point,
            direction,
            kind,
            origin,
        }
    }
}

struct ValidatedHole {
    is_blind: bool,
    overhang: f64,
    z_through: f64,
}

/// Subtracts a revolved analytic hole cutter specified by `spec` from `solid` inside `model`.
///
/// Returns `(out_model, out_solid, history)` where `history` propagates both surviving parent
/// evolution mappings and semantic hole roles (`HOLE_WALL_ROLE`, `HOLE_CBORE_WALL_ROLE`,
/// `HOLE_SEAT_ROLE`, `HOLE_BOTTOM_ROLE`, `HOLE_TIP_ROLE`) plus geometric signatures.
pub fn hole_feature(
    model: &BrepModel,
    solid: SolidId,
    spec: HoleSpec,
) -> Result<(BrepModel, SolidId, EvolutionHistory), BrepError> {
    let _ = model.check_manifold_and_euler(solid)?;
    check_finite3(spec.entry_point, "hole entry_point")?;
    let d_unit = normalize3(spec.direction, "hole direction")?;

    let validated = validate_spec_and_bounds(model, solid, spec.entry_point, d_unit, spec.kind)?;
    let cutter_loop = build_cutter_rz_loop(spec.kind, &validated)?;

    let (r_dir, _) = orthonormal_basis(d_unit)?;
    let cutter_prof = Profile2d::new(spec.entry_point, r_dir, d_unit, cutter_loop, Vec::new())?;

    let mut cutter_model = BrepModel::new();
    let (cutter_solid, cutter_hist) = revolve_profile(
        &mut cutter_model,
        &cutter_prof,
        RevolveConfig::new(spec.entry_point, d_unit, TAU, spec.origin),
    )?;

    let (cutter_face_roles, cutter_edge_refs) = extract_cutter_role_maps(
        &cutter_model,
        cutter_solid,
        &cutter_hist,
        validated.is_blind,
        spec.origin,
    )?;

    let (out_model, mut history) = boolean_solids(
        model,
        solid,
        &cutter_model,
        cutter_solid,
        BooleanOp::Difference,
    )?;

    let out_solids: Vec<SolidId> = out_model.solids.iter().map(|(sid, _)| sid).collect();
    let [out_solid] = out_solids.as_slice() else {
        return Err(BrepError::DegenerateTopology(format!(
            "hole subtraction expected 1 resulting solid, got {}",
            out_solids.len()
        )));
    };
    let out_solid = *out_solid;
    let _ = out_model.check_manifold_and_euler(out_solid)?;

    let any_cutter_survived = history
        .faces
        .iter()
        .any(|fe| fe.source.source == 1 && !fe.results.is_empty());
    if !any_cutter_survived {
        return Err(BrepError::DegenerateTopology(
            "hole cutter does not intersect target solid".to_string(),
        ));
    }

    enrich_hole_history(
        &out_model,
        out_solid,
        spec.origin,
        &cutter_face_roles,
        &cutter_edge_refs,
        &mut history,
    )?;

    Ok((out_model, out_solid, history))
}

fn validate_spec_and_bounds(
    model: &BrepModel,
    solid: SolidId,
    entry_point: [f64; 3],
    d_unit: [f64; 3],
    kind: HoleKind,
) -> Result<ValidatedHole, BrepError> {
    let (outer_diam, is_blind, csink_overhang_cap) = match kind {
        HoleKind::Simple {
            diameter,
            depth,
            tip_angle,
        } => {
            check_pos_finite(diameter, "hole diameter")?;
            if let Some(d) = depth {
                check_pos_finite(d, "hole depth")?;
            }
            if let Some(alpha) = tip_angle {
                if depth.is_none() {
                    return Err(BrepError::DegenerateTopology(
                        "through-hole cannot specify tip_angle".to_string(),
                    ));
                }
                if !alpha.is_finite() || alpha <= DEGEN_LEN_TOL || alpha >= PI - DEGEN_LEN_TOL {
                    return Err(BrepError::DegenerateTopology(format!(
                        "hole tip_angle must be finite in (0, PI), got {alpha}"
                    )));
                }
            }
            (diameter, depth.is_some(), None)
        }
        HoleKind::Counterbore {
            diameter,
            depth,
            cbore_diameter,
            cbore_depth,
        } => {
            check_pos_finite(diameter, "hole diameter")?;
            check_pos_finite(cbore_diameter, "counterbore diameter")?;
            check_pos_finite(cbore_depth, "counterbore depth")?;
            if cbore_diameter <= diameter + DEGEN_LEN_TOL {
                return Err(BrepError::DegenerateTopology(format!(
                    "counterbore diameter ({cbore_diameter}) must exceed bore diameter ({diameter})"
                )));
            }
            if let Some(d) = depth {
                check_pos_finite(d, "counterbore total depth")?;
                if d <= cbore_depth + DEGEN_LEN_TOL {
                    return Err(BrepError::DegenerateTopology(format!(
                        "counterbore total depth ({d}) must exceed cbore_depth ({cbore_depth})"
                    )));
                }
            }
            (cbore_diameter, depth.is_some(), None)
        }
        HoleKind::Countersink {
            diameter,
            depth,
            csink_diameter,
            csink_angle,
        } => {
            check_pos_finite(diameter, "hole diameter")?;
            check_pos_finite(csink_diameter, "countersink diameter")?;
            if csink_diameter <= diameter + DEGEN_LEN_TOL {
                return Err(BrepError::DegenerateTopology(format!(
                    "countersink diameter ({csink_diameter}) must exceed bore diameter ({diameter})"
                )));
            }
            if !csink_angle.is_finite()
                || csink_angle <= DEGEN_LEN_TOL
                || csink_angle >= PI - DEGEN_LEN_TOL
            {
                return Err(BrepError::DegenerateTopology(format!(
                    "countersink angle must be finite in (0, PI), got {csink_angle}"
                )));
            }
            let half_tan = (0.5 * csink_angle).tan();
            let h_csink = 0.5 * (csink_diameter - diameter) / half_tan;
            if !h_csink.is_finite() || h_csink <= DEGEN_LEN_TOL {
                return Err(BrepError::DegenerateTopology(
                    "countersink cone axial height is degenerate".to_string(),
                ));
            }
            if let Some(d) = depth {
                check_pos_finite(d, "countersink total depth")?;
                if d <= h_csink + DEGEN_LEN_TOL {
                    return Err(BrepError::DegenerateTopology(format!(
                        "countersink total depth ({d}) must exceed countersink height ({h_csink:.6})"
                    )));
                }
            }
            let oh = (0.15 * csink_diameter / half_tan.max(0.25)).clamp(0.02, 0.5 * csink_diameter);
            (csink_diameter, depth.is_some(), Some(oh))
        }
    };

    let props = model.mass_properties(solid, 1.0)?;
    let (bmin, bmax) = props.bounding_box;
    let mut proj_min = f64::INFINITY;
    let mut proj_max = f64::NEG_INFINITY;
    for ix in [bmin[0], bmax[0]] {
        for iy in [bmin[1], bmax[1]] {
            for iz in [bmin[2], bmax[2]] {
                let s = dot3(sub3([ix, iy, iz], entry_point), d_unit);
                proj_min = proj_min.min(s);
                proj_max = proj_max.max(s);
            }
        }
    }
    if !proj_max.is_finite() || proj_max <= DEGEN_LEN_TOL {
        return Err(BrepError::DegenerateTopology(
            "hole direction does not enter target solid bounding box".to_string(),
        ));
    }

    let span = (proj_max - proj_min).max(outer_diam).max(1.0);
    let overhang = csink_overhang_cap.unwrap_or_else(|| (0.15 * span).clamp(0.05, 1.0));
    let exit_margin = (0.25 * span).clamp(0.1, 2.0);
    let z_through = proj_max + exit_margin;

    Ok(ValidatedHole {
        is_blind,
        overhang,
        z_through,
    })
}

fn check_pos_finite(val: f64, label: &str) -> Result<(), BrepError> {
    if !val.is_finite() || val <= DEGEN_LEN_TOL {
        return Err(BrepError::DegenerateTopology(format!(
            "{label} must be finite and positive, got {val}"
        )));
    }
    Ok(())
}

fn build_cutter_rz_loop(kind: HoleKind, v: &ValidatedHole) -> Result<ProfileLoop2d, BrepError> {
    let oh = v.overhang;
    let mut segs = Vec::with_capacity(6);
    let mut ids = Vec::with_capacity(6);

    match kind {
        HoleKind::Simple {
            diameter,
            depth,
            tip_angle: None,
        } => {
            let r = 0.5 * diameter;
            let z_end = depth.unwrap_or(v.z_through);
            push_poly_edges(
                &[
                    ([0.0, -oh], [r, -oh], SEG_TOP_CAP),
                    ([r, -oh], [r, z_end], SEG_WALL),
                    ([r, z_end], [0.0, z_end], SEG_BOTTOM),
                    ([0.0, z_end], [0.0, -oh], SEG_AXIS),
                ],
                &mut segs,
                &mut ids,
            );
        }
        HoleKind::Simple {
            diameter,
            depth: Some(d),
            tip_angle: Some(alpha),
        } => {
            let r = 0.5 * diameter;
            let h_tip = r / (0.5 * alpha).tan();
            let z_tip = d + h_tip;
            push_poly_edges(
                &[
                    ([0.0, -oh], [r, -oh], SEG_TOP_CAP),
                    ([r, -oh], [r, d], SEG_WALL),
                    ([r, d], [0.0, z_tip], SEG_TIP),
                    ([0.0, z_tip], [0.0, -oh], SEG_AXIS),
                ],
                &mut segs,
                &mut ids,
            );
        }
        HoleKind::Simple {
            depth: None,
            tip_angle: Some(_),
            ..
        } => {
            return Err(BrepError::DegenerateTopology(
                "through-hole cannot specify tip_angle".to_string(),
            ));
        }
        HoleKind::Counterbore {
            diameter,
            depth,
            cbore_diameter,
            cbore_depth,
        } => {
            let r = 0.5 * diameter;
            let r_cb = 0.5 * cbore_diameter;
            let z_end = match depth {
                Some(d) => d,
                None => v.z_through.max(cbore_depth + 0.5),
            };
            push_poly_edges(
                &[
                    ([0.0, -oh], [r_cb, -oh], SEG_TOP_CAP),
                    ([r_cb, -oh], [r_cb, cbore_depth], SEG_CBORE_WALL),
                    ([r_cb, cbore_depth], [r, cbore_depth], SEG_SEAT),
                    ([r, cbore_depth], [r, z_end], SEG_WALL),
                    ([r, z_end], [0.0, z_end], SEG_BOTTOM),
                    ([0.0, z_end], [0.0, -oh], SEG_AXIS),
                ],
                &mut segs,
                &mut ids,
            );
        }
        HoleKind::Countersink {
            diameter,
            depth,
            csink_diameter,
            csink_angle,
        } => {
            let r = 0.5 * diameter;
            let r_cs = 0.5 * csink_diameter;
            let half_tan = (0.5 * csink_angle).tan();
            let h_csink = (r_cs - r) / half_tan;
            let r_top = r_cs + oh * half_tan;
            let z_end = match depth {
                Some(d) => d,
                None => v.z_through.max(h_csink + 0.5),
            };
            push_poly_edges(
                &[
                    ([0.0, -oh], [r_top, -oh], SEG_TOP_CAP),
                    ([r_top, -oh], [r, h_csink], SEG_SEAT),
                    ([r, h_csink], [r, z_end], SEG_WALL),
                    ([r, z_end], [0.0, z_end], SEG_BOTTOM),
                    ([0.0, z_end], [0.0, -oh], SEG_AXIS),
                ],
                &mut segs,
                &mut ids,
            );
        }
    }

    ProfileLoop2d::new(segs, ids)
}

fn push_poly_edges(
    entries: &[([f64; 2], [f64; 2], u32)],
    segs: &mut Vec<ProfileSegment2d>,
    ids: &mut Vec<u32>,
) {
    for &(start, end, id) in entries {
        segs.push(ProfileSegment2d::Line { start, end });
        ids.push(id);
    }
}

fn seg_id_to_role(seg_id: u32, is_blind: bool) -> Option<LocalRole> {
    match seg_id {
        SEG_WALL => Some(HOLE_WALL_ROLE),
        SEG_CBORE_WALL => Some(HOLE_CBORE_WALL_ROLE),
        SEG_SEAT => Some(HOLE_SEAT_ROLE),
        SEG_BOTTOM if is_blind => Some(HOLE_BOTTOM_ROLE),
        SEG_TIP => Some(HOLE_TIP_ROLE),
        _ => None,
    }
}

type CutterRoleMaps = (
    BTreeMap<TopoTag, LocalRole>,
    BTreeMap<TopoTag, PersistentRef>,
);

fn extract_cutter_role_maps(
    cutter_model: &BrepModel,
    cutter_solid: SolidId,
    cutter_hist: &EvolutionHistory,
    is_blind: bool,
    origin: OriginFeature,
) -> Result<CutterRoleMaps, BrepError> {
    let solid = cutter_model.solids.get(cutter_solid).ok_or_else(|| {
        BrepError::InvalidEntityId(format!("missing cutter solid {cutter_solid:?}"))
    })?;
    let mut face_roles: BTreeMap<TopoTag, LocalRole> = BTreeMap::new();
    let mut seen_edges: BTreeSet<EdgeId> = BTreeSet::new();

    for sid in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
        let sh = cutter_model
            .shells
            .get(sid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing cutter shell {sid:?}")))?;
        for &fid in &sh.faces {
            if let Some(pref) = cutter_hist.face_result_ref(fid)
                && let LocalRole::Side { index } = pref.role
                && let Some(role) = seg_id_to_role(index, is_blind)
            {
                face_roles.insert(TopoTag::from_face(1, fid), role);
            }
            let face = cutter_model.faces.get(fid).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing cutter face {fid:?}"))
            })?;
            for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
                for ce_id in cutter_model.loop_coedges(lid)? {
                    let ce = cutter_model.coedges.get(ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing cutter coedge {ce_id:?}"))
                    })?;
                    seen_edges.insert(ce.edge);
                }
            }
        }
    }

    let mut edge_refs: BTreeMap<TopoTag, PersistentRef> = BTreeMap::new();
    for eid in seen_edges {
        if let Some(pref) = cutter_hist.edge_result_ref(eid) {
            let mapped = match pref.role {
                LocalRole::Seam { index } => seg_id_to_role(index, is_blind).map(|r| match r {
                    LocalRole::Semantic { namespace, code } => LocalRole::Semantic {
                        namespace,
                        code: 100 + code,
                    },
                    other => other,
                }),
                LocalRole::Side { index } => seg_id_to_role(index, is_blind).map(|r| match r {
                    LocalRole::Semantic { namespace, code } => LocalRole::Semantic {
                        namespace,
                        code: 200 + code,
                    },
                    other => other,
                }),
                _ => None,
            };
            if let Some(role) = mapped {
                edge_refs.insert(
                    TopoTag::from_edge(1, eid),
                    PersistentRef::root(origin, EntityKind::Edge, role),
                );
            }
        }
    }

    Ok((face_roles, edge_refs))
}

fn enrich_hole_history(
    out_model: &BrepModel,
    out_solid: SolidId,
    origin: OriginFeature,
    cutter_face_roles: &BTreeMap<TopoTag, LocalRole>,
    cutter_edge_refs: &BTreeMap<TopoTag, PersistentRef>,
    history: &mut EvolutionHistory,
) -> Result<(), BrepError> {
    let face_matches: Vec<(TopoTag, LocalRole, Vec<FaceId>)> = history
        .faces
        .iter()
        .filter_map(|fe| {
            cutter_face_roles
                .get(&fe.source)
                .map(|&role| (fe.source, role, fe.results.clone()))
        })
        .collect();
    let mut out_face_refs: BTreeMap<FaceId, PersistentRef> = BTreeMap::new();
    for (source, role, results) in face_matches {
        let root = PersistentRef::root(origin, EntityKind::Face, role);
        history.record_face_source_ref(source, root);
        if let [fid] = results.as_slice() {
            let fid = *fid;
            history.record_face_result_ref(fid, root);
            out_face_refs.insert(fid, root);
        } else {
            for (split_idx, fid) in results.into_iter().enumerate() {
                let s_u32 = u32::try_from(split_idx).map_err(|_| {
                    BrepError::DegenerateTopology("face split index overflows u32".to_string())
                })?;
                let derived = root.derive_split(origin, s_u32);
                history.record_face_result_ref(fid, derived);
                out_face_refs.insert(fid, derived);
            }
        }
    }

    let edge_matches: Vec<(TopoTag, PersistentRef, Vec<EdgeId>)> = history
        .edges
        .iter()
        .filter_map(|ee| {
            cutter_edge_refs
                .get(&ee.source)
                .map(|&root| (ee.source, root, ee.results.clone()))
        })
        .collect();
    let mut out_edge_refs: BTreeMap<EdgeId, PersistentRef> = BTreeMap::new();
    for (source, root, results) in edge_matches {
        history.record_edge_source_ref(source, root);
        if let [eid] = results.as_slice() {
            let eid = *eid;
            history.record_edge_result_ref(eid, root);
            out_edge_refs.insert(eid, root);
        } else {
            for (split_idx, eid) in results.into_iter().enumerate() {
                let s_u32 = u32::try_from(split_idx).map_err(|_| {
                    BrepError::DegenerateTopology("edge split index overflows u32".to_string())
                })?;
                let derived = root.derive_split(origin, s_u32);
                history.record_edge_result_ref(eid, derived);
                out_edge_refs.insert(eid, derived);
            }
        }
    }

    let adj = collect_solid_adjacency(out_model, out_solid)?;

    for fid in adj.faces {
        let sig = FaceSignature::from_model(out_model, fid)?;
        history.record_face_signature(fid, sig);
        if let Some(nbs) = adj.face_adj_faces.get(&fid) {
            let adj_refs: BTreeSet<PersistentRef> = nbs
                .iter()
                .filter_map(|nb| out_face_refs.get(nb).copied())
                .collect();
            if !adj_refs.is_empty() {
                history.record_face_adjacency(fid, adj_refs);
            }
        }
    }

    for eid in adj.edges {
        let mut sig = EdgeSignature::from_model(out_model, 0, eid)?;
        let adj_refs: BTreeSet<PersistentRef> = adj
            .edge_adj_faces
            .get(&eid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| out_face_refs.get(fid).copied())
            .collect();
        sig.adjacent_face_refs = adj_refs.clone();
        sig.canonicalize();
        history.record_edge_signature(eid, sig);
        if !adj_refs.is_empty() {
            history.record_edge_adjacency(eid, adj_refs);
        }
    }

    for vid in adj.vertices {
        let mut sig = VertexSignature::from_model(out_model, 0, vid)?;
        let inc_e: BTreeSet<PersistentRef> = adj
            .vertex_adj_edges
            .get(&vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|eid| out_edge_refs.get(eid).copied())
            .collect();
        let inc_f: BTreeSet<PersistentRef> = adj
            .vertex_adj_faces
            .get(&vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| out_face_refs.get(fid).copied())
            .collect();
        sig.incident_edge_refs = inc_e.clone();
        sig.incident_face_refs = inc_f.clone();
        history.record_vertex_signature(vid, sig);
        let adj_refs: BTreeSet<PersistentRef> = inc_e.into_iter().chain(inc_f).collect();
        if !adj_refs.is_empty() {
            history.record_vertex_adjacency(vid, adj_refs);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use super::{
        HOLE_BOTTOM_ROLE, HOLE_CBORE_WALL_ROLE, HOLE_SEAT_ROLE, HOLE_TIP_ROLE, HOLE_WALL_ROLE,
        HoleKind, HoleSpec, hole_feature,
    };
    use crate::error::BrepError;
    use crate::generators::extrude::{ExtrudeConfig, extrude_profile};
    use crate::generators::profile::{Profile2d, ProfileLoop2d};
    use crate::history::{
        DisambiguationStage, EntityKind, EvolutionHistory, FaceQuery, LocalRole, OriginFeature,
        PersistentRef, ResolveStatus, resolve_face_in_model,
    };
    use crate::surface::SurfaceKind;
    use crate::topology::BrepModel;

    fn make_test_plate(
        origin: OriginFeature,
        thickness: f64,
    ) -> Result<(BrepModel, crate::arena::SolidId, EvolutionHistory, f64), BrepError> {
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 12.0], [0.0, 12.0]])?;
        let prof = Profile2d::xy(outer, Vec::new())?;
        let mut model = BrepModel::new();
        let (solid, hist) = extrude_profile(
            &mut model,
            &prof,
            ExtrudeConfig::new(thickness, false, origin),
        )?;
        Ok((model, solid, hist, 20.0 * 12.0 * thickness))
    }

    fn assert_face_kind_via_chain(
        model: &BrepModel,
        chain: &[EvolutionHistory],
        origin: OriginFeature,
        role: LocalRole,
        expected_kind: SurfaceKind,
    ) -> Result<(), BrepError> {
        let res = resolve_face_in_model(
            model,
            chain,
            &FaceQuery::from_ref(PersistentRef::root(origin, EntityKind::Face, role)),
        )?;
        let ResolveStatus::Resolved {
            id,
            stage,
            candidates,
        } = res
        else {
            return Err(BrepError::BooleanError(format!(
                "failed to resolve face {role:?}: {res:?}"
            )));
        };
        assert_eq!(stage, DisambiguationStage::Unambiguous);
        assert_eq!(candidates, 1);
        let f = model
            .faces
            .get(id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing resolved hole face".to_string()))?;
        assert_eq!(f.surface.kind(), expected_kind);
        Ok(())
    }

    #[test]
    fn hole_through_plate_genus_volume_and_multistep_ptn() -> Result<(), BrepError> {
        let plate_orig = OriginFeature::new(100, 0);
        let hole_orig = OriginFeature::new(101, 0);
        let thickness = 5.0;
        let (plate_model, plate_solid, extrude_hist, v_plate) =
            make_test_plate(plate_orig, thickness)?;

        let r = 2.0;
        let spec = HoleSpec::new(
            [10.0, 6.0, thickness],
            [0.0, 0.0, -1.0],
            HoleKind::through(2.0 * r),
            hole_orig,
        );
        let (out_model, out_solid, hole_hist) = hole_feature(&plate_model, plate_solid, spec)?;

        let rep = out_model.check_manifold_and_euler(out_solid)?;
        assert_eq!(rep.genus, 1);
        assert_eq!(rep.inner_loops, 2);

        let v_hole = PI * r * r * thickness;
        let props = out_model.mass_properties(out_solid, 1.0)?;
        assert!((props.volume - (v_plate - v_hole)).abs() < 1e-7);

        let chain = [extrude_hist, hole_hist];
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            hole_orig,
            HOLE_WALL_ROLE,
            SurfaceKind::Cylinder,
        )?;
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            plate_orig,
            LocalRole::CapEnd { index: 0 },
            SurfaceKind::Plane,
        )?;
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            plate_orig,
            LocalRole::CapStart { index: 0 },
            SurfaceKind::Plane,
        )?;
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            plate_orig,
            LocalRole::Side { index: 0 },
            SurfaceKind::Plane,
        )?;
        Ok(())
    }

    #[test]
    fn hole_blind_drilled_118_deg_exact_volume_and_tip() -> Result<(), BrepError> {
        let plate_orig = OriginFeature::new(200, 0);
        let hole_orig = OriginFeature::new(201, 0);
        let thickness = 6.0;
        let (plate_model, plate_solid, extrude_hist, v_plate) =
            make_test_plate(plate_orig, thickness)?;

        let r = 1.5;
        let depth = 3.0;
        let tip_angle = 118.0_f64.to_radians();
        let h_tip = r / (0.5 * tip_angle).tan();
        let spec = HoleSpec::new(
            [10.0, 6.0, thickness],
            [0.0, 0.0, -1.0],
            HoleKind::blind_drilled(2.0 * r, depth, tip_angle),
            hole_orig,
        );
        let (out_model, out_solid, hole_hist) = hole_feature(&plate_model, plate_solid, spec)?;

        let rep = out_model.check_manifold_and_euler(out_solid)?;
        assert_eq!(rep.genus, 0);
        assert_eq!(rep.inner_loops, 1);

        let v_cyl = PI * r * r * depth;
        let v_cone = (1.0 / 3.0) * PI * r * r * h_tip;
        let props = out_model.mass_properties(out_solid, 1.0)?;
        assert!((props.volume - (v_plate - v_cyl - v_cone)).abs() < 1e-7);

        let chain = [extrude_hist, hole_hist];
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            hole_orig,
            HOLE_WALL_ROLE,
            SurfaceKind::Cylinder,
        )?;
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            hole_orig,
            HOLE_TIP_ROLE,
            SurfaceKind::Cone,
        )?;
        Ok(())
    }

    #[test]
    fn hole_counterbore_through_and_blind_exact() -> Result<(), BrepError> {
        let plate_orig = OriginFeature::new(300, 0);
        let hole_orig = OriginFeature::new(301, 0);
        let thickness = 5.0;
        let (plate_model, plate_solid, extrude_hist, v_plate) =
            make_test_plate(plate_orig, thickness)?;

        // Through counterbore.
        let r = 1.0;
        let r_cb = 2.0;
        let cb_depth = 2.0;
        let spec = HoleSpec::new(
            [10.0, 6.0, thickness],
            [0.0, 0.0, -1.0],
            HoleKind::counterbore(2.0 * r, None, 2.0 * r_cb, cb_depth),
            hole_orig,
        );
        let (out_model, out_solid, hole_hist) = hole_feature(&plate_model, plate_solid, spec)?;

        let rep = out_model.check_manifold_and_euler(out_solid)?;
        assert_eq!(rep.genus, 1);
        assert_eq!(rep.inner_loops, 3);

        let v_through = PI * r_cb * r_cb * cb_depth + PI * r * r * (thickness - cb_depth);
        let props = out_model.mass_properties(out_solid, 1.0)?;
        assert!((props.volume - (v_plate - v_through)).abs() < 1e-7);

        let chain = [extrude_hist, hole_hist];
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            hole_orig,
            HOLE_CBORE_WALL_ROLE,
            SurfaceKind::Cylinder,
        )?;
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            hole_orig,
            HOLE_SEAT_ROLE,
            SurfaceKind::Plane,
        )?;
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            hole_orig,
            HOLE_WALL_ROLE,
            SurfaceKind::Cylinder,
        )?;

        // Blind counterbore.
        let blind_orig = OriginFeature::new(302, 0);
        let blind_depth = 3.5;
        let blind_spec = HoleSpec::new(
            [10.0, 6.0, thickness],
            [0.0, 0.0, -1.0],
            HoleKind::counterbore(2.0 * r, Some(blind_depth), 2.0 * r_cb, cb_depth),
            blind_orig,
        );
        let (b_model, b_solid, b_hist) = hole_feature(&plate_model, plate_solid, blind_spec)?;
        let b_rep = b_model.check_manifold_and_euler(b_solid)?;
        assert_eq!(b_rep.genus, 0);
        assert_eq!(b_rep.inner_loops, 2);
        let v_blind = PI * r_cb * r_cb * cb_depth + PI * r * r * (blind_depth - cb_depth);
        assert!((b_model.mass_properties(b_solid, 1.0)?.volume - (v_plate - v_blind)).abs() < 1e-7);
        assert_face_kind_via_chain(
            &b_model,
            &[b_hist],
            blind_orig,
            HOLE_BOTTOM_ROLE,
            SurfaceKind::Plane,
        )?;
        Ok(())
    }

    #[test]
    fn hole_countersink_through_exact_volume_and_ptn() -> Result<(), BrepError> {
        let plate_orig = OriginFeature::new(400, 0);
        let hole_orig = OriginFeature::new(401, 0);
        let thickness = 5.0;
        let (plate_model, plate_solid, extrude_hist, v_plate) =
            make_test_plate(plate_orig, thickness)?;

        let r = 1.0;
        let r_cs = 2.0;
        let angle = FRAC_PI_2;
        let h_cs = (r_cs - r) / (0.5 * angle).tan();
        let spec = HoleSpec::new(
            [10.0, 6.0, thickness],
            [0.0, 0.0, -1.0],
            HoleKind::countersink(2.0 * r, None, 2.0 * r_cs, angle),
            hole_orig,
        );
        let (out_model, out_solid, hole_hist) = hole_feature(&plate_model, plate_solid, spec)?;

        let rep = out_model.check_manifold_and_euler(out_solid)?;
        assert_eq!(rep.genus, 1);
        assert_eq!(rep.inner_loops, 2);

        let v_frustum = (PI * h_cs / 3.0) * (r_cs * r_cs + r_cs * r + r * r);
        let v_cyl = PI * r * r * (thickness - h_cs);
        let props = out_model.mass_properties(out_solid, 1.0)?;
        assert!((props.volume - (v_plate - v_frustum - v_cyl)).abs() < 1e-7);

        let chain = [extrude_hist, hole_hist];
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            hole_orig,
            HOLE_SEAT_ROLE,
            SurfaceKind::Cone,
        )?;
        assert_face_kind_via_chain(
            &out_model,
            &chain,
            hole_orig,
            HOLE_WALL_ROLE,
            SurfaceKind::Cylinder,
        )?;
        Ok(())
    }

    #[test]
    fn hole_rejects_invalid_specs_and_misses() -> Result<(), BrepError> {
        let (plate_model, plate_solid, _, _) = make_test_plate(OriginFeature::new(500, 0), 4.0)?;
        let orig = OriginFeature::new(501, 0);

        let bad_specs = [
            // Zero direction.
            HoleSpec::new(
                [10.0, 6.0, 4.0],
                [0.0, 0.0, 0.0],
                HoleKind::through(2.0),
                orig,
            ),
            // Non-positive diameter.
            HoleSpec::new(
                [10.0, 6.0, 4.0],
                [0.0, 0.0, -1.0],
                HoleKind::through(0.0),
                orig,
            ),
            // Through-hole with tip_angle.
            HoleSpec::new(
                [10.0, 6.0, 4.0],
                [0.0, 0.0, -1.0],
                HoleKind::Simple {
                    diameter: 2.0,
                    depth: None,
                    tip_angle: Some(FRAC_PI_2),
                },
                orig,
            ),
            // Invalid tip_angle >= PI.
            HoleSpec::new(
                [10.0, 6.0, 4.0],
                [0.0, 0.0, -1.0],
                HoleKind::blind_drilled(2.0, 2.0, PI),
                orig,
            ),
            // Counterbore diameter <= bore diameter.
            HoleSpec::new(
                [10.0, 6.0, 4.0],
                [0.0, 0.0, -1.0],
                HoleKind::counterbore(3.0, None, 3.0, 1.0),
                orig,
            ),
            // Counterbore total depth <= cbore_depth.
            HoleSpec::new(
                [10.0, 6.0, 4.0],
                [0.0, 0.0, -1.0],
                HoleKind::counterbore(2.0, Some(1.5), 4.0, 2.0),
                orig,
            ),
            // Countersink total depth <= h_csink.
            HoleSpec::new(
                [10.0, 6.0, 4.0],
                [0.0, 0.0, -1.0],
                HoleKind::countersink(2.0, Some(0.5), 4.0, FRAC_PI_2),
                orig,
            ),
            // Hole misses solid completely.
            HoleSpec::new(
                [100.0, 6.0, 4.0],
                [0.0, 0.0, -1.0],
                HoleKind::through(2.0),
                orig,
            ),
        ];

        for spec in bad_specs {
            assert!(
                hole_feature(&plate_model, plate_solid, spec).is_err(),
                "expected invalid hole spec {spec:?} to fail"
            );
        }
        Ok(())
    }
}
