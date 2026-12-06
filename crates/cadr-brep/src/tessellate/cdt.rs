//! Exact 2D Constrained Delaunay Triangulation using adaptive floating-point predicates.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cadr_predicates::{Orientation, incircle, orient2d};

use crate::error::BrepError;
use crate::surface::check_finite2;
use crate::trim::{PointInUv, classify_2d_point_in_polys};

#[derive(Debug, Clone, Copy)]
struct Tri {
    verts: [usize; 3],
    nbr: [Option<usize>; 3],
    constrained: [bool; 3],
    alive: bool,
}

#[derive(Debug, Clone, Copy)]
struct CavityEdge {
    u: usize,
    v: usize,
    outer_nbr: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct EdgeRef {
    tri: usize,
    edge_idx: usize,
}

#[derive(Debug, Clone, Copy)]
enum LocateResult {
    Inside(usize),
    OnEdge(usize, usize),
    ExistingVertex,
}

#[derive(Debug, Clone)]
struct CdtMesh {
    pts: Vec<[f64; 2]>,
    tris: Vec<Tri>,
    vertex_tri: Vec<Option<usize>>,
    visit_marks: Vec<u32>,
    cavity_marks: Vec<u32>,
    stamp: u32,
    super_start: usize,
}

impl CdtMesh {
    fn new(pts: Vec<[f64; 2]>, super_start: usize) -> Self {
        let n_pts = pts.len();
        let initial = Tri {
            verts: [super_start, super_start + 1, super_start + 2],
            nbr: [None, None, None],
            constrained: [false, false, false],
            alive: true,
        };
        let mut vertex_tri = vec![None; n_pts];
        vertex_tri[super_start] = Some(0);
        vertex_tri[super_start + 1] = Some(0);
        vertex_tri[super_start + 2] = Some(0);
        Self {
            pts,
            tris: vec![initial],
            vertex_tri,
            visit_marks: vec![0],
            cavity_marks: vec![0],
            stamp: 1,
            super_start,
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1).max(1);
        if self.visit_marks.len() < self.tris.len() {
            self.visit_marks.resize(self.tris.len(), 0);
        }
        if self.cavity_marks.len() < self.tris.len() {
            self.cavity_marks.resize(self.tris.len(), 0);
        }
        self.stamp
    }

    fn alloc_tri(&mut self, tri: Tri, reuse_slots: &mut Vec<usize>) -> usize {
        if let Some(slot) = reuse_slots.pop() {
            self.tris[slot] = tri;
            slot
        } else {
            let slot = self.tris.len();
            self.tris.push(tri);
            self.visit_marks.push(0);
            self.cavity_marks.push(0);
            slot
        }
    }

    fn update_vertex_tri(&mut self, tri_idx: usize) {
        let vs = self.tris[tri_idx].verts;
        for v in vs {
            self.vertex_tri[v] = Some(tri_idx);
        }
    }

    fn replace_nbr_link(&mut self, nbr_opt: Option<usize>, old_t: usize, new_t: usize) {
        let Some(nb_idx) = nbr_opt else {
            return;
        };
        if !self.tris[nb_idx].alive {
            return;
        }
        for slot in &mut self.tris[nb_idx].nbr {
            if *slot == Some(old_t) {
                *slot = Some(new_t);
            }
        }
    }

    fn locate_point(&mut self, p_idx: usize, hint: usize) -> Result<LocateResult, BrepError> {
        let p = self.pts[p_idx];
        let mut cur = if hint < self.tris.len() && self.tris[hint].alive {
            hint
        } else {
            self.tris
                .iter()
                .position(|t| t.alive)
                .ok_or_else(|| BrepError::DegenerateTopology("empty CDT mesh".to_string()))?
        };

        let stamp = self.next_stamp();
        let max_steps = self.tris.len().saturating_add(16);
        for _ in 0..max_steps {
            if self.visit_marks[cur] == stamp {
                break;
            }
            self.visit_marks[cur] = stamp;

            let tri = self.tris[cur];
            let a = self.pts[tri.verts[0]];
            let b = self.pts[tri.verts[1]];
            let c = self.pts[tri.verts[2]];

            let o0 = orient2d(a, b, p)?;
            let o1 = orient2d(b, c, p)?;
            let o2 = orient2d(c, a, p)?;

            if o0 == Orientation::Negative
                && let Some(nb) = tri.nbr[0]
                && self.tris[nb].alive
            {
                cur = nb;
                continue;
            }
            if o1 == Orientation::Negative
                && let Some(nb) = tri.nbr[1]
                && self.tris[nb].alive
            {
                cur = nb;
                continue;
            }
            if o2 == Orientation::Negative
                && let Some(nb) = tri.nbr[2]
                && self.tris[nb].alive
            {
                cur = nb;
                continue;
            }

            if let Some(res) = classify_in_tri(cur, o0, o1, o2) {
                return Ok(res);
            }
            break;
        }

        for (idx, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }
            let o0 = orient2d(self.pts[tri.verts[0]], self.pts[tri.verts[1]], p)?;
            let o1 = orient2d(self.pts[tri.verts[1]], self.pts[tri.verts[2]], p)?;
            let o2 = orient2d(self.pts[tri.verts[2]], self.pts[tri.verts[0]], p)?;
            if let Some(res) = classify_in_tri(idx, o0, o1, o2) {
                return Ok(res);
            }
        }

        Err(BrepError::DegenerateTopology(
            "point location failed outside CDT super-triangle".to_string(),
        ))
    }

    fn insert_point(&mut self, p_idx: usize, hint: usize) -> Result<usize, BrepError> {
        let loc = self.locate_point(p_idx, hint)?;
        let p = self.pts[p_idx];

        let mut cavity = Vec::with_capacity(16);
        let mut queue = VecDeque::with_capacity(16);
        let cav_stamp = self.next_stamp();

        match loc {
            LocateResult::ExistingVertex => return Ok(hint),
            LocateResult::Inside(t0) => {
                self.cavity_marks[t0] = cav_stamp;
                cavity.push(t0);
                queue.push_back(t0);
            }
            LocateResult::OnEdge(t0, e0) => {
                self.cavity_marks[t0] = cav_stamp;
                cavity.push(t0);
                queue.push_back(t0);
                if let Some(t1) = self.tris[t0].nbr[e0]
                    && self.tris[t1].alive
                {
                    self.cavity_marks[t1] = cav_stamp;
                    cavity.push(t1);
                    queue.push_back(t1);
                }
            }
        }

        while let Some(t_idx) = queue.pop_front() {
            let nbrs = self.tris[t_idx].nbr;
            for nb_opt in nbrs {
                let Some(nb) = nb_opt else {
                    continue;
                };
                if !self.tris[nb].alive || self.cavity_marks[nb] == cav_stamp {
                    continue;
                }
                let [va, vb, vc] = self.tris[nb].verts;
                if incircle(self.pts[va], self.pts[vb], self.pts[vc], p)? == Orientation::Positive {
                    self.cavity_marks[nb] = cav_stamp;
                    cavity.push(nb);
                    queue.push_back(nb);
                }
            }
        }

        // Guarantee star-shaped cavity relative to p_idx to avoid degenerate boundary fans.
        let mut scan_pos = 0usize;
        while scan_pos < cavity.len() {
            let t_idx = cavity[scan_pos];
            scan_pos += 1;
            let tri = self.tris[t_idx];
            for k in 0..3 {
                let Some(nb) = tri.nbr[k] else {
                    continue;
                };
                if !self.tris[nb].alive || self.cavity_marks[nb] == cav_stamp {
                    continue;
                }
                let u = tri.verts[k];
                let v = tri.verts[(k + 1) % 3];
                if orient2d(p, self.pts[u], self.pts[v])? != Orientation::Positive {
                    self.cavity_marks[nb] = cav_stamp;
                    cavity.push(nb);
                }
            }
        }

        let mut boundary = Vec::with_capacity(cavity.len() + 2);
        for &t_idx in &cavity {
            let tri = self.tris[t_idx];
            for k in 0..3 {
                let outer_nbr = match tri.nbr[k] {
                    Some(nb) if self.tris[nb].alive && self.cavity_marks[nb] == cav_stamp => {
                        continue;
                    }
                    other => other,
                };
                boundary.push(CavityEdge {
                    u: tri.verts[k],
                    v: tri.verts[(k + 1) % 3],
                    outer_nbr,
                });
            }
        }

        for &t_idx in &cavity {
            self.tris[t_idx].alive = false;
        }
        let mut reuse_slots = cavity;
        let mut new_tris = Vec::with_capacity(boundary.len());
        let mut start_to_tri: BTreeMap<usize, usize> = BTreeMap::new();

        for edge in boundary {
            let new_t = self.alloc_tri(
                Tri {
                    verts: [p_idx, edge.u, edge.v],
                    nbr: [None, edge.outer_nbr, None],
                    constrained: [false, false, false],
                    alive: true,
                },
                &mut reuse_slots,
            );
            if let Some(old_inner) = edge.outer_nbr {
                self.relink_outer_neighbor(old_inner, edge.v, edge.u, new_t);
            }
            self.update_vertex_tri(new_t);
            start_to_tri.insert(edge.u, new_t);
            new_tris.push(new_t);
        }

        for &t_a in &new_tris {
            let v_end = self.tris[t_a].verts[2];
            if let Some(&t_b) = start_to_tri.get(&v_end) {
                self.tris[t_a].nbr[2] = Some(t_b);
                self.tris[t_b].nbr[0] = Some(t_a);
            }
        }

        Ok(*new_tris.first().unwrap_or(&hint))
    }

    fn relink_outer_neighbor(&mut self, outer_t: usize, u_exp: usize, v_exp: usize, new_t: usize) {
        if !self.tris[outer_t].alive {
            return;
        }
        let vs = self.tris[outer_t].verts;
        for k in 0..3 {
            if vs[k] == u_exp && vs[(k + 1) % 3] == v_exp {
                self.tris[outer_t].nbr[k] = Some(new_t);
                return;
            }
        }
    }

    fn find_any_tri_for_vertex(&mut self, v: usize) -> Result<usize, BrepError> {
        if let Some(t) = self.vertex_tri[v]
            && t < self.tris.len()
            && self.tris[t].alive
            && self.tris[t].verts.contains(&v)
        {
            return Ok(t);
        }
        for (idx, tri) in self.tris.iter().enumerate() {
            if tri.alive && tri.verts.contains(&v) {
                self.vertex_tri[v] = Some(idx);
                return Ok(idx);
            }
        }
        Err(BrepError::DegenerateTopology(format!(
            "vertex {v} is disconnected from CDT mesh"
        )))
    }

    fn collect_vertex_fan(&mut self, v: usize) -> Result<Vec<(usize, usize)>, BrepError> {
        let start_t = self.find_any_tri_for_vertex(v)?;
        let mut fan = Vec::new();
        let mut cur = start_t;
        let max_deg = self.tris.len().saturating_add(4);

        for _ in 0..max_deg {
            let tri = self.tris[cur];
            let corner = tri.verts.iter().position(|&x| x == v).ok_or_else(|| {
                BrepError::DegenerateTopology("vertex missing in fan".to_string())
            })?;
            fan.push((cur, corner));
            let ccw_edge = (corner + 2) % 3;
            let Some(next_t) = tri.nbr[ccw_edge] else {
                break;
            };
            if next_t == start_t {
                return Ok(fan);
            }
            cur = next_t;
        }

        // Fallback full scan if vertex sits on an open outer boundary.
        fan.clear();
        for (idx, tri) in self.tris.iter().enumerate() {
            if tri.alive
                && let Some(corner) = tri.verts.iter().position(|&x| x == v)
            {
                fan.push((idx, corner));
            }
        }
        Ok(fan)
    }

    fn find_edge_pair(
        &mut self,
        u: usize,
        v: usize,
    ) -> Result<Option<(EdgeRef, EdgeRef)>, BrepError> {
        let fan = self.collect_vertex_fan(u)?;
        for (t1, corner) in fan {
            let tri = self.tris[t1];
            if tri.verts[(corner + 1) % 3] == v {
                let e1 = corner;
                if let Some(t2) = tri.nbr[e1] {
                    let e2 = self.find_opposite_edge_idx(t2, v, u)?;
                    return Ok(Some((
                        EdgeRef {
                            tri: t1,
                            edge_idx: e1,
                        },
                        EdgeRef {
                            tri: t2,
                            edge_idx: e2,
                        },
                    )));
                }
            }
        }
        Ok(None)
    }

    fn find_opposite_edge_idx(
        &self,
        tri_idx: usize,
        v_from: usize,
        v_to: usize,
    ) -> Result<usize, BrepError> {
        let tri = self.tris[tri_idx];
        for k in 0..3 {
            if tri.verts[k] == v_from && tri.verts[(k + 1) % 3] == v_to {
                return Ok(k);
            }
        }
        Err(BrepError::DegenerateTopology(
            "inconsistent twin half-edge in CDT mesh".to_string(),
        ))
    }

    fn mark_edge_constrained(&mut self, u: usize, v: usize) -> Result<bool, BrepError> {
        let Some((r1, r2)) = self.find_edge_pair(u, v)? else {
            return Ok(false);
        };
        self.tris[r1.tri].constrained[r1.edge_idx] = true;
        self.tris[r2.tri].constrained[r2.edge_idx] = true;
        Ok(true)
    }

    fn flip_edge_pair(&mut self, r1: EdgeRef, r2: EdgeRef) -> (usize, usize) {
        let t1 = r1.tri;
        let t2 = r2.tri;
        let e1 = r1.edge_idx;
        let e2 = r2.edge_idx;

        let tri1 = self.tris[t1];
        let tri2 = self.tris[t2];

        let a = tri1.verts[e1];
        let b = tri1.verts[(e1 + 1) % 3];
        let c = tri1.verts[(e1 + 2) % 3];
        let d = tri2.verts[(e2 + 2) % 3];

        let n_bc = tri1.nbr[(e1 + 1) % 3];
        let n_ca = tri1.nbr[(e1 + 2) % 3];
        let c_bc = tri1.constrained[(e1 + 1) % 3];
        let c_ca = tri1.constrained[(e1 + 2) % 3];

        let n_ad = tri2.nbr[(e2 + 1) % 3];
        let n_db = tri2.nbr[(e2 + 2) % 3];
        let c_ad = tri2.constrained[(e2 + 1) % 3];
        let c_db = tri2.constrained[(e2 + 2) % 3];

        // Replace (a, b, c) and (b, a, d) with (c, a, d) and (d, b, c).
        self.tris[t1] = Tri {
            verts: [c, a, d],
            nbr: [n_ca, n_ad, Some(t2)],
            constrained: [c_ca, c_ad, false],
            alive: true,
        };
        self.tris[t2] = Tri {
            verts: [d, b, c],
            nbr: [n_db, n_bc, Some(t1)],
            constrained: [c_db, c_bc, false],
            alive: true,
        };

        self.replace_nbr_link(n_ad, t2, t1);
        self.replace_nbr_link(n_bc, t1, t2);
        self.update_vertex_tri(t1);
        self.update_vertex_tri(t2);

        (c, d)
    }

    fn is_convex_quad(&self, x: usize, u: usize, y: usize, w: usize) -> Result<bool, BrepError> {
        Ok(
            orient2d(self.pts[x], self.pts[u], self.pts[y])? == Orientation::Positive
                && orient2d(self.pts[x], self.pts[y], self.pts[w])? == Orientation::Positive,
        )
    }

    fn enforce_constraint_segment(&mut self, a: usize, b: usize) -> Result<(), BrepError> {
        let mut pending = VecDeque::new();
        pending.push_back((a, b));

        let mut iter_guard = self.pts.len().saturating_mul(4).saturating_add(32);
        while let Some((vi, vj)) = pending.pop_front() {
            if vi == vj {
                continue;
            }
            if iter_guard == 0 {
                return Err(BrepError::DegenerateTopology(
                    "exceeded collinear split guard in 2D CDT".to_string(),
                ));
            }
            iter_guard -= 1;

            if self.mark_edge_constrained(vi, vj)? {
                continue;
            }

            let walk = self.walk_crossing_edges(vi, vj)?;
            match walk {
                CrossingWalk::CollinearSplit(mid) => {
                    pending.push_back((vi, mid));
                    pending.push_back((mid, vj));
                }
                CrossingWalk::Crossings(mut crossings) => {
                    let mut new_edges = Vec::new();
                    let mut stall = 0usize;
                    let max_flips = crossings
                        .len()
                        .saturating_mul(crossings.len())
                        .saturating_add(64);
                    let mut total_steps = 0usize;
                    let mut did_split = false;

                    while let Some((u, w)) = crossings.pop_front() {
                        total_steps += 1;
                        if total_steps > max_flips * 4 {
                            return Err(BrepError::DegenerateTopology(
                                "Sloan edge-flipping exceeded step bound".to_string(),
                            ));
                        }
                        let Some((r1, r2)) = self.find_edge_pair(u, w)? else {
                            continue;
                        };
                        if self.tris[r1.tri].constrained[r1.edge_idx] {
                            return Err(BrepError::DegenerateTopology(
                                "constraint boundary edge intersects another constraint edge"
                                    .to_string(),
                            ));
                        }

                        let x = self.tris[r1.tri].verts[(r1.edge_idx + 2) % 3];
                        let y = self.tris[r2.tri].verts[(r2.edge_idx + 2) % 3];
                        let u_v = self.tris[r1.tri].verts[r1.edge_idx];
                        let w_v = self.tris[r1.tri].verts[(r1.edge_idx + 1) % 3];

                        if !self.is_convex_quad(x, u_v, y, w_v)? {
                            stall += 1;
                            if stall > crossings.len() + 1 {
                                return Err(BrepError::DegenerateTopology(
                                    "non-convex quad stall during CDT constraint enforcement"
                                        .to_string(),
                                ));
                            }
                            crossings.push_back((u, w));
                            continue;
                        }

                        stall = 0;
                        let (nx, ny) = self.flip_edge_pair(r1, r2);

                        let mut split_v = None;
                        for nv in [nx, ny] {
                            if nv != vi
                                && nv != vj
                                && orient2d(self.pts[vi], self.pts[vj], self.pts[nv])?
                                    == Orientation::Zero
                                && in_bbox(self.pts[nv], self.pts[vi], self.pts[vj])
                            {
                                split_v = Some(nv);
                                break;
                            }
                        }
                        if let Some(nv) = split_v {
                            self.restore_delaunay(new_edges, vi, vj)?;
                            pending.push_back((vi, nv));
                            pending.push_back((nv, vj));
                            new_edges = Vec::new();
                            did_split = true;
                            break;
                        }

                        if self.edges_properly_cross(vi, vj, nx, ny)? {
                            crossings.push_back((nx, ny));
                        } else {
                            new_edges.push((nx, ny));
                        }
                    }

                    if !did_split {
                        if !new_edges.is_empty() {
                            self.restore_delaunay(new_edges, vi, vj)?;
                        }
                        let _ = self.mark_edge_constrained(vi, vj)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn walk_crossing_edges(&mut self, vi: usize, vj: usize) -> Result<CrossingWalk, BrepError> {
        let fan = self.collect_vertex_fan(vi)?;
        let p_i = self.pts[vi];
        let p_j = self.pts[vj];

        let mut start: Option<(usize, usize, usize)> = None;
        for (t_idx, corner) in fan {
            let tri = self.tris[t_idx];
            let a = tri.verts[(corner + 1) % 3];
            let b = tri.verts[(corner + 2) % 3];

            let oa = orient2d(p_i, p_j, self.pts[a])?;
            if oa == Orientation::Zero && same_ray_dir(p_i, p_j, self.pts[a]) {
                return Ok(CrossingWalk::CollinearSplit(a));
            }
            let ob = orient2d(p_i, p_j, self.pts[b])?;
            if ob == Orientation::Zero && same_ray_dir(p_i, p_j, self.pts[b]) {
                return Ok(CrossingWalk::CollinearSplit(b));
            }
            if oa == Orientation::Negative && ob == Orientation::Positive {
                start = Some((t_idx, corner, (corner + 1) % 3));
                break;
            }
        }

        let Some((mut cur_tri, _, mut cross_edge_idx)) = start else {
            return Err(BrepError::DegenerateTopology(
                "failed to find initial sector for CDT constraint edge".to_string(),
            ));
        };

        let mut crossings = VecDeque::new();
        let max_walk = self.tris.len().saturating_add(8);
        for _ in 0..max_walk {
            let tri = self.tris[cur_tri];
            let a = tri.verts[cross_edge_idx];
            let b = tri.verts[(cross_edge_idx + 1) % 3];
            crossings.push_back((a, b));

            let Some(next_tri) = tri.nbr[cross_edge_idx] else {
                return Err(BrepError::DegenerateTopology(
                    "CDT constraint walk hit open super-triangle boundary".to_string(),
                ));
            };
            let opp_e = self.find_opposite_edge_idx(next_tri, b, a)?;
            let c = self.tris[next_tri].verts[(opp_e + 2) % 3];
            if c == vj {
                return Ok(CrossingWalk::Crossings(crossings));
            }

            let oc = orient2d(p_i, p_j, self.pts[c])?;
            match oc {
                Orientation::Zero => return Ok(CrossingWalk::CollinearSplit(c)),
                Orientation::Positive => {
                    // c is LEFT of vi->vj; a is RIGHT, so next edge is (a, c) in next_tri.
                    cur_tri = next_tri;
                    cross_edge_idx = (opp_e + 1) % 3;
                }
                Orientation::Negative => {
                    // c is RIGHT of vi->vj; b is LEFT, so next edge is (c, b) in next_tri.
                    cur_tri = next_tri;
                    cross_edge_idx = (opp_e + 2) % 3;
                }
            }
        }

        Err(BrepError::DegenerateTopology(
            "CDT constraint walk exceeded triangle bound".to_string(),
        ))
    }

    fn edges_properly_cross(
        &self,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
    ) -> Result<bool, BrepError> {
        if a == c || a == d || b == c || b == d {
            return Ok(false);
        }
        let o1 = orient2d(self.pts[a], self.pts[b], self.pts[c])?;
        let o2 = orient2d(self.pts[a], self.pts[b], self.pts[d])?;
        if o1 == Orientation::Zero || o2 == Orientation::Zero || o1 == o2 {
            return Ok(false);
        }
        let o3 = orient2d(self.pts[c], self.pts[d], self.pts[a])?;
        let o4 = orient2d(self.pts[c], self.pts[d], self.pts[b])?;
        Ok(o3 != Orientation::Zero && o4 != Orientation::Zero && o3 != o4)
    }

    fn restore_delaunay(
        &mut self,
        initial: Vec<(usize, usize)>,
        keep_a: usize,
        keep_b: usize,
    ) -> Result<(), BrepError> {
        let mut stack = initial;
        let mut guard = self.tris.len().saturating_mul(8).saturating_add(64);
        while let Some((ea, eb)) = stack.pop() {
            if guard == 0 {
                break;
            }
            guard -= 1;

            if (ea == keep_a && eb == keep_b) || (ea == keep_b && eb == keep_a) {
                continue;
            }
            let Some((r1, r2)) = self.find_edge_pair(ea, eb)? else {
                continue;
            };
            if self.tris[r1.tri].constrained[r1.edge_idx] {
                continue;
            }
            let u = self.tris[r1.tri].verts[r1.edge_idx];
            let w = self.tris[r1.tri].verts[(r1.edge_idx + 1) % 3];
            let x = self.tris[r1.tri].verts[(r1.edge_idx + 2) % 3];
            let y = self.tris[r2.tri].verts[(r2.edge_idx + 2) % 3];

            if !self.is_convex_quad(x, u, y, w)? {
                continue;
            }

            if incircle(self.pts[x], self.pts[u], self.pts[w], self.pts[y])?
                == Orientation::Positive
            {
                let _ = self.flip_edge_pair(r1, r2);
                stack.push((x, u));
                stack.push((u, y));
                stack.push((y, w));
                stack.push((w, x));
            }
        }
        Ok(())
    }

    fn extract_interior_triangles(
        &self,
        outer_poly: &[[f64; 2]],
        hole_polys: &[Vec<[f64; 2]>],
    ) -> Result<Vec<[usize; 3]>, BrepError> {
        let n_tris = self.tris.len();
        let mut comp_of = vec![usize::MAX; n_tris];
        let mut comp_is_super: Vec<bool> = Vec::new();
        let mut comp_best_tri: Vec<(f64, usize)> = Vec::new();
        let mut comp_tris: Vec<Vec<usize>> = Vec::new();

        for start in 0..n_tris {
            if !self.tris[start].alive || comp_of[start] != usize::MAX {
                continue;
            }
            let comp_id = comp_tris.len();
            let mut members = Vec::new();
            let mut is_super = false;
            let mut best = (-1.0_f64, start);

            let mut queue = VecDeque::new();
            comp_of[start] = comp_id;
            queue.push_back(start);

            while let Some(t_idx) = queue.pop_front() {
                members.push(t_idx);
                let tri = self.tris[t_idx];
                if tri.verts.iter().any(|&v| v >= self.super_start) {
                    is_super = true;
                } else {
                    let a = self.pts[tri.verts[0]];
                    let b = self.pts[tri.verts[1]];
                    let c = self.pts[tri.verts[2]];
                    let area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                    if area2 > best.0 {
                        best = (area2, t_idx);
                    }
                }

                for (&is_con, &nb_opt) in tri.constrained.iter().zip(tri.nbr.iter()) {
                    if is_con {
                        continue;
                    }
                    if let Some(nb) = nb_opt
                        && self.tris[nb].alive
                        && comp_of[nb] == usize::MAX
                    {
                        comp_of[nb] = comp_id;
                        queue.push_back(nb);
                    }
                }
            }

            comp_is_super.push(is_super);
            comp_best_tri.push(best);
            comp_tris.push(members);
        }

        // Build component adjacency across constrained edges for flood-fill parity depth.
        let num_comps = comp_tris.len();
        let mut comp_adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_comps];
        for (t_idx, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }
            let ca = comp_of[t_idx];
            for (&is_con, &nb_opt) in tri.constrained.iter().zip(tri.nbr.iter()) {
                if !is_con {
                    continue;
                }
                if let Some(nb) = nb_opt
                    && self.tris[nb].alive
                {
                    let cb = comp_of[nb];
                    if ca != cb {
                        comp_adj[ca].insert(cb);
                    }
                }
            }
        }

        let mut comp_depth = vec![usize::MAX; num_comps];
        let mut bfs = VecDeque::new();
        for (cid, &is_sup) in comp_is_super.iter().enumerate() {
            if is_sup {
                comp_depth[cid] = 0;
                bfs.push_back(cid);
            }
        }
        while let Some(cid) = bfs.pop_front() {
            let next_d = comp_depth[cid].saturating_add(1);
            for &nb in &comp_adj[cid] {
                if comp_depth[nb] == usize::MAX {
                    comp_depth[nb] = next_d;
                    bfs.push_back(nb);
                }
            }
        }

        let mut out = Vec::new();
        for (cid, members) in comp_tris.iter().enumerate() {
            if comp_is_super[cid] {
                continue;
            }
            let (_, best_t) = comp_best_tri[cid];
            let best_vs = self.tris[best_t].verts;
            let pa = self.pts[best_vs[0]];
            let pb = self.pts[best_vs[1]];
            let pc = self.pts[best_vs[2]];
            let centroid = [(pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0];

            let keep = match classify_2d_point_in_polys(centroid, outer_poly, hole_polys, 1e-13) {
                PointInUv::Inside => true,
                PointInUv::Outside => false,
                PointInUv::OnBoundary => {
                    comp_depth[cid] != usize::MAX && !comp_depth[cid].is_multiple_of(2)
                }
            };
            if !keep {
                continue;
            }

            for &t_idx in members {
                let vs = self.tris[t_idx].verts;
                if vs.iter().any(|&v| v >= self.super_start) {
                    continue;
                }
                if orient2d(self.pts[vs[0]], self.pts[vs[1]], self.pts[vs[2]])?
                    == Orientation::Positive
                {
                    out.push(vs);
                }
            }
        }
        Ok(out)
    }
}

enum CrossingWalk {
    CollinearSplit(usize),
    Crossings(VecDeque<(usize, usize)>),
}

fn classify_in_tri(
    tri_idx: usize,
    o0: Orientation,
    o1: Orientation,
    o2: Orientation,
) -> Option<LocateResult> {
    if o0 == Orientation::Negative || o1 == Orientation::Negative || o2 == Orientation::Negative {
        return None;
    }
    let zeros = usize::from(o0 == Orientation::Zero)
        + usize::from(o1 == Orientation::Zero)
        + usize::from(o2 == Orientation::Zero);
    if zeros >= 2 {
        return Some(LocateResult::ExistingVertex);
    }
    if o0 == Orientation::Zero {
        return Some(LocateResult::OnEdge(tri_idx, 0));
    }
    if o1 == Orientation::Zero {
        return Some(LocateResult::OnEdge(tri_idx, 1));
    }
    if o2 == Orientation::Zero {
        return Some(LocateResult::OnEdge(tri_idx, 2));
    }
    Some(LocateResult::Inside(tri_idx))
}

#[inline]
fn same_ray_dir(p_i: [f64; 2], p_j: [f64; 2], q: [f64; 2]) -> bool {
    (q[0] - p_i[0]) * (p_j[0] - p_i[0]) + (q[1] - p_i[1]) * (p_j[1] - p_i[1]) > 0.0
}

#[inline]
fn in_bbox(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
}

#[inline]
fn coord_key(p: [f64; 2]) -> (u64, u64) {
    let x = if p[0] == 0.0 { 0.0 } else { p[0] };
    let y = if p[1] == 0.0 { 0.0 } else { p[1] };
    (x.to_bits(), y.to_bits())
}

pub(super) fn signed_twice_area_2d(poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for (idx, &a) in poly.iter().enumerate() {
        let b = poly[(idx + 1) % n];
        sum += a[0] * b[1] - a[1] * b[0];
    }
    sum
}

#[inline]
fn morton_code_16(x_norm: f64, y_norm: f64) -> u32 {
    let xi = (x_norm.clamp(0.0, 1.0) * 65535.0).round() as u32;
    let yi = (y_norm.clamp(0.0, 1.0) * 65535.0).round() as u32;
    spread_bits_16(xi) | (spread_bits_16(yi) << 1)
}

#[inline]
fn spread_bits_16(mut v: u32) -> u32 {
    v &= 0xFFFF;
    v = (v | (v << 8)) & 0x00FF_00FF;
    v = (v | (v << 4)) & 0x0F0F_0F0F;
    v = (v | (v << 2)) & 0x3333_3333;
    v = (v | (v << 1)) & 0x5555_5555;
    v
}

struct PointInterner<'a> {
    points: &'a [[f64; 2]],
    unique_map: BTreeMap<(u64, u64), usize>,
    canon_pts: Vec<[f64; 2]>,
    canon_to_input: Vec<usize>,
}

impl<'a> PointInterner<'a> {
    fn new(points: &'a [[f64; 2]]) -> Self {
        Self {
            points,
            unique_map: BTreeMap::new(),
            canon_pts: Vec::new(),
            canon_to_input: Vec::new(),
        }
    }

    fn intern(&mut self, in_idx: usize) -> Result<usize, BrepError> {
        let pt = *self.points.get(in_idx).ok_or_else(|| {
            BrepError::DegenerateTopology(format!("CDT vertex index {in_idx} out of bounds"))
        })?;
        check_finite2(pt, "CDT 2D point")?;
        let key = coord_key(pt);
        if let Some(&cid) = self.unique_map.get(&key) {
            return Ok(cid);
        }
        let cid = self.canon_pts.len();
        self.canon_pts.push(pt);
        self.canon_to_input.push(in_idx);
        self.unique_map.insert(key, cid);
        Ok(cid)
    }

    fn clean_loop(&mut self, loop_indices: &[usize]) -> Result<Vec<usize>, BrepError> {
        let mut out = Vec::with_capacity(loop_indices.len());
        for &idx in loop_indices {
            let cid = self.intern(idx)?;
            if out.last().copied() != Some(cid) {
                out.push(cid);
            }
        }
        if out.len() >= 2 && out.first().copied() == out.last().copied() {
            out.pop();
        }
        Ok(out)
    }
}

/// Computes an exact 2D Constrained Delaunay Triangulation over `points` bounded by
/// `outer_loop`, zero or more `hole_loops`, and optional interior `steiner_points`.
///
/// Preserves all boundary vertices (including collinear vertices) and returns
/// counter-clockwise triangles indexing `points`.
pub(crate) fn triangulate_2d_cdt(
    points: &[[f64; 2]],
    outer_loop: &[usize],
    hole_loops: &[Vec<usize>],
    steiner_points: &[usize],
) -> Result<Vec<[usize; 3]>, BrepError> {
    if outer_loop.len() < 3 {
        return Err(BrepError::DegenerateTopology(
            "2D CDT outer loop requires at least 3 vertices".to_string(),
        ));
    }

    let mut interner = PointInterner::new(points);
    let outer_canon = interner.clean_loop(outer_loop)?;
    if outer_canon.len() < 3 {
        return Err(BrepError::DegenerateTopology(
            "2D CDT outer loop collapsed below 3 distinct vertices".to_string(),
        ));
    }

    let mut holes_canon = Vec::with_capacity(hole_loops.len());
    for hole in hole_loops {
        let cleaned = interner.clean_loop(hole)?;
        if cleaned.len() >= 3 {
            holes_canon.push(cleaned);
        }
    }

    for &s_idx in steiner_points {
        let _ = interner.intern(s_idx)?;
    }

    let canon_pts = interner.canon_pts;
    let canon_to_input = interner.canon_to_input;

    let mut outer_poly: Vec<[f64; 2]> = outer_canon.iter().map(|&i| canon_pts[i]).collect();
    if signed_twice_area_2d(&outer_poly) < 0.0 {
        outer_poly.reverse();
    }
    let mut hole_polys: Vec<Vec<[f64; 2]>> = Vec::with_capacity(holes_canon.len());
    for h in &holes_canon {
        let mut hp: Vec<[f64; 2]> = h.iter().map(|&i| canon_pts[i]).collect();
        if signed_twice_area_2d(&hp) > 0.0 {
            hp.reverse();
        }
        hole_polys.push(hp);
    }

    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[x, y] in &canon_pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let span = (max_x - min_x).max(max_y - min_y).max(1.0);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);

    let super_start = canon_pts.len();
    let mut all_pts = canon_pts;
    all_pts.push([cx - 1000.0 * span, cy - 1000.0 * span]);
    all_pts.push([cx + 3000.0 * span, cy - 1000.0 * span]);
    all_pts.push([cx, cy + 3000.0 * span]);

    let mut mesh = CdtMesh::new(all_pts, super_start);

    // Insert vertices in deterministic Morton spatial order for O(N log N) jump-and-walk.
    let inv_span = 1.0 / span;
    let mut insert_order: Vec<(u32, usize)> = (0..super_start)
        .map(|idx| {
            let p = mesh.pts[idx];
            let code = morton_code_16((p[0] - min_x) * inv_span, (p[1] - min_y) * inv_span);
            (code, idx)
        })
        .collect();
    insert_order.sort_unstable();

    let mut hint = 0usize;
    for (_, p_idx) in insert_order {
        hint = mesh.insert_point(p_idx, hint)?;
    }

    // Enforce all boundary constraint edges (outer + holes).
    for loop_canon in std::iter::once(&outer_canon).chain(holes_canon.iter()) {
        for (idx, &u) in loop_canon.iter().enumerate() {
            let v = loop_canon[(idx + 1) % loop_canon.len()];
            if u != v {
                mesh.enforce_constraint_segment(u, v)?;
            }
        }
    }

    let canon_tris = mesh.extract_interior_triangles(&outer_poly, &hole_polys)?;
    let mut out = Vec::with_capacity(canon_tris.len());
    for [a, b, c] in canon_tris {
        let ia = canon_to_input[a];
        let ib = canon_to_input[b];
        let ic = canon_to_input[c];
        if ia != ib && ib != ic && ic != ia {
            out.push([ia, ib, ic]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::triangulate_2d_cdt;
    use crate::error::BrepError;

    fn poly_area_2d(pts: &[[f64; 2]], tris: &[[usize; 3]]) -> f64 {
        let mut total = 0.0;
        for &[ia, ib, ic] in tris {
            let a = pts[ia];
            let b = pts[ib];
            let c = pts[ic];
            total += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
        }
        total
    }

    #[test]
    fn cdt_preserves_collinear_boundary_vertices_and_concave_shape() -> Result<(), BrepError> {
        // Concave L-shape with collinear split points along bottom and left edges.
        let pts = vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 3.0],
            [0.0, 3.0],
            [0.0, 2.0],
            [0.0, 1.0],
        ];
        let outer: Vec<usize> = (0..pts.len()).collect();
        let tris = triangulate_2d_cdt(&pts, &outer, &[], &[])?;

        assert!((poly_area_2d(&pts, &tris) - 4.0).abs() < 1e-12);
        let mut used = [false; 9];
        for &[a, b, c] in &tris {
            used[a] = true;
            used[b] = true;
            used[c] = true;
        }
        assert!(used.iter().all(|&u| u));
        Ok(())
    }

    #[test]
    fn cdt_handles_multiple_holes_and_interior_steiner_points() -> Result<(), BrepError> {
        let pts = vec![
            // Outer [0, 10] x [0, 6]
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 6.0],
            [0.0, 6.0],
            // Hole 1: [1, 3] x [1, 5] (area 8)
            [1.0, 1.0],
            [1.0, 5.0],
            [3.0, 5.0],
            [3.0, 1.0],
            // Hole 2: [5, 8] x [2, 4] (area 6)
            [5.0, 2.0],
            [5.0, 4.0],
            [8.0, 4.0],
            [8.0, 2.0],
            // Steiner points inside valid plate region
            [4.0, 3.0],
            [9.0, 3.0],
        ];
        let outer = vec![0, 1, 2, 3];
        let holes = vec![vec![4, 5, 6, 7], vec![8, 9, 10, 11]];
        let steiner = vec![12, 13];
        let tris = triangulate_2d_cdt(&pts, &outer, &holes, &steiner)?;

        // Expected area = 60 - 8 - 6 = 46.
        assert!((poly_area_2d(&pts, &tris) - 46.0).abs() < 1e-12);
        assert!(tris.iter().any(|tri| tri.contains(&12)));
        assert!(tris.iter().any(|tri| tri.contains(&13)));
        Ok(())
    }
}
