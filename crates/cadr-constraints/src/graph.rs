//! Bipartite structural analysis: Hopcroft-Karp matching, Dulmage-Mendelsohn
//! decomposition, and Tarjan strongly connected component ordering.

use std::collections::VecDeque;

const INF_DIST: usize = usize::MAX;

/// Rigid square subsystem extracted from the well-constrained Dulmage-Mendelsohn core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RigidCluster {
    /// Sorted global equation indices belonging to this cluster.
    pub equations: Vec<usize>,
    /// Sorted global free-variable indices belonging to this cluster.
    pub vars: Vec<usize>,
}

/// Result of Dulmage-Mendelsohn bipartite decomposition on `(equations, free_vars)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DulmageMendelsohn {
    /// Equations belonging to the under-constrained component.
    pub under_equations: Vec<usize>,
    /// Variables belonging to the under-constrained component.
    pub under_vars: Vec<usize>,
    /// Rigid square clusters in sink-first topological dependency order.
    pub well_clusters: Vec<RigidCluster>,
    /// Equations belonging to the over-constrained component.
    pub over_equations: Vec<usize>,
    /// Variables belonging to the over-constrained component.
    pub over_vars: Vec<usize>,
}

/// Decomposes a bipartite equation-variable dependency graph via Hopcroft-Karp,
/// Dulmage-Mendelsohn alternating-path reachability, and Tarjan SCC.
///
/// Returned `well_clusters` are ordered sinks first so upstream rigid clusters
/// solve before downstream clusters that depend on them.
pub fn decompose_bipartite(
    num_equations: usize,
    num_vars: usize,
    eq_vars: &[Vec<usize>],
) -> DulmageMendelsohn {
    let slices: Vec<&[usize]> = eq_vars.iter().map(Vec::as_slice).collect();
    decompose_bipartite_slices(num_equations, num_vars, &slices)
}

pub(crate) fn decompose_bipartite_slices(
    num_equations: usize,
    num_vars: usize,
    eq_vars: &[&[usize]],
) -> DulmageMendelsohn {
    let mut adj_eq = vec![Vec::new(); num_equations];
    let mut adj_var = vec![Vec::new(); num_vars];
    for (eq_idx, deps) in adj_eq.iter_mut().enumerate() {
        if let Some(raw) = eq_vars.get(eq_idx) {
            deps.extend(raw.iter().copied().filter(|&v| v < num_vars));
            deps.sort_unstable();
            deps.dedup();
            for &v in deps.iter() {
                adj_var[v].push(eq_idx);
            }
        }
    }

    let (match_eq, match_var) = hopcroft_karp(num_equations, num_vars, &adj_eq);

    // Under-constrained set: reachable from unmatched vars via v -(unmatched)-> e -(matched)-> v'.
    let mut eq_in_under = vec![false; num_equations];
    let mut var_in_under = vec![false; num_vars];
    let mut queue = VecDeque::new();
    for (v, &m) in match_var.iter().enumerate() {
        if m.is_none() {
            var_in_under[v] = true;
            queue.push_back(v);
        }
    }
    while let Some(v) = queue.pop_front() {
        for &e in &adj_var[v] {
            if match_var[v] == Some(e) {
                continue;
            }
            if !eq_in_under[e] {
                eq_in_under[e] = true;
                if let Some(v_next) = match_eq[e]
                    && !var_in_under[v_next]
                {
                    var_in_under[v_next] = true;
                    queue.push_back(v_next);
                }
            }
        }
    }

    // Over-constrained set: reachable from unmatched eqs via e -(unmatched)-> v -(matched)-> e'.
    let mut eq_in_over = vec![false; num_equations];
    let mut var_in_over = vec![false; num_vars];
    for (e, &m) in match_eq.iter().enumerate() {
        if m.is_none() {
            eq_in_over[e] = true;
            queue.push_back(e);
        }
    }
    while let Some(e) = queue.pop_front() {
        for &v in &adj_eq[e] {
            if match_eq[e] == Some(v) {
                continue;
            }
            if !var_in_over[v] {
                var_in_over[v] = true;
                if let Some(e_next) = match_var[v]
                    && !eq_in_over[e_next]
                {
                    eq_in_over[e_next] = true;
                    queue.push_back(e_next);
                }
            }
        }
    }

    let under_equations = collect_flagged(&eq_in_under);
    let under_vars = collect_flagged(&var_in_under);
    let over_equations = collect_flagged(&eq_in_over);
    let over_vars = collect_flagged(&var_in_over);

    // Well-constrained core: remaining matched (eq, var) pairs.
    let mut well_pairs = Vec::new();
    let mut var_to_well = vec![None; num_vars];
    for (e, &m) in match_eq.iter().enumerate() {
        if !eq_in_under[e]
            && !eq_in_over[e]
            && let Some(v) = m
            && !var_in_under[v]
            && !var_in_over[v]
        {
            let well_idx = well_pairs.len();
            well_pairs.push((e, v));
            var_to_well[v] = Some(well_idx);
        }
    }

    let well_clusters = tarjan_well_clusters(&well_pairs, &var_to_well, &adj_eq);

    DulmageMendelsohn {
        under_equations,
        under_vars,
        well_clusters,
        over_equations,
        over_vars,
    }
}

fn collect_flagged(flags: &[bool]) -> Vec<usize> {
    flags
        .iter()
        .enumerate()
        .filter_map(|(idx, &flag)| flag.then_some(idx))
        .collect()
}

fn hopcroft_karp(
    num_equations: usize,
    num_vars: usize,
    adj_eq: &[Vec<usize>],
) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let mut match_eq = vec![None; num_equations];
    let mut match_var = vec![None; num_vars];
    let mut dist = vec![INF_DIST; num_equations];

    loop {
        let dist_nil = hk_bfs(&match_eq, &match_var, adj_eq, &mut dist);
        if dist_nil == INF_DIST {
            break;
        }
        for e in 0..num_equations {
            if match_eq[e].is_none() {
                hk_dfs(
                    e,
                    adj_eq,
                    &mut match_eq,
                    &mut match_var,
                    &mut dist,
                    dist_nil,
                );
            }
        }
    }

    (match_eq, match_var)
}

fn hk_bfs(
    match_eq: &[Option<usize>],
    match_var: &[Option<usize>],
    adj_eq: &[Vec<usize>],
    dist: &mut [usize],
) -> usize {
    let mut queue = VecDeque::new();
    for (e, &m) in match_eq.iter().enumerate() {
        if m.is_none() {
            dist[e] = 0;
            queue.push_back(e);
        } else {
            dist[e] = INF_DIST;
        }
    }

    let mut dist_nil = INF_DIST;
    while let Some(e) = queue.pop_front() {
        if dist[e] < dist_nil {
            for &v in &adj_eq[e] {
                match match_var[v] {
                    None => {
                        dist_nil = dist[e] + 1;
                    }
                    Some(e_next) => {
                        if dist[e_next] == INF_DIST {
                            dist[e_next] = dist[e] + 1;
                            queue.push_back(e_next);
                        }
                    }
                }
            }
        }
    }
    dist_nil
}

fn hk_dfs(
    e: usize,
    adj_eq: &[Vec<usize>],
    match_eq: &mut [Option<usize>],
    match_var: &mut [Option<usize>],
    dist: &mut [usize],
    dist_nil: usize,
) -> bool {
    let de = dist[e];
    if de >= dist_nil {
        return false;
    }
    for &v in &adj_eq[e] {
        let found = match match_var[v] {
            None => dist_nil == de + 1,
            Some(e_next) => {
                dist[e_next] == de + 1
                    && hk_dfs(e_next, adj_eq, match_eq, match_var, dist, dist_nil)
            }
        };
        if found {
            match_var[v] = Some(e);
            match_eq[e] = Some(v);
            return true;
        }
    }
    dist[e] = INF_DIST;
    false
}

/// Extracts SCCs from well-constrained core (`edge k1 -> k2` when `eq_{k1}` depends on `var_{k2}`),
/// returning clusters in sink-first topological dependency order.
fn tarjan_well_clusters(
    well_pairs: &[(usize, usize)],
    var_to_well: &[Option<usize>],
    adj_eq: &[Vec<usize>],
) -> Vec<RigidCluster> {
    let w = well_pairs.len();
    if w == 0 {
        return Vec::new();
    }

    let mut scc_adj = vec![Vec::new(); w];
    for (k1, &(eq_k1, _)) in well_pairs.iter().enumerate() {
        for &v in &adj_eq[eq_k1] {
            if let Some(k2) = var_to_well[v]
                && k2 != k1
            {
                scc_adj[k1].push(k2);
            }
        }
        scc_adj[k1].sort_unstable();
        scc_adj[k1].dedup();
    }

    let mut index = vec![None; w];
    let mut lowlink = vec![0usize; w];
    let mut on_stack = vec![false; w];
    let mut tarjan_stack = Vec::new();
    let mut dfs_stack = Vec::new();
    let mut next_index = 0usize;
    let mut clusters = Vec::new();

    for start in 0..w {
        if index[start].is_some() {
            continue;
        }
        index[start] = Some(next_index);
        lowlink[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        dfs_stack.push((start, 0usize));

        while let Some((u, edge_pos)) = dfs_stack.pop() {
            if edge_pos < scc_adj[u].len() {
                let v = scc_adj[u][edge_pos];
                dfs_stack.push((u, edge_pos + 1));
                if index[v].is_none() {
                    index[v] = Some(next_index);
                    lowlink[v] = next_index;
                    next_index += 1;
                    tarjan_stack.push(v);
                    on_stack[v] = true;
                    dfs_stack.push((v, 0));
                } else if on_stack[v]
                    && let Some(v_idx) = index[v]
                {
                    lowlink[u] = lowlink[u].min(v_idx);
                }
            } else {
                if let Some(u_idx) = index[u]
                    && lowlink[u] == u_idx
                {
                    let mut equations = Vec::new();
                    let mut vars = Vec::new();
                    while let Some(node) = tarjan_stack.pop() {
                        on_stack[node] = false;
                        equations.push(well_pairs[node].0);
                        vars.push(well_pairs[node].1);
                        if node == u {
                            break;
                        }
                    }
                    equations.sort_unstable();
                    vars.sort_unstable();
                    clusters.push(RigidCluster { equations, vars });
                }
                if let Some(&(parent, _)) = dfs_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[u]);
                }
            }
        }
    }

    clusters
}

#[cfg(test)]
mod tests {
    use super::decompose_bipartite;

    #[test]
    fn dm_orders_rigid_clusters_sinks_first() {
        // Cluster C (sink): eq 4 <-> var 4 (depends only on var 4)
        // Cluster B (2x2 SCC): eqs {2, 3} <-> vars {2, 3}, eq 2 also depends on var 4
        // Cluster A (downstream): eqs {0, 1} <-> vars {0, 1}, eq 0 depends on var 2
        let eq_vars = vec![
            vec![0, 1, 2], // eq 0 (depends on var 2 in B)
            vec![0, 1],    // eq 1
            vec![2, 3, 4], // eq 2 (depends on var 4 in C)
            vec![2, 3],    // eq 3
            vec![4],       // eq 4 (sink)
        ];

        let dm = decompose_bipartite(5, 5, &eq_vars);
        assert!(dm.under_equations.is_empty());
        assert!(dm.under_vars.is_empty());
        assert!(dm.over_equations.is_empty());
        assert!(dm.over_vars.is_empty());
        assert_eq!(dm.well_clusters.len(), 3);

        // Sink C must precede B, and B must precede A.
        assert_eq!(dm.well_clusters[0].equations, vec![4]);
        assert_eq!(dm.well_clusters[0].vars, vec![4]);
        assert_eq!(dm.well_clusters[1].equations, vec![2, 3]);
        assert_eq!(dm.well_clusters[1].vars, vec![2, 3]);
        assert_eq!(dm.well_clusters[2].equations, vec![0, 1]);
        assert_eq!(dm.well_clusters[2].vars, vec![0, 1]);
    }

    #[test]
    fn dm_separates_under_and_over_and_well_components() {
        // Over component: eqs {0, 1} on var 0
        // Well component: eq 2 on var 1 (also depends on over var 0)
        // Under component: eq 3 on vars {2, 3}
        let eq_vars = vec![
            vec![0],    // eq 0
            vec![0],    // eq 1
            vec![0, 1], // eq 2
            vec![2, 3], // eq 3
        ];

        let dm = decompose_bipartite(4, 4, &eq_vars);
        assert_eq!(dm.over_equations, vec![0, 1]);
        assert_eq!(dm.over_vars, vec![0]);
        assert_eq!(dm.well_clusters.len(), 1);
        assert_eq!(dm.well_clusters[0].equations, vec![2]);
        assert_eq!(dm.well_clusters[0].vars, vec![1]);
        assert_eq!(dm.under_equations, vec![3]);
        assert_eq!(dm.under_vars, vec![2, 3]);
    }

    #[test]
    fn dm_handles_pure_under_and_pure_over_and_empty() {
        let under = decompose_bipartite(1, 3, &[vec![0, 1, 2]]);
        assert_eq!(under.under_equations, vec![0]);
        assert_eq!(under.under_vars, vec![0, 1, 2]);
        assert!(under.well_clusters.is_empty());
        assert!(under.over_equations.is_empty());

        let over = decompose_bipartite(3, 2, &[vec![0, 1], vec![0, 1], vec![0, 1]]);
        assert_eq!(over.over_equations, vec![0, 1, 2]);
        assert_eq!(over.over_vars, vec![0, 1]);
        assert!(over.well_clusters.is_empty());
        assert!(over.under_equations.is_empty());

        let empty = decompose_bipartite(0, 0, &[]);
        assert!(empty.under_equations.is_empty());
        assert!(empty.well_clusters.is_empty());
        assert!(empty.over_equations.is_empty());
    }
}
