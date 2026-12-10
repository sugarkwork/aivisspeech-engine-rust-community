//! Joint selection after each span's pronunciation has been chosen.
//! Scores are MeCab connection costs, not tsqyomi logits.
use std::collections::HashMap;
use serde::Deserialize;

#[derive(Debug,Deserialize)]
pub struct PathChoice {
    pub path_id:usize,
    pub node_ids:Vec<usize>,
    pub left_boundary_cost:i64,
    pub right_boundary_cost:i64,
    pub boundary_cost:i64,
}

#[derive(Clone,Ord,PartialOrd,Eq,PartialEq)]
struct State { cost:i64, ids:Vec<usize>, last_node:usize, last_right:i64 }

pub fn select(groups:&[Vec<PathChoice>], edges:&HashMap<(usize,usize),i64>)->Vec<usize> {
    if groups.is_empty() || groups.iter().flatten().any(|p|p.node_ids.is_empty()){return Vec::new();}
    if groups.len()==1 {
        return groups[0].iter().min_by_key(|p|(p.boundary_cost,p.path_id))
            .map_or_else(Vec::new,|p|vec![p.path_id]);
    }
    let mut states:Vec<_>=groups[0].iter().map(|p|State{
        cost:p.left_boundary_cost,ids:vec![p.path_id],last_node:*p.node_ids.last().unwrap(),
        last_right:p.right_boundary_cost,
    }).collect();
    for group in &groups[1..] {
        let mut next=Vec::new();
        for p in group {
            let runner=states.iter().filter_map(|previous|{
                let c=edges.get(&(previous.last_node,p.node_ids[0]))?;
                Some((previous.cost.checked_add(*c)?,previous))
            }).min_by(|(a,x),(b,y)|a.cmp(b).then_with(||x.ids.cmp(&y.ids)));
            if let Some((cost,prev))=runner {
                let mut ids=prev.ids.clone();
                ids.push(p.path_id);
                next.push(State{cost,ids,last_node:*p.node_ids.last().unwrap(),last_right:p.right_boundary_cost});
            }
        }
        if next.is_empty(){return Vec::new();}
        states=next;
    }
    states.into_iter().filter_map(|s|Some((s.cost.checked_add(s.last_right)?,s.ids)))
        .min().map_or_else(Vec::new,|(_,ids)|ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Deserialize)]
    struct Fixture {
        groups:Vec<Vec<PathChoice>>,edges:Vec<(usize,usize,i64)>,expected:Vec<usize>,
    }
    #[test]
    #[ignore="requires joint-path fixtures rendered by the exact official implementation"]
    fn official_joint_paths() {
        let f:Vec<Fixture>=serde_json::from_slice(&std::fs::read(
            std::env::var_os("AIVIS_TSQYOMI_JOINT_FIXTURE").unwrap()).unwrap()).unwrap();
        assert!(f.len()>=100);
        for (i,k) in f.into_iter().enumerate() {
            let edges=k.edges.into_iter().map(|(a,b,c)|((a,b),c)).collect();
            assert_eq!(select(&k.groups,&edges),k.expected,"case {i}");
        }
    }
}