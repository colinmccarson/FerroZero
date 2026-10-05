use std::collections::HashSet;
use std::hash::DefaultHasher;
use std::hash::Hash;
use std::sync::Arc;
use futures;
use tokio;
use rand::prelude::*;
use rand::distr::weighted::WeightedIndex;
use rand::rng;
use crate::chessboard::Chessboard;
use crate::chessboard::Move;
use crate::chessboard::Colors;
use crate::consts::*;
use crate::datastructures::*;
use crate::inference_primitives::*;
use crate::tensor_buffer::InferenceClient;


pub enum TerminalState {
    LOSS,
    DRAW,
}


// Core idea is same as usual MCTS but replacing rollout with NN eval
pub struct ChessTree {
    expanded_arena: Arena<ExpandedPositionNode>,  // re-rooting drops children,
    deferred_arena: Arena<DeferredPositionNode>, // TODO subtree block arenas
    history: Vec<Chessboard>,
    total_move_count: u32,
    exploration: f64,
    rt_handle: tokio::runtime::Handle,
    inference_client: Arc<InferenceClient>,
    hasher: DefaultHasher,
}


#[derive(Clone)]
struct ExpandedPositionNode {
    index: usize,
    parent: usize,  // root when index == parent
    action: Option<Move>, // action taken to reach this node from the parent
    chessboard: Chessboard,
    value_sum: f64,
    visit_count: u32,
    probability: f64,  // assigned on node expansion
    children: Array<usize, 256>,
    deferred_children: HashSet<usize>,
    color_to_play: Colors,
    priors: Option<PositionPrior>,
}

impl ExpandedPositionNode {
    /// The expectation is that this function is called with the popped deferred node
    /// Inserts the node into the tree and returns a reference
    fn from_deferred_node_and_push(tree: &mut ChessTree, deferred_node: DeferredPositionNode) -> usize {
        let (priors, value) = match deferred_node.inference_result {
            Ok(future) => {
                let inference_result = tree.block_on(future).unwrap();
                let (p, v) = inference_result.to_priors_and_value();
                (Some(p), v)
            }
            Err(value) => { (None, value) } // for terminal nodes, we won't get a prior
        };
        let me = ExpandedPositionNode {
            index: 0, // set correctly below
            parent: deferred_node.parent,
            action: deferred_node.action,
            chessboard: deferred_node.chessboard,
            value_sum: value,
            visit_count: 1,
            probability: deferred_node.probability,
            children: Array::new(),
            deferred_children: HashSet::new(),
            color_to_play: deferred_node.color_to_play,
            priors,
        };
        let parent_index = me.parent;
        let ind = tree.expanded_arena.push(me);
        tree.expanded_arena.get_mut(ind).unwrap().index = ind;
        if ind != parent_index {
            tree.expanded_arena.get_mut(parent_index).unwrap().deferred_children.remove(&deferred_node.index);
            tree.expanded_arena.get_mut(parent_index).unwrap().children.push(ind);
        }
        ind
    }

    fn is_root(&self) -> bool {
        self.index == self.parent
    }

    fn mean_action_value_from_s(&self) -> f64 {
        self.value_sum / (self.visit_count as f64)
    }

    fn q_from_parent_perspective(&self) -> f64 {
        -self.mean_action_value_from_s()
    }

    fn ucb(&self, exploration: f64, parent_visit_count: f64) -> f64 { // Q(s,a) + U(s, a), s is the parent, a is self
        self.q_from_parent_perspective() + exploration * self.probability * (parent_visit_count.sqrt() / (1f64 + self.visit_count as f64))
    }

    fn is_visited(&self) -> bool {
        self.visit_count > 0
    }

    fn get_value(&self) -> f64 {
        self.value_sum
    }

    fn get_probability(&self, dirichlet_param: f64) -> f64 {
        self.probability // TODO dirichlet noise
    }

    fn increase_value(&mut self, value: f64) {
        self.visit_count += 1;
        self.value_sum += value;
    }

    fn get_parent<'a>(&self, tree: &'a ChessTree) -> &'a ExpandedPositionNode {
        tree.expanded_arena.get(self.parent).unwrap()
    }
}

struct DeferredPositionNode {
    index: usize,
    parent: usize,
    action: Option<Move>,
    chessboard: Chessboard,
    inference_result: Result<tokio::task::JoinHandle<PositionInferenceResult>, f64>,
    probability: f64,  // from parent
    color_to_play: Colors,
}

impl DeferredPositionNode {
    fn new_and_push(tree: &mut ChessTree, parent_index: usize, mv: Move) -> usize {
        let parent = tree.expanded_arena.get(parent_index).unwrap();
        let board = parent.chessboard.play_move(&mv);
        let inf_tens = DeferredPositionNode::make_tensor_from_parts(
            board, Colors::opposite_color(parent.color_to_play), parent, tree
        );
        let board_hash = board.get_slow_hash(&mut tree.hasher);
        let inf_req = PositionInferenceRequest::new(inf_tens, board_hash, tree.inference_client.get_id());
        let cli_ref = tree.inference_client.clone();
        let me = DeferredPositionNode {
            index: 0,  // reset correctly below
            parent: parent.index,
            probability: parent.priors.as_ref().unwrap().to_prob(&mv),
            action: Some(mv),
            chessboard: board.clone(),
            inference_result: Ok(tree.spawn(async move {
                cli_ref.single_inference(inf_req).await
            })),
            color_to_play: Colors::opposite_color(parent.color_to_play),
        };
        let ind = tree.deferred_arena.push(me);
        tree.deferred_arena.get_mut(ind).unwrap().index = ind;
        ind
    }

    fn new_and_push_with_value(tree: &mut ChessTree, parent_index: usize, mv: Move, value: f64) -> usize {
        let parent = tree.expanded_arena.get(parent_index).unwrap();
        let board = parent.chessboard.play_move(&mv);
        let me = DeferredPositionNode {
            index: 0,  // reset correctly below
            parent: parent.index,
            probability: parent.priors.as_ref().unwrap().to_prob(&mv),
            action: Some(mv),
            chessboard: board.clone(),
            inference_result: Err(value),
            color_to_play: Colors::opposite_color(parent.color_to_play),
        };
        let ind = tree.deferred_arena.push(me);
        tree.deferred_arena.get_mut(ind).unwrap().index = ind;
        ind
    }

    fn is_root(&self) -> bool {
        self.index == self.parent
    }

    pub fn new_game_root(tree: &mut ChessTree) -> usize {
        let board = Chessboard::new();
        let root_tens = board.to_root_tensor();
        let root_inf_req = PositionInferenceRequest::new(root_tens, board.get_slow_hash(&mut tree.hasher), tree.inference_client.get_id());
        let cli_ref = tree.inference_client.clone();
        let me = DeferredPositionNode {
            index: 0,
            parent: 0,
            action: None,
            chessboard: board.clone(),
            inference_result: Ok(tree.spawn(
                async move { cli_ref.single_inference(root_inf_req).await }
            )),
            probability: 1f64,
            color_to_play: Colors::WHITE,
        };
        tree.deferred_arena.push(me)
    }

    fn make_tensor_from_parts(chessboard: Chessboard, color_to_play: Colors, parent: &ExpandedPositionNode, tree: &ChessTree) -> PositionWithContextTensor {
        let meta = chessboard.to_mv_metadata_tensor(color_to_play, tree.total_move_count);
        let mut mvs: Array<PositionTensor, 8> = Array::new();
        mvs.push(chessboard.to_mv_tensor(color_to_play, tree.get_repetition_count(&chessboard, parent.index)));
        let mut history_count: usize = 7;
        let mut cur = tree.expanded_arena.get(parent.index).unwrap();
        while history_count != 0 && !cur.is_root() {
            mvs.push(cur.chessboard.to_mv_tensor(cur.color_to_play, tree.get_repetition_count(&chessboard, parent.index)));
            cur = &cur.get_parent(tree);
            history_count -= 1;
        }
        for i in 0..std::cmp::min(history_count, tree.history.len()) {
            mvs.push(tree.history[tree.history.len() - 1 - i].to_mv_tensor(color_to_play, tree.get_repetition_count(&chessboard, parent.index)));
            history_count -= 1;
        }
        for _ in 0..history_count {
            mvs.push(PositionTensor::new_zeros());
        }
        PositionWithContextTensor::new(mvs, meta)
    }
}

impl ChessTree {
    // concurrency utils
    fn spawn<F>(&self, fut: F) -> tokio::task::JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        self.rt_handle.spawn(async move {
            fut.await
        })
    }

    fn block_on<F: Future>(&self, future: F) -> F::Output {
        self.rt_handle.block_on(future)
    }

    pub fn finish(&self) {
        self.inference_client.close(self.rt_handle.clone());
    }

    pub fn new_with_inference(exploration: f64, rt: tokio::runtime::Handle) -> ChessTree {
        let mut me = ChessTree {
            expanded_arena: Arena::new(),
            deferred_arena: Arena::new(),
            history: Vec::new(),
            total_move_count: 0,
            rt_handle: rt.clone(),
            exploration,
            inference_client: InferenceClient::new(&REDIS_URI, rt.clone()),
            hasher: DefaultHasher::default()
        };

        let root_ind = DeferredPositionNode::new_game_root(&mut me);
        let root = me.deferred_arena.pop(root_ind); // reuses inference req code path
        ExpandedPositionNode::from_deferred_node_and_push(&mut me, root);
        me.expand_node(0);
        me
    }

    pub fn reroot(&mut self, temperature: f64) {
        // TODO also have a reroot method which maintains the explored subtree
        // TODO send node board, value, and probabilities to replay buffer
        let root = self.get_root();
        let probs = self.get_action_probabilities(temperature);
        let mut next_root = if temperature <= 1e-9 {
            root.children.iter().map(|&i| self.expanded_arena.get(i).unwrap()).max_by_key(|&x| x.visit_count).unwrap()
        } else {
            let mut rng = rng();
            let dist = WeightedIndex::new(&probs).unwrap();
            let child_index = dist.sample(&mut rng);
            let global_index = root.children[child_index];
            self.expanded_arena.get(global_index).unwrap()
        }.clone();
        self.history.push(root.chessboard);
        self.deferred_arena = Arena::new();
        self.expanded_arena = Arena::new();
        // next_root.index/.parent and its children/deferred_children all refer to
        // slots in the arenas we just discarded; it becomes slot 0 of the fresh
        // expanded_arena, so re-root it and rebuild its own deferred children there.
        next_root.index = 0;
        next_root.parent = 0;
        next_root.children = Array::new();
        next_root.deferred_children = HashSet::new();
        self.expanded_arena.push(next_root);
        self.expand_node(0);
    }

    fn get_repetition_count(&self, board: &Chessboard, parent_index: usize) -> u32 {
        let mut count = self.history.iter().filter(|&b| b == board).count() as u32; // TODO replace with zobrist eq
        let mut cur = self.expanded_arena.get(parent_index).unwrap();
        loop {
            if &cur.chessboard == board {
                count += 1;
            }
            if cur.is_root() {
                break;
            }
            cur = cur.get_parent(self);
        }
        count
    }

    fn get_action_probabilities(&self, temperature: f64) -> Vec<f64> {
        let total = self.get_root().children.iter().fold(0f64, |acc, &i| acc + (self.expanded_arena.get(i).unwrap().visit_count as f64).powf(1f64 / temperature));
        self.get_root().children.iter().map(|&i| (self.expanded_arena.get(i).unwrap().visit_count as f64).powf(1f64 / temperature) / total).collect()
    }

    fn select_child(&self, cur: &ExpandedPositionNode) -> Result<&ExpandedPositionNode, usize> {
        let parent_visit_count = cur.visit_count as f64;
        let expanded = cur.children.iter().map(|&i| {
            let child = self.expanded_arena.get(i).unwrap();
            (child.ucb(self.exploration, parent_visit_count), Ok(child))
        });
        let deferred = cur.deferred_children.iter().map(|&i| {
            let child = self.deferred_arena.get(i).unwrap();
            let u = self.exploration * child.probability * parent_visit_count.sqrt(); // Q = 0, N = 0
            (u, Err(i))
        });
        expanded.chain(deferred)
            .reduce(|a, b| if a.0 >= b.0 { a } else { b })
            .map(|(_, result)| result)
            .expect("expand_node should have populated at least one child or deferred child")
    }

    fn get_root(&self) -> &ExpandedPositionNode {
        self.expanded_arena.get(0).unwrap()
    }

    pub fn get_value(&self) -> f64 {
        self.get_root().value_sum
    }

    fn select_and_rollout(&mut self) {
        let mut cur = self.get_root();
        loop {
            // Terminal nodes have no children/deferred_children, so select_child has nothing to pick.
            if cur.priors.is_none() {
                let idx = cur.index;
                self.revisit_terminal(idx);
                return;
            }
            let preferred_child = self.select_child(cur);
            match preferred_child {
                Ok(child) => cur = child,
                Err(child_index) => {
                    self.rollout(child_index);
                    return;
                }
            }
        }
    }

    pub fn simulate(&mut self, num_simulations: u32) {
        for i in 0..num_simulations {
            self.select_and_rollout()
        }
    }

    // TODO try kalmogorov network (joe weber sent this to me)
    // TODO set illegal logits to -inf so they don't get gradient signal
    // TODO(cmccarson): need to keep a cleanup list somewhere; program may exit without
    // exploring all expanded nodes, but expand_node will generate inference requests for
    // all of them

    fn expand_node(&mut self, node_index: usize) {
        // borrow checker shenanigans
        let (nxt_boards, count, color_to_play) = {
            let node = self.expanded_arena.get(node_index).unwrap();
            let (nxt_boards, count) = node.chessboard.generate_next_legal_boards(node.color_to_play);
            (nxt_boards, count, node.color_to_play)
        };

        for i in 0..count {
            let (board, mv) = nxt_boards[i]; // TODO board & mv should probably not be Copy and just use clone where needed
            let maybe_terminal = self.get_terminal_position(&board, Colors::opposite_color(color_to_play), node_index);
            match maybe_terminal {
                None => {
                    let child_node = DeferredPositionNode::new_and_push(self, node_index, mv);
                    let node = self.expanded_arena.get_mut(node_index).unwrap();
                    node.deferred_children.insert(child_node);
                }
                Some(terminal) => {
                    let value = match terminal {
                        TerminalState::LOSS => { -1 }
                        TerminalState::DRAW => { 0 }
                    } as f64;
                    let child_node = DeferredPositionNode::new_and_push_with_value(self, node_index, mv, value);
                    let node = self.expanded_arena.get_mut(node_index).unwrap();
                    node.deferred_children.insert(child_node);
                }
            }
        }
    }

    /// Applies the deferred inference result & invalidates the deferred node index
    fn rollout(&mut self, deferred_node_index: usize) {
        let node = self.deferred_arena.pop(deferred_node_index);
        let cur_node_ind = ExpandedPositionNode::from_deferred_node_and_push(self, node);
        if self.expanded_arena.get(cur_node_ind).unwrap().priors.is_some() {
            self.expand_node(cur_node_ind);
        }
        let leaf_value = self.expanded_arena.get(cur_node_ind).unwrap().value_sum;
        self.backup(cur_node_ind, leaf_value);
    }

    // TODO(cmccarson) double check re-backing-up a terminal on every reselection is right.
    fn revisit_terminal(&mut self, leaf_index: usize) {
        let leaf_value = self.expanded_arena.get(leaf_index).unwrap().value_sum;
        self.backup(leaf_index, leaf_value);
    }

    /// Backs up leaf_value through leaf_index's ancestors to the root, flipping sign each ply.
    fn backup(&mut self, leaf_index: usize, leaf_value: f64) {
        let mut value = -leaf_value;
        let mut cur_node_ind = leaf_index;
        while !self.expanded_arena.get(cur_node_ind).unwrap().is_root() {
            let parent_ind = self.expanded_arena.get(cur_node_ind).unwrap().parent;
            let parent = self.expanded_arena.get_mut(parent_ind).unwrap();
            parent.increase_value(value);
            value = -value; // color switch
            cur_node_ind = parent.index;
        }
    }

    /// Color of the player trying to move
    pub fn get_terminal_position(&self, chessboard: &Chessboard, color: Colors, parent_index: usize) -> Option<TerminalState> {
        if chessboard.king_is_checkmated(color) {
            Some(TerminalState::LOSS)
        } else if chessboard.is_draw_by_insufficient_material_or_50_move_rule() || self.get_repetition_count(chessboard, parent_index) == 2 {
            Some(TerminalState::DRAW)
        } else {
            None
        }
    }
}
