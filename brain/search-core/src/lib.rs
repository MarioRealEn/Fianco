use std::cmp::{max, min, Reverse};
use std::collections::HashMap;
use std::hash::Hash;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy)]
enum TTFlag {
    Exact,
    LowerBound,
    UpperBound,
}

#[derive(Debug, Clone, Copy)]
struct TTEntry<M> {
    best_move: Option<M>,
    eval: i32,
    depth: i32,
    flag: TTFlag,
}

#[derive(Debug, Clone, Copy)]
pub struct SearchLimits {
    pub max_depth: i32,
    pub max_time: Duration,
}

#[derive(Debug, Clone)]
pub struct DepthResult<M> {
    pub depth: i32,
    pub score: i32,
    pub pv: Vec<M>,
}

#[derive(Debug, Clone)]
pub struct SearchReport<M> {
    pub score: i32,
    pub pv: Vec<M>,
    pub depth_results: Vec<DepthResult<M>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchError {
    Timeout,
}

pub trait SearchGame {
    type Move: Copy + Eq + Hash;
    type Undo;

    fn generate_moves(&self, player_to_move: i8) -> Vec<Self::Move>;
    fn evaluate(&self, player_to_move: i8) -> i32;
    fn is_terminal(&self, player_to_move: i8) -> bool;
    fn position_hash(&self, player_to_move: i8) -> u64;
    fn apply_move(&mut self, player_to_move: i8, mv: Self::Move) -> Self::Undo;
    fn undo_move(&mut self, player_to_move: i8, mv: Self::Move, undo: Self::Undo);

    fn next_depth(&self, depth: i32, _mv: Self::Move, _undo: &Self::Undo) -> i32 {
        depth.saturating_sub(1)
    }

    fn repetition_score(&self, _player_to_move: i8) -> i32 {
        0
    }
}

pub struct SearchEngine<M> {
    tt: HashMap<u64, TTEntry<M>>,
    hash_history: Vec<u64>,
    root_move_scores: HashMap<M, i32>,
    max_tt_size: usize,
}

impl<M> SearchEngine<M>
where
    M: Copy + Eq + Hash,
{
    pub fn new(max_tt_size: usize) -> Self {
        Self {
            tt: HashMap::new(),
            hash_history: Vec::new(),
            root_move_scores: HashMap::new(),
            max_tt_size,
        }
    }

    pub fn tt_len(&self) -> usize {
        self.tt.len()
    }

    pub fn search<G>(
        &mut self,
        game: &mut G,
        player_to_move: i8,
        limits: SearchLimits,
    ) -> Result<SearchReport<M>, SearchError>
    where
        G: SearchGame<Move = M>,
    {
        if self.tt.len() >= self.max_tt_size {
            self.tt.clear();
            println!("Transposition Table cleared.");
        }

        self.hash_history.clear();
        self.root_move_scores.clear();

        let start_time = Instant::now();
        let root_hash = game.position_hash(player_to_move);
        self.hash_history.push(root_hash);

        let mut best_score = None;
        let mut best_pv = Vec::new();
        let mut depth_results = Vec::new();

        for depth in 1..=limits.max_depth {
            if start_time.elapsed() >= limits.max_time {
                println!("Time limit reached. Breaking out of the search loop.");
                break;
            }

            match self.negamax(
                game,
                depth,
                player_to_move,
                i32::MIN + 1,
                i32::MAX,
                true,
                &start_time,
                limits.max_time,
            ) {
                Ok((score, pv)) => {
                    best_score = Some(score);
                    best_pv = pv.clone();
                    depth_results.push(DepthResult { depth, score, pv });
                }
                Err(SearchError::Timeout) => {
                    println!("Time limit reached during negamax. Breaking out of the search loop.");
                    break;
                }
            }
        }

        self.hash_history.clear();

        match best_score {
            Some(score) => Ok(SearchReport {
                score,
                pv: best_pv,
                depth_results,
            }),
            None => Err(SearchError::Timeout),
        }
    }

    fn negamax<G>(
        &mut self,
        game: &mut G,
        depth: i32,
        player_to_move: i8,
        mut alpha: i32,
        mut beta: i32,
        is_root: bool,
        start_time: &Instant,
        max_time: Duration,
    ) -> Result<(i32, Vec<M>), SearchError>
    where
        G: SearchGame<Move = M>,
    {
        if start_time.elapsed() >= max_time {
            return Err(SearchError::Timeout);
        }

        let key = game.position_hash(player_to_move);
        let old_alpha = alpha;
        let repetitions = self.hash_history.iter().filter(|&&hash| hash == key).count();
        if repetitions >= 3 {
            return Ok((game.repetition_score(player_to_move), Vec::new()));
        }

        let mut best_move_from_tt = None;
        if let Some(entry) = self.tt.get(&key).copied() {
            if entry.depth >= depth {
                match entry.flag {
                    TTFlag::Exact => {
                        let pv = entry.best_move.into_iter().collect();
                        return Ok((entry.eval, pv));
                    }
                    TTFlag::LowerBound => alpha = max(alpha, entry.eval),
                    TTFlag::UpperBound => beta = min(beta, entry.eval),
                }

                if alpha >= beta {
                    return Ok((entry.eval, entry.best_move.into_iter().collect()));
                }
            }

            best_move_from_tt = entry.best_move;
        }

        if depth == 0 || game.is_terminal(player_to_move) {
            return Ok((game.evaluate(player_to_move), Vec::new()));
        }

        let mut moves = game.generate_moves(player_to_move);
        if moves.is_empty() {
            return Ok((game.evaluate(player_to_move), Vec::new()));
        }

        self.order_moves(&mut moves, is_root, best_move_from_tt);

        let mut max_eval = i32::MIN + 1;
        let mut best_pv = Vec::new();

        for mv in moves {
            let undo = game.apply_move(player_to_move, mv);
            let child_hash = game.position_hash(-player_to_move);
            self.hash_history.push(child_hash);

            let new_depth = game.next_depth(depth, mv, &undo);
            let result = self.negamax(
                game,
                new_depth,
                -player_to_move,
                -beta,
                -alpha,
                false,
                start_time,
                max_time,
            );

            self.hash_history.pop();
            game.undo_move(player_to_move, mv, undo);

            match result {
                Ok((eval, pv)) => {
                    let eval = -eval;

                    if eval > max_eval {
                        max_eval = eval;
                        best_pv = pv;
                        best_pv.insert(0, mv);
                    }

                    alpha = max(alpha, eval);
                    if alpha >= beta {
                        break;
                    }
                }
                Err(SearchError::Timeout) => return Err(SearchError::Timeout),
            }
        }

        let flag = if max_eval <= old_alpha {
            TTFlag::UpperBound
        } else if max_eval >= beta {
            TTFlag::LowerBound
        } else {
            TTFlag::Exact
        };

        self.tt.insert(
            key,
            TTEntry {
                best_move: best_pv.first().copied(),
                eval: max_eval,
                depth,
                flag,
            },
        );

        if is_root {
            if let Some(best_move) = best_pv.first().copied() {
                self.root_move_scores.insert(best_move, max_eval);
            }
        }

        Ok((max_eval, best_pv))
    }

    fn order_moves(&self, moves: &mut Vec<M>, is_root: bool, best_move_from_tt: Option<M>) {
        if is_root {
            moves.sort_by_key(|mv| Reverse(self.root_move_scores.get(mv).copied().unwrap_or(i32::MIN)));
        }

        if let Some(best_move) = best_move_from_tt {
            if let Some(index) = moves.iter().position(|&mv| mv == best_move) {
                moves.swap(0, index);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SearchEngine, SearchGame, SearchLimits};
    use std::time::Duration;

    #[derive(Debug, Clone)]
    struct TakeAway {
        stones: u8,
    }

    impl SearchGame for TakeAway {
        type Move = u8;
        type Undo = u8;

        fn generate_moves(&self, _player_to_move: i8) -> Vec<Self::Move> {
            [1, 2]
                .into_iter()
                .filter(|take| *take <= self.stones)
                .collect()
        }

        fn evaluate(&self, _player_to_move: i8) -> i32 {
            if self.stones == 0 {
                -1_000
            } else {
                0
            }
        }

        fn is_terminal(&self, _player_to_move: i8) -> bool {
            self.stones == 0
        }

        fn position_hash(&self, player_to_move: i8) -> u64 {
            self.stones as u64 ^ (((player_to_move == 1) as u64) << 32)
        }

        fn apply_move(&mut self, _player_to_move: i8, mv: Self::Move) -> Self::Undo {
            self.stones -= mv;
            mv
        }

        fn undo_move(&mut self, _player_to_move: i8, _mv: Self::Move, undo: Self::Undo) {
            self.stones += undo;
        }
    }

    #[test]
    fn generic_engine_can_search_a_different_game() {
        let mut engine = SearchEngine::new(1_024);
        let mut game = TakeAway { stones: 4 };
        let report = engine
            .search(
                &mut game,
                1,
                SearchLimits {
                    max_depth: 4,
                    max_time: Duration::from_secs(1),
                },
            )
            .expect("search should finish");

        assert_eq!(report.pv.first().copied(), Some(1));
        assert!(report.score > 0);
    }
}
