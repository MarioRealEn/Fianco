use ndarray::ArrayView2;
use numpy::PyArray2;
use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use search_core::{DepthResult, SearchGame};

pub const ROWS: usize = 9;
pub const COLS: usize = 9;
pub const MAX_SCORE: i32 = 1_000_000;
pub const DRAW_SCORE: i32 = -30;
pub const WIN_BY_TRIANGLE: i32 = 50_000;

pub type Board = [[i8; COLS]; ROWS];
pub type FiancoMove = (usize, usize, usize, usize);
pub type ZobristTable = Vec<Vec<[u64; 2]>>;

#[derive(Debug, Clone, Copy)]
pub struct FiancoUndo {
    previous_hash_key: u64,
    captured_piece: Option<(usize, usize, i8)>,
}

#[derive(Clone)]
pub struct FiancoPosition {
    board: Board,
    zobrist_table: ZobristTable,
    side_to_move_key: u64,
    current_hash_key: u64,
}

impl FiancoPosition {
    pub fn from_board(board: Board, zobrist_table: ZobristTable, side_to_move_key: u64) -> Self {
        let mut position = Self {
            board,
            zobrist_table,
            side_to_move_key,
            current_hash_key: 0,
        };
        position.current_hash_key = position.compute_hash_key();
        position
    }

    pub fn legal_moves(&self, player: i8) -> Vec<FiancoMove> {
        get_valid_moves(&self.board, player)
    }

    fn compute_hash_key(&self) -> u64 {
        let mut hash_key = 0u64;
        for row in 0..ROWS {
            for col in 0..COLS {
                let piece = self.board[row][col];
                if piece != 0 {
                    let piece_index = if piece == -1 { 0 } else { 1 };
                    hash_key ^= self.zobrist_table[row][col][piece_index];
                }
            }
        }
        hash_key
    }
}

impl SearchGame for FiancoPosition {
    type Move = FiancoMove;
    type Undo = FiancoUndo;

    fn generate_moves(&self, player_to_move: i8) -> Vec<Self::Move> {
        self.legal_moves(player_to_move)
    }

    fn evaluate(&self, player_to_move: i8) -> i32 {
        -player_to_move as i32 * evaluate_board_white_perspective(&self.board, player_to_move)
    }

    fn is_terminal(&self, player_to_move: i8) -> bool {
        is_game_over(&self.board, player_to_move)
    }

    fn position_hash(&self, player_to_move: i8) -> u64 {
        if player_to_move == 1 {
            self.current_hash_key ^ self.side_to_move_key
        } else {
            self.current_hash_key
        }
    }

    fn apply_move(&mut self, player_to_move: i8, mv: Self::Move) -> Self::Undo {
        let (from_row, from_col, to_row, to_col) = mv;
        let previous_hash_key = self.current_hash_key;
        let piece_index = if player_to_move == -1 { 0 } else { 1 };

        self.current_hash_key ^= self.zobrist_table[from_row][from_col][piece_index];
        self.board[from_row][from_col] = 0;

        let mut captured_piece = None;
        if (from_row as i32 - to_row as i32).abs() == 2 {
            let captured_row = (from_row + to_row) / 2;
            let captured_col = (from_col + to_col) / 2;
            let captured = self.board[captured_row][captured_col];

            if captured != 0 {
                let captured_index = if captured == -1 { 0 } else { 1 };
                self.current_hash_key ^= self.zobrist_table[captured_row][captured_col][captured_index];
                self.board[captured_row][captured_col] = 0;
                captured_piece = Some((captured_row, captured_col, captured));
            }
        }

        self.current_hash_key ^= self.zobrist_table[to_row][to_col][piece_index];
        self.board[to_row][to_col] = player_to_move;

        FiancoUndo {
            previous_hash_key,
            captured_piece,
        }
    }

    fn undo_move(&mut self, player_to_move: i8, mv: Self::Move, undo: Self::Undo) {
        let (from_row, from_col, to_row, to_col) = mv;
        self.board[from_row][from_col] = player_to_move;
        self.board[to_row][to_col] = 0;

        if let Some((captured_row, captured_col, captured_piece)) = undo.captured_piece {
            self.board[captured_row][captured_col] = captured_piece;
        }

        self.current_hash_key = undo.previous_hash_key;
    }

    fn next_depth(&self, depth: i32, _mv: Self::Move, undo: &Self::Undo) -> i32 {
        if undo.captured_piece.is_some() {
            depth
        } else {
            depth.saturating_sub(1)
        }
    }

    fn repetition_score(&self, player_to_move: i8) -> i32 {
        -player_to_move as i32 * DRAW_SCORE
    }
}

pub fn generate_zobrist_keys() -> (ZobristTable, u64) {
    let mut rng = StdRng::seed_from_u64(0);
    let mut zobrist_table = vec![vec![[0u64; 2]; COLS]; ROWS];

    for row in 0..ROWS {
        for col in 0..COLS {
            for piece_index in 0..2 {
                zobrist_table[row][col][piece_index] = rng.gen::<u64>();
            }
        }
    }

    (zobrist_table, rng.gen::<u64>())
}

pub fn pyarray_to_board(py_array: &PyArray2<i8>) -> PyResult<Board> {
    let binding = py_array.readonly();
    let board_view: ArrayView2<i8> = binding.as_array();

    if board_view.shape() != [ROWS, COLS] {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Invalid board shape: expected [{} x {}], got {:?}",
            ROWS,
            COLS,
            board_view.shape()
        )));
    }

    let mut board = [[0; COLS]; ROWS];
    for row in 0..ROWS {
        for col in 0..COLS {
            board[row][col] = board_view[[row, col]];
        }
    }

    Ok(board)
}

pub fn to_white_perspective(score: i32, root_player: i8) -> i32 {
    -root_player as i32 * score
}

pub fn select_stable_pv(
    depth_results: &[DepthResult<FiancoMove>],
    root_player: i8,
) -> Option<Vec<FiancoMove>> {
    let white_scores: Vec<(i32, i32, &Vec<FiancoMove>)> = depth_results
        .iter()
        .map(|result| (result.depth, to_white_perspective(result.score, root_player), &result.pv))
        .collect();

    let loss_in_sight = white_scores
        .iter()
        .any(|(_, score, _)| root_player as i32 * *score >= WIN_BY_TRIANGLE);
    let max_score_achieved = white_scores
        .iter()
        .any(|(_, score, _)| *score == -root_player as i32 * MAX_SCORE);

    let mut best_pv = None;
    let mut pv_last_iter = Vec::new();

    for (_, score, pv_candidate) in white_scores.iter().rev() {
        if loss_in_sight && root_player as i32 * *score < WIN_BY_TRIANGLE {
            best_pv = Some((*pv_candidate).clone());
            break;
        }

        if max_score_achieved && !loss_in_sight {
            best_pv = Some((*pv_candidate).clone());
            if *score != -root_player as i32 * MAX_SCORE {
                if !pv_last_iter.is_empty() {
                    best_pv = Some(pv_last_iter.clone());
                }
                break;
            }
            pv_last_iter = (*pv_candidate).clone();
        }
    }

    best_pv
}

fn get_valid_moves(board: &Board, player: i8) -> Vec<FiancoMove> {
    let captures = get_possible_captures(board, player);
    if captures.is_empty() {
        get_all_possible_moves(board, player)
    } else {
        captures
    }
}

fn get_possible_captures(board: &Board, player: i8) -> Vec<FiancoMove> {
    let mut captures = Vec::new();
    let direction = if player == 1 { 1 } else { -1 };

    for row in 0..ROWS {
        for col in 0..COLS {
            if board[row][col] != player {
                continue;
            }

            let enemy_row = row as i32 + direction;
            let landing_row = row as i32 + 2 * direction;
            let enemy_cols = [col as i32 - 1, col as i32 + 1];
            let landing_cols = [col as i32 - 2, col as i32 + 2];

            for index in 0..2 {
                let enemy_col = enemy_cols[index];
                let landing_col = landing_cols[index];

                if enemy_row >= 0
                    && enemy_row < ROWS as i32
                    && landing_row >= 0
                    && landing_row < ROWS as i32
                    && enemy_col >= 0
                    && enemy_col < COLS as i32
                    && landing_col >= 0
                    && landing_col < COLS as i32
                    && board[enemy_row as usize][enemy_col as usize] == -player
                    && board[landing_row as usize][landing_col as usize] == 0
                {
                    captures.push((row, col, landing_row as usize, landing_col as usize));
                }
            }
        }
    }

    captures
}

fn get_all_possible_moves(board: &Board, player: i8) -> Vec<FiancoMove> {
    let mut moves = Vec::new();
    let direction = if player == 1 { 1 } else { -1 };

    for row in 0..ROWS {
        for col in 0..COLS {
            if board[row][col] != player {
                continue;
            }

            let forward_row = row as i32 + direction;
            if forward_row >= 0 && forward_row < ROWS as i32 && board[forward_row as usize][col] == 0 {
                moves.push((row, col, forward_row as usize, col));
            }

            for delta_col in [-1, 1] {
                let side_col = col as i32 + delta_col;
                if side_col >= 0 && side_col < COLS as i32 && board[row][side_col as usize] == 0 {
                    moves.push((row, col, row, side_col as usize));
                }
            }
        }
    }

    moves
}

fn evaluate_board_white_perspective(board: &Board, player_to_move: i8) -> i32 {
    if is_game_over(board, player_to_move) {
        return player_to_move as i32 * MAX_SCORE;
    }

    let mut score = 0;
    let mut length_triangle_white = ROWS;
    let mut length_triangle_black = ROWS;
    let mut triangle_found = false;

    for row in 0..ROWS {
        for col in 0..COLS {
            match board[row][col] {
                -1 => {
                    if triangle_to_win(board, player_to_move, -1, row, col) {
                        length_triangle_white = length_triangle_white.min(row);
                        triangle_found = true;
                        continue;
                    }

                    if !triangle_found {
                        score += 20;
                        score += 3 * (ROWS - row - 1) as i32;
                        score += 2 * (col as i32 - 4).abs();
                    }
                }
                1 => {
                    if triangle_to_win(board, player_to_move, 1, row, col) {
                        length_triangle_black = length_triangle_black.min(ROWS - row - 1);
                        triangle_found = true;
                        continue;
                    }

                    if !triangle_found {
                        score -= 20;
                        score -= 3 * row as i32;
                        score -= 2 * (col as i32 - 4).abs();
                    }
                }
                _ => {}
            }
        }
    }

    if length_triangle_black != ROWS || length_triangle_white != ROWS {
        return (2 * (length_triangle_black as i32 - length_triangle_white as i32)
            - player_to_move as i32)
            * WIN_BY_TRIANGLE;
    }

    score
}

fn triangle_to_win(board: &Board, player_to_move: i8, player: i8, row: usize, col: usize) -> bool {
    let row = row as i32;
    let col = col as i32;
    let rows = ROWS as i32;
    let cols = COLS as i32;
    let player_i32 = player as i32;
    let step = -player_i32;

    let (end_row, start_row) = if player == 1 {
        (row + 1, rows - 1)
    } else {
        (row - 1, 0)
    };

    let delta_offset = if player_to_move == player { 1 } else { 0 };
    let mut current_row = start_row;

    loop {
        let delta = player_i32 * (current_row - row) - delta_offset;
        let start_col = (col - delta).max(0).min(cols - 1);
        let end_col = (col + delta).max(0).min(cols - 1);

        for current_col in start_col..=end_col {
            if board[current_row as usize][current_col as usize] == -player {
                return false;
            }
        }

        if current_row == end_row {
            break;
        }

        current_row += step;
    }

    true
}

fn is_game_over(board: &Board, player: i8) -> bool {
    is_winner(board, -player) || get_valid_moves(board, player).is_empty()
}

fn is_winner(board: &Board, player: i8) -> bool {
    let target_row = if player == 1 { ROWS - 1 } else { 0 };
    (0..COLS).any(|col| board[target_row][col] == player)
}

#[cfg(test)]
mod tests {
    use super::{generate_zobrist_keys, Board, FiancoPosition, SearchGame};

    #[test]
    fn mandatory_captures_are_prioritized() {
        let board: Board = {
            let mut board = [[0; 9]; 9];
            board[2][2] = 1;
            board[3][3] = -1;
            board
        };

        let (zobrist_table, side_to_move_key) = generate_zobrist_keys();
        let position = FiancoPosition::from_board(board, zobrist_table, side_to_move_key);
        let moves = position.generate_moves(1);

        assert_eq!(moves, vec![(2, 2, 4, 4)]);
    }

    #[test]
    fn apply_and_undo_restore_board_hash() {
        let board: Board = {
            let mut board = [[0; 9]; 9];
            board[2][2] = 1;
            board[3][3] = -1;
            board
        };

        let (zobrist_table, side_to_move_key) = generate_zobrist_keys();
        let mut position = FiancoPosition::from_board(board, zobrist_table, side_to_move_key);
        let original_hash = position.position_hash(1);
        let mv = (2, 2, 4, 4);

        let undo = position.apply_move(1, mv);
        position.undo_move(1, mv, undo);

        assert_eq!(position.position_hash(1), original_hash);
        assert_eq!(position.generate_moves(1), vec![(2, 2, 4, 4)]);
    }
}
