mod fianco;

use std::time::Duration;

use fianco::{
    generate_zobrist_keys, pyarray_to_board, select_stable_pv, to_white_perspective, FiancoMove,
    FiancoPosition,
};
use numpy::PyArray2;
use pyo3::prelude::*;
use search_core::{SearchEngine, SearchError, SearchLimits};

const MAX_TT_SIZE: usize = 40_000_000;

#[pyclass]
struct FiancoAI {
    engine: SearchEngine<FiancoMove>,
    zobrist_table: fianco::ZobristTable,
    side_to_move_key: u64,
}

#[pymethods]
impl FiancoAI {
    #[new]
    fn new(_ai_player: i8) -> Self {
        let (zobrist_table, side_to_move_key) = generate_zobrist_keys();
        Self {
            engine: SearchEngine::new(MAX_TT_SIZE),
            zobrist_table,
            side_to_move_key,
        }
    }

    fn get_best_move(
        &mut self,
        _py: Python,
        board: &PyArray2<i8>,
        player: i8,
        max_depth: i32,
        max_time: u64,
    ) -> PyResult<(i32, Vec<FiancoMove>)> {
        let board_state = pyarray_to_board(board)?;
        let mut position =
            FiancoPosition::from_board(board_state, self.zobrist_table.clone(), self.side_to_move_key);
        let valid_moves = position.legal_moves(player);

        if valid_moves.len() == 1 {
            return Ok((404, vec![valid_moves[0]]));
        }

        let report = self
            .engine
            .search(
                &mut position,
                player,
                SearchLimits {
                    max_depth,
                    max_time: Duration::new(max_time, 0),
                },
            )
            .map_err(|error| match error {
                SearchError::Timeout => PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "Time limit reached before a full search iteration completed.",
                ),
            })?;

        for depth_result in &report.depth_results {
            println!(
                "Depth {}: Best Score = {}, PV = {:?}",
                depth_result.depth,
                to_white_perspective(depth_result.score, player),
                depth_result.pv
            );
        }

        let best_score = to_white_perspective(report.score, player);
        let pv = select_stable_pv(&report.depth_results, player).unwrap_or(report.pv);

        if pv.first().is_some() {
            Ok((best_score, pv))
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "No valid moves available for the AI.",
            ))
        }
    }

    #[pyo3(name = "get_tt_size")]
    fn get_tt_size(&self) -> PyResult<usize> {
        Ok(self.engine.tt_len())
    }
}

#[pymodule]
fn fianco_brain(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<FiancoAI>()?;
    Ok(())
}
