//! Smart CPU thread pool with x86 physical-core selection and ARM64 Big.LITTLE performance-core
//! pinning (`cpu4..7` Cortex-A76 on LG V50 Snapdragon 855, skipping `cpu0..3` A55 efficiency cores).

use laya_core::HardwareReport;
#[cfg(not(target_arch = "wasm32"))]
use laya_core::pin_current_thread_to_cpus;
#[cfg(not(target_arch = "wasm32"))]
use laya_core::LayaError;
use laya_core::{Result, probe_hardware};

pub struct CpuThreadPool {
    num_threads: usize,
    pinned_cores: Vec<usize>,
    #[cfg(not(target_arch = "wasm32"))]
    pool: Option<rayon::ThreadPool>,
}

impl CpuThreadPool {
    /// Build a smart CPU worker pool:
    /// - `num_threads = None` (`auto`): uses `hw.recommended_threads` (physical cores on x86,
    ///   performance/big cores only on ARM64 Big.LITTLE).
    /// - `num_threads = Some(n)`: explicit `--threads N` override (`>= 1`).
    /// - When `n == 1` or on `wasm32`, executes directly on the caller thread with zero sync overhead.
    pub fn new(num_threads_override: Option<usize>) -> Result<(Self, HardwareReport)> {
        let hw = probe_hardware();

        #[cfg(target_arch = "wasm32")]
        {
            let _ = num_threads_override;
            return Ok((
                Self {
                    num_threads: 1,
                    pinned_cores: vec![0],
                },
                hw,
            ));
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let n = num_threads_override
                .filter(|&t| t > 0)
                .unwrap_or_else(|| hw.recommended_threads.max(1));

            let perf_cores = hw.performance_core_ids.clone();
            let active_cores: Vec<usize> = if !perf_cores.is_empty() {
                if n <= perf_cores.len() {
                    // Prefer the highest-clocked cores first on Prime+Gold clusters (e.g. cpu7..4 on SM8150)
                    // while keeping ascending order within homogeneous clusters.
                    perf_cores[perf_cores.len() - n..].to_vec()
                } else {
                    perf_cores.clone()
                }
            } else {
                (0..n).collect()
            };

            if n == 1 {
                // Pin single-thread execution on ARM64 Big.LITTLE to performance cluster if heterogeneous
                if !perf_cores.is_empty() && perf_cores.len() < hw.logical_cores {
                    let _ = pin_current_thread_to_cpus(&active_cores);
                }
                return Ok((
                    Self {
                        num_threads: 1,
                        pinned_cores: active_cores,
                        pool: None,
                    },
                    hw,
                ));
            }

            let cores_for_closure = active_cores.clone();
            let all_perf_for_fallback = perf_cores;
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|idx| format!("laya-cpu-{idx}"))
                .start_handler(move |idx| {
                    if !cores_for_closure.is_empty() {
                        if idx < cores_for_closure.len() {
                            let target = [cores_for_closure[idx]];
                            if !pin_current_thread_to_cpus(&target) && !all_perf_for_fallback.is_empty() {
                                let _ = pin_current_thread_to_cpus(&all_perf_for_fallback);
                            }
                        } else if !all_perf_for_fallback.is_empty() {
                            let _ = pin_current_thread_to_cpus(&all_perf_for_fallback);
                        }
                    }
                })
                .build()
                .map_err(|e| LayaError::Backend(format!("failed building CPU thread pool: {e}")))?;

            Ok((
                Self {
                    num_threads: n,
                    pinned_cores: active_cores,
                    pool: Some(pool),
                },
                hw,
            ))
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    #[inline]
    pub fn pinned_cores(&self) -> &[usize] {
        &self.pinned_cores
    }

    /// Execute `f(row_start, row_chunk_mut)` in parallel across disjoint row slices of `out`
    /// (`[total_rows, row_stride]`), splitting into at most `num_threads` coarse chunks for minimal
    /// scheduling overhead and maximal L2/L3 cache locality.
    #[inline]
    pub fn par_row_chunks<T, F>(&self, out: &mut [T], total_rows: usize, row_stride: usize, f: F)
    where
        T: Send + Sync,
        F: Fn(usize, &mut [T]) + Send + Sync,
    {
        if total_rows == 0 || row_stride == 0 {
            return;
        }
        debug_assert_eq!(out.len(), total_rows * row_stride);

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref pool) = self.pool
            && self.num_threads > 1
            && total_rows >= 2
        {
            use rayon::prelude::*;
            let rows_per_task = total_rows.div_ceil(self.num_threads).max(1);
            let elem_chunk = rows_per_task * row_stride;
            pool.install(|| {
                out.par_chunks_mut(elem_chunk)
                    .enumerate()
                    .for_each(|(task_idx, slice)| {
                        let row_start = task_idx * rows_per_task;
                        f(row_start, slice);
                    });
            });
            return;
        }

        f(0, out);
    }

    /// Execute `f(col_start, col_end)` in parallel across disjoint column bands `[col_start..col_end]`
    /// of `[total_rows, total_cols]` when `total_rows` is too small to saturate all worker cores
    /// along the `M` dimension (e.g. `B = 1` short sequence or Selective Decision Head `MS = 3..8`).
    #[inline]
    pub fn par_col_bands<F>(&self, total_cols: usize, align_cols: usize, f: F)
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        if total_cols == 0 {
            return;
        }

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref pool) = self.pool
            && self.num_threads > 1
            && total_cols > align_cols
        {
            use rayon::prelude::*;
            let align = align_cols.max(1);
            let total_units = total_cols.div_ceil(align);
            let units_per_task = total_units.div_ceil(self.num_threads).max(1);
            let cols_per_task = units_per_task * align;
            let num_tasks = total_cols.div_ceil(cols_per_task);
            pool.install(|| {
                (0..num_tasks).into_par_iter().for_each(|t| {
                    let cs = t * cols_per_task;
                    let ce = (cs + cols_per_task).min(total_cols);
                    if cs < ce {
                        f(cs, ce);
                    }
                });
            });
            return;
        }

        #[cfg(target_arch = "wasm32")]
        let _ = align_cols;
        f(0, total_cols);
    }

    /// Execute `f(idx)` across `0..count` independent items (e.g. `B * H` attention heads).
    #[inline]
    pub fn par_for<F>(&self, count: usize, f: F)
    where
        F: Fn(usize) + Send + Sync,
    {
        if count == 0 {
            return;
        }

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref pool) = self.pool
            && self.num_threads > 1
            && count >= 2
        {
            use rayon::prelude::*;
            pool.install(|| {
                (0..count).into_par_iter().for_each(&f);
            });
            return;
        }

        for i in 0..count {
            f(i);
        }
    }
}
