#ifndef HNSWATL_H
#define HNSWATL_H

/*
 * ATL (Affinity-aware Tuple Layout) -- post-build repack for the
 * original single-chain pgvector 0.8.0 HNSW layout.
 *
 * Unlike the SEN-based GPO repack, ElementTuples and NeighborTuples
 * share one page chain, so pages are filled by byte capacity and may
 * mix both tuple types.  The graph itself is built normally first
 * (spilling allowed), then this pass reorders the tuples in place:
 *
 *   stage 1  physical-order tuple IDs (unified E/N ID space) + maps
 *   stage 2  sample-query trace against the materialized index, folded
 *            into one bounded Space-Saving counter set
 *   stage 3  greedy affinity packing + refinement over byte-capacity
 *            pages, then the size-neutral page assembly (atl_assemble):
 *            whole affinity pages + free tuples as filler, exactly as
 *            many pages as the vanilla index has data pages
 *   stage 4  two-pass in-place rewrite (extract+remap to BufFile, then
 *            refill every data page), pointer translation, self-check
 *
 * The layout is size-neutral: the repacked index has the same number
 * of blocks as the vanilla one, so a fixed-size buffer covers the same
 * share of it and only the tuple placement differs.
 *
 * Stages 1-3 only read the index: any ERROR is caught by
 * AtlRepackMain and downgraded to a WARNING ("falling back to default
 * layout").  Stage 4 destroys the vanilla layout in place, so any
 * ERROR there aborts the whole CREATE INDEX (the transaction abort
 * discards the half-built index, the only crash-safe outcome; WAL is
 * emitted by BuildIndex's log_newpage_range only after this returns).
 */

#include "postgres.h"

#include "atlpack.h"
#include "hnsw.h"

/* GUC variables (defined in hnswatl.c, registered in hnsw.c) */
extern bool atl_repack;			/* hnsw.atl_repack */
extern bool atl_enable;		/* hnsw.atl_enable (also enables ATL) */
extern int	atl_sample_queries;	/* hnsw.atl_sample_queries */
extern int	atl_ef_search;		/* hnsw.atl_ef_search */
extern int	atl_window;		/* hnsw.atl_window */
extern int	atl_top_affinity;	/* hnsw.atl_top_affinity */
extern int	atl_refine_iterations; /* hnsw.atl_refine_iterations */
extern double atl_decay_lambda;	/* hnsw.atl_decay_lambda */
extern int	atl_seed_softmax;	/* hnsw.atl_seed_softmax */
extern int	atl_max_memory;	/* hnsw.atl_max_memory (MB, 0=auto) */
extern int	atl_affinity_slots;	/* hnsw.atl_affinity_slots (0=auto) */
extern bool	atl_locality_score_enabled;	/* hnsw.atl_locality_score */

/* Accepted for compatibility with the SEN-based GPO repack; ATL has a
 * single unified counter set, so this knob has no effect. */
extern int	atl_affinity_slots_neighbor;

/* BuildCallback hook: reservoir-sample one indexed heap TID.  Must be
 * called outside buildstate->tmpCtx (the array survives the reset). */
extern void AtlRepackSampleHeaptid(HnswBuildState *buildstate,
								   ItemPointer heaptid);

/* Main entry point, called from BuildIndex() after BuildGraph(). */
extern void AtlRepackMain(HnswBuildState *buildstate);

/* Release the BuildCallback sample reservoir. */
extern void AtlRepackFreeSamples(HnswBuildState *buildstate);

#endif							/* HNSWATL_H */
