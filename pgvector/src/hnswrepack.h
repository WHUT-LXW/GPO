#ifndef HNSWREPACK_H
#define HNSWREPACK_H

/*
 * ATL P2 repack pipeline (stages 1-4)
 *
 * Build a plain vanilla index first (which may spill to disk at any
 * time), then run the trace collection against the *materialized*
 * index on disk.  The physical layout only needs tuple positions,
 * not the graph resident in memory.
 *
 * Stage 1 — Vanilla build (hnswbuild.c FlushPages:
 *           CreateGraphPages + WriteNeighborTuples), then
 *           physical-order ID assignment (one page scan; per-ID
 *           location/length forward maps + per-page ID bases).
 * Stage 2 — Trace collection on the on-disk index: per sampled
 *           query, walk the index pages like a real search
 *           (greedy ef=1 on layers > 0, atl_ef_search on layer 0)
 *           and fold every ElementTuple / NeighborTuple access into
 *           the shared bounded Space-Saving counters.
 * Stage 3 — Affinity packing (greedy + BNF refinement) producing
 *           the packed write orders; page counts and per-stage
 *           timings are logged.
 * Stage 4 — In-place two-pass rewrite: extract every tuple in
 *           packed order into temp BufFiles with all internal
 *           pointers remapped (etup->neighbortid, ntup->indextids),
 *           then rewrite the index pages into the packed layout
 *           (E chain contiguous from HNSW_HEAD_BLKNO, N chain after
 *           it), RelationTruncate the tail, finish the metapage and
 *           self-verify.  Unlike stages 1-3 (read-only, WARNING on
 *           failure), any stage 4 ERROR aborts the CREATE INDEX:
 *           from its pass 2 on there is no vanilla layout left to
 *           fall back to.
 *
 * This header is included from hnsw.h right after hnswatl.h, so
 * HnswBuildState is already forward-declared there.
 */

#include "postgres.h"
#include "utils/guc.h"

#include "hnswatl.h"

/* =================================
 * GUC Variable Declarations
 * ================================= */

/* Defined in hnswrepack.c, declared extern here and registered in
 * hnsw.c HnswInit() */
extern bool		atl_repack;

/* =================================
 * Pipeline Entry Points
 * ================================= */

/* BuildCallback hook: offer one indexed heap TID to the repack
 * reservoir sampler (S = hnsw.atl_sample_queries slots).  Cheap
 * no-op unless hnsw.atl_repack is on.  Must be called outside
 * buildstate->tmpCtx (the array survives the per-tuple reset). */
extern void	AtlRepackSampleHeaptid(HnswBuildState *buildstate,
									ItemPointer heaptid);

/* Main entry point, called from BuildIndex() after BuildGraph()
 * (i.e. after the vanilla index is fully materialized on disk).
 * Runs stages 1-3 read-only (any failure is downgraded to a WARNING
 * and the index keeps its vanilla layout), then stage 4 rewrites
 * the index in place in the packed layout (errors abort the build;
 * see the stage 4 note above).  All allocations live in
 * buildstate->repack_context, created and destroyed here. */
extern void	AtlRepackMain(HnswBuildState *buildstate);

#endif							/* HNSWREPACK_H */
