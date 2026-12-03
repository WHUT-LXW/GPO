#ifndef HNSWATL_H
#define HNSWATL_H

#include "postgres.h"
#include "utils/guc.h"
#include "hnsw.h"

/* ----------------------------------------------------------------
 * ATL (Affinity-aware Tuple Layout) Data Structures
 *
 * Build-time optimization that reorders tuple placement within
 * pages to improve buffer hit rate during HNSW search.  Traces are
 * collected by the re-layout pipeline (hnswrepack.c); this file
 * holds the affinity counters, the packing and the refinement:
 *   Phase 2 — Affinity Construction
 *   Phase 3 — Greedy Packing
 *   Phase 4 — Iterative Refinement
 * ----------------------------------------------------------------
 */

/* ========================
 * 1. Trace Collection (§3.2)
 *
 * A trace entry is one tuple access of a sampled query; entries are
 * recorded by hnswrepack.c while it walks the stored index.
 * ======================== */

/* ATL trace types */
#define ATL_TUPLE_ELEMENT  1
#define ATL_TUPLE_NEIGHBOR 2

/* Single trace entry — records one tuple access during search */
typedef struct AtlTraceEntry
{
	uint32		tuple_id;		/* Sequential ID assigned during build */
	uint8		type;			/* ATL_TUPLE_ELEMENT or ATL_TUPLE_NEIGHBOR */
	uint8		layer;			/* HNSW layer where access occurred */
	uint16		padding;		/* Alignment padding */
}			AtlTraceEntry;

/* Trace for a single sample query — transient buffer, folded into
 * the bounded per-row affinity counters as soon as the query
 * finishes and never kept resident */
typedef struct AtlQueryTrace
{
	int			nentries;		/* Number of entries recorded */
	int			max_entries;	/* Allocated capacity */
	AtlTraceEntry *entries;	/* Dynamic array of trace entries */
}			AtlQueryTrace;

/* ===============================
 * 1b. Bounded Affinity Counters (B3-2A)
 *
 * Every collected trace is folded into these per-row Space-Saving
 * counters, the affinity representation consumed by packing and
 * refinement.
 * =============================== */

/* partner value marking an unoccupied (empty) counter slot */
#define ATL_EMPTY_SLOT			PG_UINT32_MAX

/*
 * One monitored (partner, weight) pair of a tuple row's bounded
 * counter: partner is the co-visited tuple ID, weight the
 * accumulated time-decayed co-visit score.
 */
typedef struct AtlSlot
{
	uint32		partner;		/* Partner tuple ID; ATL_EMPTY_SLOT = empty */
	float		weight;			/* Accumulated time-decayed co-visit score */
}			AtlSlot;

/*
 * Bounded Space-Saving counters for one tuple type: every row keeps
 * at most M monitored partners, so the logical state is O(n_rows * M)
 * no matter how many distinct pairs the traces contain.
 *
 * Batch 3 D9 storage shape:
 *   - during trace collection only the rows that actually receive an
 *     offer exist ("rowhash": row ID -> M-slot block), so memory is
 *     O(non_empty_rows * M) instead of O(n_rows * M);
 *   - AtlFinalizeCounters() then packs the sparse rows, in row order
 *     and preserving each row's slot order, into a compact CSR:
 *     row_off[n_rows + 1] (int32) + slots[n_slots] (AtlSlot).
 * The per-row slot contents, and the order of the non-empty slots
 * within a row, are exactly the dense layout's -- every consumer
 * visits a row's slots in slot order either way.
 */

/* Sparse trace-phase row table (defined in hnswatl.c) */
struct rowcounter_hash;

/*
 * Direct-mapped cache in front of the sparse row hash: offers arrive
 * in bursts for the same row (every window partner of one trace entry
 * is offered twice), so a hit skips the hash probe.  The cached slot
 * block pointer is stable for the accumulator's lifetime (blocks are
 * allocated separately and never moved or freed until finalize).
 */
#define ATL_ROW_CACHE_SIZE 1024

typedef struct AtlRowCacheEntry
{
	uint32		row_plus1;		/* row ID + 1; 0 = empty */
	AtlSlot   *slots;			/* that row's M-slot block */
}			AtlRowCacheEntry;

typedef struct AtlBoundedCounters
{
	uint32		n_rows;			/* Tuple count of this type */
	int			m_slots;		/* M: slots per row; per-type effective
								 * value (m_e for element, m_n for
								 * neighbor counters) */
	struct rowcounter_hash *rowhash;	/* trace phase: sparse row blocks */
	AtlRowCacheEntry *row_cache;	/* ATL_ROW_CACHE_SIZE entries */
	MemoryContext context;		/* owns rowhash and the row blocks */
	AtlSlot   *slots;			/* CSR (after finalize): non-empty slots
								 * of all rows, in row/slot order */
	int32	   *row_off;		/* CSR row offsets, n_rows + 1 entries */
	uint32		n_slots;		/* CSR slot count (nnz) */
	uint32		n_nonempty_rows;	/* rows with >= 1 monitored partner */
	uint64		offers;			/* Total offers received */
	uint64		evictions;		/* Space-Saving evictions (full row) */
	uint64		used_slots;		/* non-empty slots (= n_slots once
								 * finalized) */
	bool		finalized;		/* CSR built? then slots/row_off are valid */
}			AtlBoundedCounters;

/*
 * Affinity accumulator: one bounded counter set per tuple type plus
 * the fold parameters (window/decay).
 */
typedef struct AtlAccumulator
{
	AtlBoundedCounters element_counters;	/* ElementTuple ID space */
	AtlBoundedCounters neighbor_counters;	/* NeighborTuple ID space */
	int			n_elements;		/* Total ElementTuple count */
	int			n_neighbors;	/* Total NeighborTuple count */
	int			n_completed;	/* Completed sample count, for logging */
	int			effective_window;	/* W: co-visit window actually used */
	float		effective_lambda;	/* lambda: decay actually used */
}			AtlAccumulator;

/* ===============================
 * 2. Affinity Structures (§3.3)
 * =============================== */

/* Single affinity entry — one (target, weight) pair */
typedef struct AtlAffinityEntry
{
	uint32		tuple_id;		/* Target tuple ID */
	float		affinity;		/* A(source, target) value */
}			AtlAffinityEntry;

/* ============================
 * 3. Packing Structures (§3.4, §3.5)
 * ============================ */

/* A logical page in the ATL layout (not a physical PostgreSQL page) */
typedef struct AtlPage
{
	int			page_id;		/* Logical page ID */
	int			n_tuples;		/* Current number of tuples in this page */
	int			capacity;		/* Max tuples (K — page capacity) */
	uint32	   *tuple_ids;		/* Array of tuple IDs in this page */
}			AtlPage;

/* =================================
 * 4. Build Status Enum (§4.3)
 * ================================= */

/* Layout status of a built index — persisted in the metapage */
typedef enum AtlBuildStatus
{
	ATL_BUILD_NOT_STARTED = 0, /* insertion order */
	ATL_BUILD_COMPLETED = 1,	/* re-layout completed */
}			AtlBuildStatus;

/* =================================
 * 5. ATL Configuration (§4.4)
 * ================================= */

/* ATL configuration — populated from GUC parameters */
typedef struct AtlConfig
{
	int			sample_queries; /* S: default 200 */
	int			ef_search;		/* ef for trace collection: default 64 */
	int			window;			/* W: co-visit window: default 100 */
	int			top_affinity;	/* K_affinity: default 20 */
	int			refine_iterations;	/* beta: default 5, 0 = skip Phase 4 */
	double		decay_lambda;	/* lambda: 0 = auto (W/3) */
	int			seed_softmax;	/* lambda_seed: default 10, 0 = deterministic */
	int			max_memory_mb;	/* Hard memory limit: 0 = auto */
	int			affinity_slots;	/* M: bounded Space-Saving slots per tuple */
	int			affinity_slots_neighbor;	/* M for NeighborTuple rows
										 * (0 = auto: min(affinity_slots,
										 * top_affinity + 4)) */
}			AtlConfig;

/* =================================
 * 6. GUC Variable Declarations (§4.4)
 * ================================= */

/* GUC variables — defined in hnswatl.c, used by hnsw.c for registration */
extern int		atl_sample_queries;
extern int		atl_ef_search;
extern int		atl_window;
extern int		atl_top_affinity;
extern int		atl_refine_iterations;
extern double	atl_decay_lambda;
extern int		atl_seed_softmax;
extern int		atl_max_memory;
extern int		atl_affinity_slots;
extern int		atl_affinity_slots_neighbor;

/* =================================
 * 7. Algorithm API Declarations
 * ================================= */

/* ----------------------------------------------------------------
 * Bounded-counter pipeline.  See hnswatl.c for the implementations.
 * ---------------------------------------------------------------- */

/* Allocate and zero both bounded counter sets (element + neighbor)
 * with the config-derived M per type; also sets window/lambda and
 * tuple counts. */
extern void AtlInitAccumulatorCounters(AtlAccumulator *acc,
										 AtlConfig *config,
										 int n_elements, int n_neighbors);

/* Fold one finished query trace into the bounded counters
 * (sliding-window time-decayed co-visit, symmetric offers). */
extern void AtlFoldTraceIntoCounters(AtlAccumulator *acc,
									  AtlQueryTrace *trace);

/* Convert both counter sets from the trace-phase sparse row table to
 * the compact CSR layout consumed by packing/refinement.  Must be
 * called once after all traces are folded; idempotent. */
extern void AtlFinalizeAccumulator(AtlAccumulator *acc);

/* Return one row's slots in slot order.  Before finalize this is the
 * sparse M-slot block (empty slots included, row absent => 0 slots);
 * after finalize it is the CSR range (non-empty slots only). */
extern void AtlCountersGetRow(const AtlBoundedCounters *counters,
							   uint32 row, const AtlSlot **slots,
							   int *n_slots);

/* Free both bounded counter sets of an accumulator. */
extern void AtlFreeAccumulator(AtlAccumulator *acc);

/* Log per-type counter statistics (offers/evictions/fill). */
extern void AtlLogCountersStats(const char *label,
								 const AtlBoundedCounters *counters);

/* Enforce the hnsw.atl_max_memory budget for an arbitrary ATL
 * pipeline context; tracks the peak in *peak_mem.  Raises ERROR on
 * breach (caller decides whether to catch it). */
extern void AtlCheckContextMemoryBudget(MemoryContext ctx,
										 AtlConfig *config,
										 Size *peak_mem,
										 const char *stage);

/* Opaque chunked arena backing the page structs and tuple_ids arrays
 * returned by AtlGreedyPackingFromCounters (implementation in
 * hnswatl.c).  Its
 * blocks are allocated in the caller's memory context and released
 * either by that context or by AtlFreePacking. */
typedef struct AtlPackArena AtlPackArena;

/* ----------------------------------------------------------------
 * D8: implicit zero-weight singleton tail of a packing result
 *
 * Once every positive-weight tuple has been placed, all remaining
 * tuples have weight zero; the original algorithm gives each of them
 * its own singleton page in ascending tuple-ID order.  At 100M those
 * pages are >99% of all pages (element counters report ~0.37%
 * non-empty rows), so they are no longer materialized:
 *
 *   - pages[] holds only the materialized pages; page IDs
 *     0..page_base-1 map 1:1 to pages[0..page_base-1];
 *   - a page ID >= page_base denotes the implicit singleton page of the
 *     tuple t with page_assignment[t] == page_id.  Implicit pages are
 *     numbered in ascending tuple-ID order, exactly like the old
 *     zero-weight branch, so page_assignment[], the page count and the
 *     flattened page-major write order are unchanged;
 *   - if refinement ever moves a tuple into an implicit page (the
 *     symmetric offer fold makes every partner of a positive-weight
 *     tuple positive-weight, so this is unreachable today, but the
 *     move semantics stay exact), the page is materialized on first
 *     access into a small page-ID-keyed overlay owned by the same
 *     arena.
 *
 * n_pages is the total logical page count (materialized + implicit);
 * callers must use AtlPackingTailPage() instead of pages[page_id].
 * ---------------------------------------------------------------- */
typedef struct AtlPackingTail
{
	int			page_base;		/* first implicit page ID (= number of
								 * materialized pages) */
	int			n_pages;		/* total logical page count */
	int			capacity;		/* K, used when materializing overlays */
	AtlPackArena *arena;		/* owns overlay page structs/IDs */
	int			n_overlays;		/* materialized implicit pages */
	int			overlay_cap;	/* overlay table size (power of 2, 0 = none) */
	uint32	   *overlay_keys;	/* page ID + 1; 0 = empty slot */
	AtlPage  **overlay_pages;	/* overlay page by slot */
}			AtlPackingTail;

/* Phase 3: Greedy seed-and-grow packing.  Every tuple's top-K
 * partners and point weight are extracted on demand from the bounded
 * counters; top_affinity is the per-row K (atl_top_affinity).
 * *out_arena receives the arena owning the page structs and
 * tuple_ids storage (NULL when the counters are empty).  *out_tail
 * describes the implicit zero-weight singleton tail (page_base ==
 * n_pages when every tuple was placed in a materialized page). */
extern void AtlGreedyPackingFromCounters(const AtlBoundedCounters *counters,
	int top_affinity, int K, int seed_softmax,
	int **out_page_assignment, AtlPage ***out_pages, int *out_n_pages,
	AtlPackArena **out_arena, AtlPackingTail *out_tail);

/* Release packing output: the page pointer array, the page
 * assignment, the overlay tables and all arena blocks. */
extern void AtlFreePacking(AtlPage **pages, int *page_assignment,
	AtlPackArena *arena, AtlPackingTail *tail);

/* Look up a logical page: pages[page_id] for materialized pages, the
 * overlay for a materialized implicit page, NULL for an implicit
 * singleton that refinement never touched.  page_id must be in
 * [0, tail->n_pages). */
extern AtlPage *AtlPackingTailPage(const AtlPackingTail *tail,
	AtlPage **pages, int page_id);

/* Materialize the implicit singleton page page_id (whose only tuple is
 * tuple_id) into the overlay and return it. */
extern AtlPage *AtlPackingTailMaterialize(AtlPackingTail *tail,
	int page_id, uint32 tuple_id);

/* Flatten a packing result into its page-major write order (order must
 * have n_tuples entries).  Equivalent to the old
 * "for each page, for each tuple_ids[]" loop. */
extern void AtlFlattenPacking(AtlPage **pages, const AtlPackingTail *tail,
	const int *P, uint32 n_tuples, const char *label, uint32 *order);

/* Phase 4: Iterative BNF-style refinement.  Each tuple's top-K is
 * extracted from its counter rows on the fly, once per tuple per
 * iteration. */
extern void AtlIterativeRefinementFromCounters(const AtlBoundedCounters *counters,
	int top_affinity, int *P, AtlPage **pages, AtlPackingTail *tail,
	int n_tuples, int max_iterations, int K);

/* Utility: populate AtlConfig from GUC variables */
extern void AtlPopulateConfig(AtlConfig *cfg);

#endif							/* HNSWATL_H */
