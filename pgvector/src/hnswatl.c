/* ----------------------------------------------------------------
 * hnswatl.c -- ATL (Affinity-aware Tuple Layout)
 *
 * Build-time optimization that reorders tuple placement within pages
 * to improve buffer hit rate during HNSW search.
 *
 * Affinity construction, packing and refinement.  Every access trace
 * the re-layout pipeline collects (hnswrepack.c) is folded into
 * bounded per-row Space-Saving counters; the greedy packing and the
 * iterative refinement of the write order then read each tuple's
 * top-K partners straight from those counters.
 * ----------------------------------------------------------------
 */

#include "postgres.h"

#include <math.h>
#include <float.h>

#include "hnsw.h"
#include "lib/simplehash.h"
#include "miscadmin.h"
#include "utils/memutils.h"

/* GUC variables -- defined here, declared extern in hnswatl.h */
int		atl_sample_queries = 200;
int		atl_ef_search = 64;
int		atl_window = 100;
int		atl_top_affinity = 20;
int		atl_refine_iterations = 5;
double	atl_decay_lambda = 0;		/* 0 = auto (W/3) */
int		atl_seed_softmax = 10;
int		atl_max_memory = 0;		/* 0 = auto (maintenance_work_mem * 0.5) */
int		atl_affinity_slots = 0;	/* M: 0 = auto: ceil(1.6 * K_affinity) */
int		atl_affinity_slots_neighbor = 0;	/* 0 = auto: min(atl_affinity_slots,
													 * atl_top_affinity + 4) */

/* ==================================================================
 * Phase 2: Affinity Construction
 *
 * Folds the sampled query traces into time-decayed co-visit counters
 * within a sliding window (plan Section 3.3, bounded-approximation
 * variant):
 *   1. While each query trace is collected, accumulate co-visit
 *      affinities into per-row bounded Space-Saving counters -- one
 *      counter set per tuple type (ElementTuple and NeighborTuple ID
 *      spaces each get their own), each holding a fixed M slots per
 *      tuple row.
 *   2. After the last trace, pack the non-empty rows into a compact
 *      CSR (AtlFinalizeCounters).  Packing, refinement and lookups
 *      read each row's top-K entries on demand (AtlExtractRowTopK),
 *      so no O(n * K) affinity matrix is ever materialized.
 * ================================================================== */

/*
 * Compare affinity entries by retention quality.
 *
 * Higher affinity is better.  Equal affinities are ordered by tuple ID so
 * that both heap eviction and final output are deterministic.  The old
 * affinity-only qsort left equal-affinity entries unordered; choosing the
 * lower tuple ID merely canonicalizes that otherwise equivalent tie.
 */
static inline int
AtlCompareAffinityQuality(const AtlAffinityEntry *a,
						   const AtlAffinityEntry *b)
{
	if (a->affinity > b->affinity)
		return 1;
	if (a->affinity < b->affinity)
		return -1;
	if (a->tuple_id < b->tuple_id)
		return 1;
	if (a->tuple_id > b->tuple_id)
		return -1;
	return 0;
}

/* Comparison function for final affinity-descending row order. */
static int
compare_affinity_desc(const void *a, const void *b)
{
	const AtlAffinityEntry *ea = (const AtlAffinityEntry *) a;
	const AtlAffinityEntry *eb = (const AtlAffinityEntry *) b;
	int			quality = AtlCompareAffinityQuality(ea, eb);

	return -quality;
}

/* ----------------------------------------------------------------
 * AtlMemoryBudget
 *
 * Return the memory budget for the ATL pipeline in bytes:
 *   - hnsw.atl_max_memory > 0: the explicit value in MB
 *   - 0 (auto): half of maintenance_work_mem
 * ---------------------------------------------------------------- */
static Size
AtlMemoryBudget(AtlConfig *config)
{
	if (config->max_memory_mb > 0)
		return (Size) config->max_memory_mb * 1024 * 1024;

	return (Size) maintenance_work_mem * 1024L / 2;
}

/* ----------------------------------------------------------------
 * AtlCheckContextMemoryBudget
 *
 * Enforce the hnsw.atl_max_memory budget (auto = half of
 * maintenance_work_mem) for an arbitrary ATL pipeline context.
 * Measures the context with all its children and tracks the peak in
 * *peak_mem for the end-of-pipeline memory log.
 *
 * Raises ERROR when the budget is exceeded; the re-layout pipeline's
 * AtlRepackMain() catches it and falls back to the vanilla layout.
 * ---------------------------------------------------------------- */
void
AtlCheckContextMemoryBudget(MemoryContext ctx, AtlConfig *config,
							 Size *peak_mem, const char *stage)
{
	Size		used;
	Size		budget;

	used = MemoryContextMemAllocated(ctx, true);
	if (used > *peak_mem)
		*peak_mem = used;

	budget = AtlMemoryBudget(config);
	if (used > budget)
		ereport(ERROR,
				(errcode(ERRCODE_OUT_OF_MEMORY),
				 errmsg("ATL pipeline memory (%zu MB) exceeded hnsw.atl_max_memory budget (%zu MB) at stage %s",
						used / (1024 * 1024), budget / (1024 * 1024), stage),
				 errhint("Increase hnsw.atl_max_memory, or increase maintenance_work_mem (auto budget is half of it).")));
}

/*
 * Trace-phase sparse row table (batch 3 D9).
 *
 * The dense n_rows x M array only ever holds a few hundred thousand
 * non-empty rows even at 100M tuples (the 400 sample queries touch a
 * bounded set of tuples), so 44.8 GB of mostly-empty slots are
 * replaced by a row hash whose entries own one M-slot block each.
 * The block starts all-empty exactly like a dense row, so the
 * Space-Saving semantics -- including which slot a free partner lands
 * in and the "first minimum slot" eviction choice -- are unchanged.
 */
typedef struct AtlRowBlock
{
	uint32		row;			/* row ID (hash key) */
	AtlSlot   *slots;			/* M slots of this row */
	char		status;			/* simplehash bucket status */
}			AtlRowBlock;

static inline uint32
AtlHashRow(uint32 row)
{
	uint32		h = row * 2654435761u;

	return h ^ (h >> 16);
}

#define SH_PREFIX rowcounter
#define SH_ELEMENT_TYPE AtlRowBlock
#define SH_KEY_TYPE uint32
#define SH_KEY row
#define SH_HASH_KEY(tb, key) AtlHashRow(key)
#define SH_EQUAL(tb, a, b) ((a) == (b))
#define SH_SCOPE static inline
#define SH_DECLARE
#include "lib/simplehash.h"

#define SH_PREFIX rowcounter
#define SH_ELEMENT_TYPE AtlRowBlock
#define SH_KEY_TYPE uint32
#define SH_KEY row
#define SH_HASH_KEY(tb, key) AtlHashRow(key)
#define SH_EQUAL(tb, a, b) ((a) == (b))
#define SH_SCOPE static inline
#define SH_DEFINE
#include "lib/simplehash.h"

/* ----------------------------------------------------------------
 * AtlInitCounters
 *
 * Initialize one bounded counter set for trace collection: only the
 * sparse row hash is created here; a row's M slots are allocated on
 * its first offer.  Every slot (and every byte of a fresh block) is
 * marked empty with one memset (partner = ATL_EMPTY_SLOT is
 * all-ones): palloc0 alone leaves partner == 0 (a valid tuple ID), so
 * the empty marker must be written explicitly.
 *
 * INVARIANT: the 0xFF fill also makes the weight of every empty slot
 * a NaN.  No path may read an empty slot's weight: every consumer
 * tests partner != ATL_EMPTY_SLOT first and never compares or sums
 * the weight of an empty slot (AtlOfferToCounters skips empty slots
 * in its min scan, the row views / row-weight sums skip them, and
 * AtlRepackTopKPartners filters them out before qsort).
 * ---------------------------------------------------------------- */
static void
AtlInitCounters(AtlBoundedCounters *counters, uint32 n_rows, int m_slots)
{
	memset(counters, 0, sizeof(*counters));
	counters->n_rows = n_rows;
	counters->m_slots = m_slots;
	counters->context = CurrentMemoryContext;
	counters->rowhash = rowcounter_create(counters->context, 1024, NULL);
	counters->row_cache = (AtlRowCacheEntry *)
		palloc0(ATL_ROW_CACHE_SIZE * sizeof(AtlRowCacheEntry));
}

/* Free every sparse row block, then the hash table itself. */
static void
AtlFreeSparseRows(AtlBoundedCounters *counters)
{
	if (counters->rowhash != NULL)
	{
		rowcounter_iterator it;
		AtlRowBlock *rb;

		rowcounter_start_iterate(counters->rowhash, &it);
		while ((rb = rowcounter_iterate(counters->rowhash, &it)) != NULL)
		{
			if (rb->slots != NULL)
				pfree(rb->slots);
			rb->slots = NULL;
		}

		rowcounter_destroy(counters->rowhash);
		counters->rowhash = NULL;
	}
}

/* ----------------------------------------------------------------
 * AtlFreeCounters
 *
 * Free one bounded counter set (sparse rows or the finalized CSR).
 * ---------------------------------------------------------------- */
static void
AtlFreeCounters(AtlBoundedCounters *counters)
{
	AtlFreeSparseRows(counters);

	if (counters->slots != NULL)
	{
		pfree(counters->slots);
		counters->slots = NULL;
	}
	if (counters->row_off != NULL)
	{
		pfree(counters->row_off);
		counters->row_off = NULL;
	}
	if (counters->row_cache != NULL)
	{
		pfree(counters->row_cache);
		counters->row_cache = NULL;
	}

	counters->n_slots = 0;
	counters->n_nonempty_rows = 0;
	counters->finalized = false;
}

/* ----------------------------------------------------------------
 * AtlOfferToCounters
 *
 * Offer one (partner, weight) contribution to a tuple row's M
 * bounded slots (single linear probe):
 *   - partner already monitored  -> exact accumulation
 *   - not monitored, free slot   -> insert
 *   - not monitored, row full    -> Space-Saving eviction: the new
 *     key replaces the minimum-weight slot and inherits its weight
 *     (classic semantics), so the retained weight only ever
 *     over-estimates.
 *
 * The row's block is created on first offer (D9).  Offers can run
 * with a short-lived caller context current (the repack trace uses a
 * per-query context), so blocks come from counters->context.
 * ---------------------------------------------------------------- */
static void
AtlOfferToCounters(AtlBoundedCounters *counters, uint32 row,
					uint32 partner, float weight)
{
	AtlRowBlock *rb;
	AtlSlot   *slots;
	bool		found;
	int			m = counters->m_slots;
	int			free_slot = -1;
	int			min_slot = 0;
	uint32		ci = AtlHashRow(row) & (ATL_ROW_CACHE_SIZE - 1);
	AtlRowCacheEntry *ce = &counters->row_cache[ci];

	/* A hit skips the hash probe; the block pointer itself is stable */
	if (ce->row_plus1 == row + 1)
		slots = ce->slots;
	else
	{
		rb = rowcounter_insert(counters->rowhash, row, &found);
		if (!found)
		{
			rb->slots = (AtlSlot *)
				MemoryContextAlloc(counters->context,
								   (Size) m * sizeof(AtlSlot));
			memset(rb->slots, 0xFF, (Size) m * sizeof(AtlSlot));
		}
		slots = rb->slots;
		ce->row_plus1 = row + 1;
		ce->slots = slots;
	}

	counters->offers++;

	for (int s = 0; s < m; s++)
	{
		if (slots[s].partner == partner)
		{
			slots[s].weight += weight;
			return;
		}
		if (slots[s].partner == ATL_EMPTY_SLOT)
		{
			if (free_slot < 0)
				free_slot = s;
			continue;
		}
		if (slots[s].weight < slots[min_slot].weight)
			min_slot = s;
	}

	if (free_slot >= 0)
	{
		slots[free_slot].partner = partner;
		slots[free_slot].weight = weight;
		counters->used_slots++;
		return;
	}

	/* Row full: Space-Saving eviction */
	slots[min_slot].weight += weight;
	slots[min_slot].partner = partner;
	counters->evictions++;
}

/*
 * Row access for consumers: slot order is preserved in both shapes
 * (sparse M-slot block before finalize, CSR range after).
 */
void
AtlCountersGetRow(const AtlBoundedCounters *counters, uint32 row,
				   const AtlSlot **slots, int *n_slots)
{
	Assert(row < counters->n_rows);

	if (counters->finalized)
	{
		int32		start = counters->row_off[row];
		int32		end = counters->row_off[row + 1];
		int			n = (int) (end - start);

		*slots = n > 0 ? &counters->slots[start] : NULL;
		*n_slots = n;
	}
	else
	{
		AtlRowBlock *rb = rowcounter_lookup(counters->rowhash, row);

		if (rb == NULL)
		{
			*slots = NULL;
			*n_slots = 0;
		}
		else
		{
			*slots = rb->slots;
			*n_slots = counters->m_slots;
		}
	}
}

static int
AtlCompareRowBlockPtr(const void *a, const void *b)
{
	const AtlRowBlock *ra = *(AtlRowBlock *const *) a;
	const AtlRowBlock *rb = *(AtlRowBlock *const *) b;

	if (ra->row < rb->row)
		return -1;
	if (ra->row > rb->row)
		return 1;
	return 0;
}

/* ----------------------------------------------------------------
 * AtlFinalizeCounters
 *
 * Fold the sparse trace-phase rows into the compact CSR consumed by
 * packing and refinement.
 *
 * Steps:
 *   1. collect the row blocks and sort them by row ID (hash iteration
 *      order must never leak into the result);
 *   2. count the non-empty slots (nnz) and non-empty rows;
 *   3. fill row_off[n_rows + 1] and, row by row, copy each row's
 *      non-empty slots in slot order into slots[nnz].
 *
 * The CSR keeps the exact contents and relative order of the dense
 * layout's non-empty slots per row, so every consumer (sequential
 * weight sums, top-K qsort input, fill statistics) sees the same
 * sequence it saw when reading the dense array.
 * ---------------------------------------------------------------- */
static void
AtlFinalizeCounters(AtlBoundedCounters *counters)
{
	AtlRowBlock **blocks;
	uint32		nblocks;
	rowcounter_iterator it;
	AtlRowBlock *rb;
	Size		nnz = 0;
	uint32		n_nonempty = 0;
	uint32		pos;
	int32	   *row_off;
	AtlSlot   *csr;
	Size		off = 0;

	if (counters->finalized)
		return;

	nblocks = counters->rowhash != NULL ? counters->rowhash->members : 0;
	blocks = (AtlRowBlock **)
		palloc((Size) Max(nblocks, 1) * sizeof(AtlRowBlock *));

	pos = 0;
	if (counters->rowhash != NULL)
	{
		rowcounter_start_iterate(counters->rowhash, &it);
		while ((rb = rowcounter_iterate(counters->rowhash, &it)) != NULL)
			blocks[pos++] = rb;
	}
	Assert(pos == nblocks);

	if (nblocks > 1)
		qsort(blocks, nblocks, sizeof(AtlRowBlock *),
			  AtlCompareRowBlockPtr);

	/* Pass 1: nnz and non-empty row count */
	for (uint32 i = 0; i < nblocks; i++)
	{
		AtlSlot   *slots = blocks[i]->slots;
		uint32		cnt = 0;

		for (int s = 0; s < counters->m_slots; s++)
			if (slots[s].partner != ATL_EMPTY_SLOT)
				cnt++;
		nnz += cnt;
		if (cnt > 0)
			n_nonempty++;
	}

	/* int32 offsets: nnz is bounded by the number of tuples times M,
	 * well inside int32 for every supported build size */
	if (nnz > (Size) PG_INT32_MAX)
		elog(ERROR, "ATL Phase 2: counter CSR needs %zu slots, more than "
			 "int32 offsets allow", nnz);

	row_off = (int32 *) palloc(((Size) counters->n_rows + 1) * sizeof(int32));
	csr = nnz > 0
		? (AtlSlot *) palloc(nnz * sizeof(AtlSlot))
		: NULL;

	/* Pass 2: row_off + slot copy, both in row/slot order */
	pos = 0;
	for (uint32 r = 0; r < counters->n_rows; r++)
	{
		row_off[r] = (int32) off;

		if (pos < nblocks && blocks[pos]->row == r)
		{
			AtlSlot   *slots = blocks[pos]->slots;

			for (int s = 0; s < counters->m_slots; s++)
			{
				if (slots[s].partner != ATL_EMPTY_SLOT)
					csr[off++] = slots[s];
			}
			pos++;
		}
	}
	row_off[counters->n_rows] = (int32) off;
	Assert(off == nnz);
	Assert(pos == nblocks);

	pfree(blocks);

	/* The sparse blocks are no longer needed */
	AtlFreeSparseRows(counters);

	counters->slots = csr;
	counters->row_off = row_off;
	counters->n_slots = (uint32) nnz;
	counters->n_nonempty_rows = n_nonempty;
	counters->used_slots = nnz;
	counters->finalized = true;

	elog(INFO, "ATL Phase 2: counters converted to CSR (n_rows=%u, "
		 "non_empty_rows=%u, slots=%u, row_off=%.1f MB + slots=%.1f MB)",
		 counters->n_rows, counters->n_nonempty_rows, counters->n_slots,
		 (double) (((Size) counters->n_rows + 1) * sizeof(int32))
		 / (1024.0 * 1024.0),
		 (double) (nnz * sizeof(AtlSlot)) / (1024.0 * 1024.0));
}

void
AtlFinalizeAccumulator(AtlAccumulator *acc)
{
	AtlFinalizeCounters(&acc->element_counters);
	AtlFinalizeCounters(&acc->neighbor_counters);
}

/* ----------------------------------------------------------------
 * AtlLogCountersStats
 *
 * Log per-type counter statistics after all traces are folded:
 * offers, evictions, and the average fill rate over all row slots.
 * ---------------------------------------------------------------- */
void
AtlLogCountersStats(const char *label, const AtlBoundedCounters *counters)
{
	Size		n_slots = (Size) counters->n_rows * counters->m_slots;
	uint64		used = counters->used_slots;

	/* used_slots is maintained by AtlOfferToCounters (one increment
	 * per free-slot insert, none on accumulation or eviction), so the
	 * fill percentage is identical to counting the dense array; after
	 * finalize it equals the CSR slot count. */
	Assert(counters->finalized ? used == counters->n_slots : true);

	elog(INFO, "ATL Phase 1: %s counters: offers=" UINT64_FORMAT
		 ", evictions=" UINT64_FORMAT ", fill=%.1f%% (M=%d)",
		 label, counters->offers, counters->evictions,
		 n_slots > 0 ? 100.0 * (double) used / (double) n_slots : 0.0,
		 counters->m_slots);
}

/* ----------------------------------------------------------------
 * AtlFoldTraceIntoCounters
 *
 * Fold one finished query trace into the bounded accumulators.
 *
 * For each pair of same-type entries within the sliding window W,
 * compute a time-decayed affinity contribution and offer it
 * symmetrically to both tuple rows: ElementTuple pairs accumulate
 * into the element counters and NeighborTuple pairs into the
 * neighbor counters in a single pass.
 * ---------------------------------------------------------------- */
void
AtlFoldTraceIntoCounters(AtlAccumulator *acc, AtlQueryTrace *trace)
{
	int			n = trace->nentries;
	AtlTraceEntry *entries = trace->entries;

	for (int i = 0; i < n; i++)
	{
		AtlTraceEntry *ei = &entries[i];
		uint8		type = ei->type;
		uint32		n_tuples = (type == ATL_TUPLE_ELEMENT)
			? (uint32) acc->n_elements : (uint32) acc->n_neighbors;

		{
			int			max_j = Min(i + acc->effective_window, n);
			uint32		ti = ei->tuple_id;

			for (int j = i + 1; j < max_j; j++)
			{
				AtlTraceEntry *ej = &entries[j];
				uint32		tj;
				float		decay;
				AtlBoundedCounters *counters;

				if (ej->type != type)
					continue;

				tj = ej->tuple_id;
				if (ti == tj)
					continue;

				/* Bounds check: ti, tj are used as row indices below */
				if (ti >= n_tuples || tj >= n_tuples)
					elog(ERROR, "ATL Phase 2: tuple_id out of range "
						 "(ti=%u, tj=%u, n_tuples=%d)",
						 ti, tj, (int) n_tuples);

				decay = expf(-(float) (j - i) / acc->effective_lambda);

				counters = (type == ATL_TUPLE_ELEMENT)
					? &acc->element_counters : &acc->neighbor_counters;

				/* Symmetric: both tuple rows see the contribution */
				AtlOfferToCounters(counters, ti, tj, decay);
				AtlOfferToCounters(counters, tj, ti, decay);
			}
		}
	}
}

/* ----------------------------------------------------------------
 * AtlInitAccumulatorCounters
 *
 * Counter-set initialization of the re-layout pipeline
 * (AtlRepackMain): resets the accumulator, records the tuple
 * counts, derives the fold parameters (window W, decay lambda) and
 * the per-type slot counts (m_e, m_n), and initializes both bounded
 * counter sets.  D9: only the sparse row hashes are allocated here;
 * a row's M slots are allocated on its first offer and packed into
 * the CSR by AtlFinalizeAccumulator after the trace.
 *
 * The caller is responsible for the n_tuples > 0 and S > 0 sanity
 * checks and for the memory budget check after this returns.
 * ---------------------------------------------------------------- */
void
AtlInitAccumulatorCounters(AtlAccumulator *acc, AtlConfig *config,
							int n_elements, int n_neighbors)
{
	int			top_affinity;
	int			m_e;
	int			m_n;

	acc->n_completed = 0;
	acc->n_elements = n_elements;
	acc->n_neighbors = n_neighbors;

	/* Decay parameters (0 = auto: W / 3), same defaults as Phase 2 */
	acc->effective_window = (config->window > 0) ? config->window : 100;
	acc->effective_lambda = (config->decay_lambda > 0.0)
		? (float) config->decay_lambda
		: (float) acc->effective_window / 3.0f;
	/* Guard against zero or denormal lambda → division by zero in expf(-delta/lambda) */
	if (acc->effective_lambda < FLT_MIN)
		acc->effective_lambda = (float) acc->effective_window / 3.0f;

	/*
	 * The two slot counts are split by tuple type: ElementTuple rows
	 * keep hnsw.atl_affinity_slots (m_e) because their counters run
	 * nearly full, while NeighborTuple rows use m_n =
	 * hnsw.atl_affinity_slots_neighbor (0 = auto: min(m_e,
	 * top_affinity + 4)) — measured on Glove100K the neighbor
	 * counters only fill ~3.7% of M=64 (~2.4 distinct partners per
	 * row), so 24 auto slots (still above top_affinity=20, hence no
	 * top-K truncation) cut that side from ~51 MB to ~19 MB.
	 *
	 * m_e itself defaults to auto: 0 resolves to ceil(1.6 × K) —
	 * enough headroom above K_affinity that the element counters
	 * rarely evict, clamped to [8, 1024].  With the default
	 * K_affinity=20 this gives M=32, the previously measured optimum.
	 */
	top_affinity = config->top_affinity;
	if (top_affinity <= 0)
		top_affinity = 20;
	m_e = (config->affinity_slots > 0)
		? config->affinity_slots
		: Max(8, Min(1024, (top_affinity * 8 + 4) / 5));
	m_n = (config->affinity_slots_neighbor > 0)
		? config->affinity_slots_neighbor
		: Min(m_e, top_affinity + 4);

	/*
	 * D9: the dense n_rows x M array is gone; the trace phase allocates
	 * only the rows that receive offers.  What must still fit in one
	 * palloc is the finalized int32 row_off array (4 bytes per row).
	 */
	if ((Size) n_elements + 1 > MaxAllocSize / sizeof(int32))
		elog(ERROR, "ATL Phase 1: element counter row table is too large "
			 "(n_tuples=%d)", n_elements);

	if ((Size) n_neighbors + 1 > MaxAllocSize / sizeof(int32))
		elog(ERROR, "ATL Phase 1: neighbor counter row table is too large "
			 "(n_tuples=%d)", n_neighbors);

	AtlInitCounters(&acc->element_counters, (uint32) n_elements, m_e);
	AtlInitCounters(&acc->neighbor_counters, (uint32) n_neighbors, m_n);

	elog(INFO, "ATL Phase 1: bounded counters allocated "
		 "(element rows=%d M=%d, neighbor rows=%d M=%d, %.1f MB / %.1f MB)",
		 n_elements, m_e, n_neighbors, m_n,
		 (double) ((Size) n_elements * (Size) m_e * sizeof(AtlSlot))
		 / (1024.0 * 1024.0),
		 (double) ((Size) n_neighbors * (Size) m_n * sizeof(AtlSlot))
		 / (1024.0 * 1024.0));
}

/* ----------------------------------------------------------------
 * AtlFreeAccumulator
 *
 * Free both bounded counter sets.  The accumulator itself is
 * typically stack-allocated by the caller.
 * ---------------------------------------------------------------- */
void
AtlFreeAccumulator(AtlAccumulator *acc)
{
	if (acc == NULL)
		return;

	AtlFreeCounters(&acc->element_counters);
	AtlFreeCounters(&acc->neighbor_counters);
}

/* ==================================================================
 * Dematerialized per-row top-K view
 *
 * The packing / refinement algorithms read a tuple's top-K partners
 * and point weight straight from its bounded Space-Saving counter
 * slots (AtlRowView below), so no temporary O(n * K) affinity
 * matrix is ever materialized.
 * ================================================================== */

/* ----------------------------------------------------------------
 * AtlExtractRowTopK
 *
 * Extract one tuple row's top-K (partner, weight) pairs directly
 * from its bounded Space-Saving counter slots into the caller's
 * scratch array.  The selection semantics:
 *
 *   - empty slots are skipped;
 *   - at most Min(top_affinity, n_rows - 1) entries are retained,
 *     chosen by the strict total order "weight descending, then
 *     partner ID ascending" (AtlCompareAffinityQuality), so ties at
 *     the capacity boundary break toward the smaller partner ID
 *     deterministically;
 *   - the result is returned in affinity-descending order (partner
 *     ID ascending on ties), the order compare_affinity_desc sorts by.
 *
 * Returns the number of entries written to scratch (0 .. capacity).
 *
 * scratch must have room for counters->m_slots entries: all non-empty
 * slots are collected and sorted before truncating to capacity.
 * ---------------------------------------------------------------- */
static uint32
AtlExtractRowTopK(const AtlBoundedCounters *counters, uint32 row,
				   int top_affinity, AtlAffinityEntry *scratch)
{
	const AtlSlot *slots;
	int			n_row_slots;
	uint32		capacity;
	uint32		n = 0;

	if (top_affinity <= 0)
		top_affinity = 20;
	capacity = (uint32) Min(top_affinity, (int) counters->n_rows - 1);

	if (capacity == 0)
		return 0;

	/* CSR range after finalize, sparse block (with empty slots) before */
	AtlCountersGetRow(counters, row, &slots, &n_row_slots);

	for (int s = 0; s < n_row_slots; s++)
	{
		if (slots[s].partner == ATL_EMPTY_SLOT)
			continue;

		scratch[n].tuple_id = slots[s].partner;
		scratch[n].affinity = slots[s].weight;
		n++;
	}

	if (n > 1)
		qsort(scratch, n, sizeof(AtlAffinityEntry), compare_affinity_desc);

	return Min(n, capacity);
}

/*
 * Per-row top-K cursor shared by packing and refinement.  SetRow
 * re-extracts the row from its counter slots (through the memo
 * below); lookups then address the current row's partners.
 */
typedef struct AtlRowView
{
	const AtlBoundedCounters *counters;
	int			top_affinity;		/* K per row */

	/* Extraction memo (see InitCounters).  The counters
	 * are immutable while a consumer runs, so cached rows can never
	 * go stale -- the memo only skips recomputation of a pure
	 * function and never changes any decision. */
	uint32		memo_len;			/* power of two */
	uint32		row_len;			/* entries per memo row:
									 * max(M, Min(K, n_rows - 1)) */
	AtlAffinityEntry *memo_ents;	/* memo_len x row_len entries */
	uint32	   *memo_tag;			/* row ID + 1; 0 = empty slot */
	uint32	   *memo_n;				/* cached entry counts */

	/* Current row state */
	const AtlAffinityEntry *entries;	/* top-K, affinity descending */
	uint32		n_entries;
}			AtlRowView;

/* Memo sizing cap: bounded constant memory, never proportional to N. */
#define ATL_ROWVIEW_MEMO_MAX_BYTES (1024 * 1024)
#define ATL_ROWVIEW_MEMO_MAX_ROWS 4096

static void
AtlRowViewInitCounters(AtlRowView *rv, const AtlBoundedCounters *counters,
						int top_affinity)
{
	uint32		capacity;

	if (top_affinity <= 0)
		top_affinity = 20;
	capacity = (uint32) Min(top_affinity, (int) counters->n_rows - 1);

	rv->counters = counters;
	rv->top_affinity = top_affinity;
	rv->entries = NULL;
	rv->n_entries = 0;

	/*
	 * AtlExtractRowTopK collects every non-empty slot of a row
	 * before truncating to capacity, so a memo row must cover a
	 * full row of M slots (M >= K in every sane configuration, but
	 * do not rely on it).
	 *
	 * Greedy packing re-scans the same ~scan_limit hot unplaced
	 * candidates for every page it forms; a small direct-mapped
	 * memo turns those repeat extractions into a tag check.  The
	 * memo is capped at a constant budget (and at n_rows for small
	 * tables), so it stays O(1) in the tuple count.
	 */
	rv->row_len = Max((uint32) counters->m_slots, capacity);

	if (rv->row_len == 0 || counters->n_rows == 0)
	{
		rv->memo_len = 0;
		rv->memo_ents = NULL;
		rv->memo_tag = NULL;
		rv->memo_n = NULL;
		return;
	}

	{
		Size		row_bytes = (Size) rv->row_len * sizeof(AtlAffinityEntry);
		uint32		max_rows = (uint32) Min((Size) ATL_ROWVIEW_MEMO_MAX_ROWS,
											ATL_ROWVIEW_MEMO_MAX_BYTES / row_bytes);
		uint32		memo_len = 1;

		max_rows = Min(max_rows, counters->n_rows);
		while (memo_len * 2 <= max_rows)
			memo_len *= 2;

		rv->memo_len = memo_len;
		rv->memo_ents = (AtlAffinityEntry *)
			palloc((Size) memo_len * row_bytes);
		rv->memo_tag = (uint32 *) palloc0((Size) memo_len * sizeof(uint32));
		rv->memo_n = (uint32 *) palloc((Size) memo_len * sizeof(uint32));
	}
}

/* Release the extraction memo. */
static void
AtlRowViewFinish(AtlRowView *rv)
{
	if (rv->memo_ents != NULL)
		pfree(rv->memo_ents);
	if (rv->memo_tag != NULL)
		pfree(rv->memo_tag);
	if (rv->memo_n != NULL)
		pfree(rv->memo_n);
	rv->memo_ents = NULL;
	rv->memo_tag = NULL;
	rv->memo_n = NULL;
	rv->memo_len = 0;
	rv->entries = NULL;
	rv->n_entries = 0;
}

/* Point the view at row t; subsequent lookups address t's partners.
 * The returned entry array stays valid until the next SetRow. */
static void
AtlRowViewSetRow(AtlRowView *rv, uint32 t)
{
	uint32		idx = t & (rv->memo_len - 1);
	AtlAffinityEntry *row_ents =
	&rv->memo_ents[(Size) idx * rv->row_len];

	if (rv->memo_tag[idx] != t + 1)
	{
		rv->memo_n[idx] = AtlExtractRowTopK(rv->counters, t,
											 rv->top_affinity, row_ents);
		rv->memo_tag[idx] = t + 1;
	}

	rv->entries = row_ents;
	rv->n_entries = rv->memo_n[idx];
}

/* ----------------------------------------------------------------
 * AtlRowViewLookup
 *
 * Look up A(t, partner) where t is the view's current row: the
 * partner's weight when it is in t's retained top-K, else 0.0f.
 * Entries are sorted by affinity descending, so this is an O(K)
 * linear scan.
 * ---------------------------------------------------------------- */
static float
AtlRowViewLookup(const AtlRowView *rv, uint32 partner)
{
	for (uint32 i = 0; i < rv->n_entries; i++)
	{
		if (rv->entries[i].tuple_id == partner)
			return rv->entries[i].affinity;
	}
	return 0.0f;
}

/*
 * point_weights[t] equivalent: the sum over the row's monitored
 * (non-empty) slots, accumulated in slot order.
 *
 * The accumulator is volatile because the build runs with
 * -fassociative-math, under which the compiler may reassociate (and
 * vectorize) a float reduction, changing the sum in its last ulp and
 * with it the sorted[] tie order in packing.  The volatile forces
 * the same sequential order in every build.
 */
static float
AtlRowViewRowWeight(const AtlRowView *rv, uint32 t)
{
	const AtlSlot *slots;
	int			n_row_slots;
	volatile float weight = 0.0f;

	/* CSR range after finalize, sparse block before; both preserve
	 * slot order, so the sequential sum is identical */
	AtlCountersGetRow(rv->counters, t, &slots, &n_row_slots);

	for (int s = 0; s < n_row_slots; s++)
	{
		if (slots[s].partner != ATL_EMPTY_SLOT)
			weight = weight + slots[s].weight;
	}
	return weight;
}

/* ==================================================================
 * Phase 3: Greedy Seed-and-Grow Packing
 *
 * Implements Algorithm 3 from the design document (Section 3.4):
 *   1. Sort all tuples by point_weight descending
 *   2. Iteratively select seed tuples (deterministic or softmax-sampled)
 *   3. Grow each page by greedily adding the candidate with the highest
 *      total affinity to current page members
 *   4. Remaining zero-affinity tuples each get their own page
 *
 * Output:
 *   page_assignment[t] = page_id for each tuple t
 *   pages[] = array of AtlPage pointers
 *   n_pages = total page count
 * ================================================================== */

/* Temporary struct for sorting tuples by point_weight */
typedef struct
{
	uint32		tuple_id;
	float		weight;
}			AtlWeightedTuple;

/*
 * Remaining tuples in sorted-position order.
 *
 * Positions [0, zero_start) are the positive-weight tuples and use an
 * array-backed doubly linked list (nodes are only removed, so it gives
 * O(1) access to the first tuple, O(L) traversal of the first L tuples,
 * and O(1) removal by position).
 *
 * Positions [zero_start, n_positions) are the zero-weight tail.  D8: they
 * get no list nodes at all -- their order in the list is simply the
 * ascending sorted position (the qsort result), minus the handful of
 * zero-weight tuples that were picked as softmax seeds before the zero
 * branch fired (tracked in zero_removed).  At 100M zero_start is ~0.4%
 * of N, so the per-node arrays shrink from 3 x N to 2 x zero_start; the
 * removal bitmap costs N-zero_start bits.
 */
typedef struct
{
	uint32		n_positions;	/* N: total sorted positions */
	uint32		head;			/* first live sorted position */
	uint32		zero_start;		/* first zero-weight sorted position */
	uint32	   *next;			/* [zero_start]: next live positive or
								 * ATL_NO_POSITION (tail follows) */
	uint32	   *prev;			/* [zero_start]: previous live positive */
	uint32	   *zero_removed;	/* bitmap of removed zero-tail positions */
	uint32		zero_removed_words; /* words in zero_removed */
	int			count;			/* live positions (positive + zero) */
}			AtlUnplacedList;

#define ATL_NO_POSITION PG_UINT32_MAX

/* Comparison function for sorting by weight descending */
static int
compare_weighted_desc(const void *a, const void *b)
{
	const AtlWeightedTuple *wa = (const AtlWeightedTuple *) a;
	const AtlWeightedTuple *wb = (const AtlWeightedTuple *) b;

	if (wa->weight > wb->weight)
		return -1;
	if (wa->weight < wb->weight)
		return 1;
	return 0;
}

/* Number of 32-bit words needed for n bits */
#define ATL_BITMAP_WORDS(n) \
	(((uint32) (n) + 31u) / 32u)

static inline bool
AtlZeroPositionRemoved(const AtlUnplacedList *unplaced, uint32 position)
{
	uint32		bit = position - unplaced->zero_start;

	return (unplaced->zero_removed[bit >> 5] & (1u << (bit & 31))) != 0;
}

/* First live zero-tail position at or after `position` (or NO_POSITION). */
static uint32
AtlFirstLiveZero(const AtlUnplacedList *unplaced, uint32 position)
{
	for (; position < unplaced->n_positions; position++)
	{
		if (!AtlZeroPositionRemoved(unplaced, position))
			return position;
	}
	return ATL_NO_POSITION;
}

/*
 * Next live sorted position after `position` (which must be live).
 * Crossing the end of the positive chain lands on the first live
 * zero-weight position, mirroring the single all-position list the
 * packer used before D8.
 */
static uint32
AtlUnplacedNext(const AtlUnplacedList *unplaced, uint32 position)
{
	if (position < unplaced->zero_start)
	{
		uint32		next = unplaced->next[position];

		if (next != ATL_NO_POSITION)
			return next;
		return AtlFirstLiveZero(unplaced, unplaced->zero_start);
	}

	for (uint32 p = position + 1; p < unplaced->n_positions; p++)
	{
		if (!AtlZeroPositionRemoved(unplaced, p))
			return p;
	}
	return ATL_NO_POSITION;
}

/* Remove one live sorted position from the unplaced set. */
static void
AtlRemoveUnplaced(AtlUnplacedList *unplaced, uint32 position)
{
	Assert(position < unplaced->n_positions);
	Assert(unplaced->count > 0);

	if (position < unplaced->zero_start)
	{
		uint32		prev = unplaced->prev[position];
		uint32		next = unplaced->next[position];

		if (prev == ATL_NO_POSITION)
			unplaced->head = (next != ATL_NO_POSITION)
				? next
				: AtlFirstLiveZero(unplaced, unplaced->zero_start);
		else
			unplaced->next[prev] = next;

		if (next != ATL_NO_POSITION)
			unplaced->prev[next] = prev;

		unplaced->next[position] = ATL_NO_POSITION;
		unplaced->prev[position] = ATL_NO_POSITION;
	}
	else
	{
		/*
		 * Zero-tail position picked as a softmax seed before the zero
		 * branch fired: no list nodes exist, only the removal bitmap.
		 */
		Assert(!AtlZeroPositionRemoved(unplaced, position));
		unplaced->zero_removed[(position - unplaced->zero_start) >> 5] |=
			(1u << ((position - unplaced->zero_start) & 31));
		if (unplaced->head == position)
			unplaced->head = AtlUnplacedNext(unplaced, position);
	}

	unplaced->count--;

	Assert((unplaced->count == 0) ==
		   (unplaced->head == ATL_NO_POSITION));
}

/* Grow the page-pointer array without overflowing int or Size. */
static void
AtlEnsurePageCapacity(AtlPage ***pages, int *capacity, int needed)
{
	Size		max_capacity = Min((Size) PG_INT32_MAX,
								   MaxAllocSize / sizeof(AtlPage *));
	Size		new_capacity;

	if (needed <= *capacity)
		return;
	if (needed < 0 || (Size) needed > max_capacity)
		elog(ERROR, "ATL Phase 3: too many output pages");

	if ((Size) *capacity > max_capacity / 2)
		new_capacity = max_capacity;
	else
		new_capacity = (Size) *capacity * 2;

	if (new_capacity < (Size) needed)
		new_capacity = needed;

	*pages = repalloc(*pages, new_capacity * sizeof(AtlPage *));
	*capacity = (int) new_capacity;
}

/* ----------------------------------------------------------------
 * softmax_sample (static helper)
 *
 * Given an array of (weight, tuple_id) pairs, softmax-sample one
 * where probability is proportional to exp(weight / temperature).
 *
 * Returns the index into the candidates array.
 * ---------------------------------------------------------------- */
static int
softmax_sample(AtlWeightedTuple *candidates, int n_cand, float temperature)
{
	float		total = 0.0f;
	float	   *probs;
	float		r;
	float		accum = 0.0f;

	if (n_cand <= 0)
		return 0;
	if (temperature <= 0.0f)
		temperature = 1.0f;

	probs = palloc(n_cand * sizeof(float));

	for (int i = 0; i < n_cand; i++)
	{
		probs[i] = expf(candidates[i].weight / temperature);
		total += probs[i];
	}

	if (total <= 0.0f)
	{
		/* All weights are zero -- pick uniformly */
		pfree(probs);
		return (int) (RandomDouble() * n_cand);
	}

	r = (float) RandomDouble() * total;
	for (int i = 0; i < n_cand; i++)
	{
		accum += probs[i];
		if (r <= accum)
		{
			pfree(probs);
			return i;
		}
	}

	pfree(probs);
	return n_cand - 1;
}

/* ==================================================================
 * Packing output arena
 *
 * Every packed page needs an AtlPage struct and a K-slot
 * tuple_ids array.  At realistic sizes (100K tuples pack into ~90K
 * pages per chain) the two pallocs per page cost more in allocator
 * chunk headers and size-class rounding than the payload itself,
 * so both are carved from big fixed-size blocks of
 * ATL_PACK_PAGES_PER_BLOCK pages each.  Blocks are palloc'd once
 * and never reallocated: every struct and tuple_ids slice stays at
 * a stable address for the packing's lifetime, which Phase 4 relies
 * on when page_add_tuple/page_remove_tuple rewrite tuple_ids in
 * place.  Block ownership travels with the result through the
 * arena handle: callers release the blocks with AtlFreePacking.
 * ================================================================== */
#define ATL_PACK_PAGES_PER_BLOCK 1024

/* One palloc'd block; the payload follows the MAXALIGNed header */
typedef struct AtlPackBlock
{
	struct AtlPackBlock *next;		/* list link walked by AtlFreePacking */
}			AtlPackBlock;

#define AtlPackBlockPayload(block) \
	((char *) (block) + MAXALIGN(sizeof(AtlPackBlock)))

struct AtlPackArena
{
	AtlPackBlock *page_blocks;		/* list of AtlPage payload blocks */
	AtlPage    *next_page;			/* next unused struct in the tail block */
	int			pages_left;		/* structs remaining in the tail block */
	AtlPackBlock *ids_blocks;		/* list of tuple_ids payload blocks */
	uint32	   *next_ids;			/* next unused K-slice in the tail block */
	int			ids_left;		/* K-slices remaining in the tail block */
	int			K;				/* tuple_ids slice size (page capacity) */
};

/* Carve a fresh block of payload bytes and push it onto *list. */
static AtlPackBlock *
AtlPackArenaNewBlock(AtlPackBlock **list, Size payload)
{
	AtlPackBlock *block = (AtlPackBlock *)
		palloc(MAXALIGN(sizeof(AtlPackBlock)) + payload);

	block->next = *list;
	*list = block;
	return block;
}

/* Next AtlPage struct, sliced off the tail page block. */
static AtlPage *
AtlPackArenaAllocPage(AtlPackArena *arena)
{
	if (arena->pages_left == 0)
	{
		AtlPackArenaNewBlock(&arena->page_blocks,
							  (Size) ATL_PACK_PAGES_PER_BLOCK
							  * sizeof(AtlPage));
		arena->next_page = (AtlPage *) AtlPackBlockPayload(arena->page_blocks);
		arena->pages_left = ATL_PACK_PAGES_PER_BLOCK;
	}

	arena->pages_left--;
	return arena->next_page++;
}

/* Next K-slot tuple_ids slice, cut from the tail ids block. */
static uint32 *
AtlPackArenaAllocIds(AtlPackArena *arena)
{
	Size		slice = (Size) arena->K * sizeof(uint32);
	uint32	   *ids;

	if (arena->ids_left == 0)
	{
		Size		per_block = ATL_PACK_PAGES_PER_BLOCK;

		/* Keep huge K within MaxAllocSize by shrinking the block */
		if (per_block > MaxAllocSize / slice)
			per_block = Max(1, MaxAllocSize / slice);

		AtlPackArenaNewBlock(&arena->ids_blocks, per_block * slice);
		arena->next_ids = (uint32 *) AtlPackBlockPayload(arena->ids_blocks);
		arena->ids_left = (int) per_block;
	}

	arena->ids_left--;
	ids = arena->next_ids;
	arena->next_ids += arena->K;
	return ids;
}

/* ----------------------------------------------------------------
 * Implicit zero-weight tail (D8)
 *
 * A page ID >= tail->page_base is a singleton page that was never
 * materialized: its only tuple is the one whose page_assignment[]
 * equals that page ID (implicit pages are numbered in ascending
 * tuple-ID order).  A refinement move into such a page materializes it
 * into a small open-addressing overlay keyed by page ID; the page then
 * holds its original tuple first and the moved-in tuples after it,
 * exactly like the old per-page allocation.
 * ---------------------------------------------------------------- */

#define ATL_OVERLAY_MIN_CAP 16

static inline uint32
AtlOverlayHash(uint32 key)
{
	/* Fibonacci hashing; page IDs are dense and sequential */
	return key * 2654435761u;
}

AtlPage *
AtlPackingTailPage(const AtlPackingTail *tail, AtlPage **pages, int page_id)
{
	uint32		key;
	uint32		mask;
	uint32		slot;

	Assert(tail != NULL);
	Assert(page_id >= 0 && page_id < tail->n_pages);

	if (page_id < tail->page_base)
		return pages[page_id];

	if (tail->overlay_cap == 0)
		return NULL;

	key = (uint32) page_id + 1;
	mask = (uint32) tail->overlay_cap - 1;
	slot = AtlOverlayHash(key) & mask;
	while (tail->overlay_keys[slot] != 0)
	{
		if (tail->overlay_keys[slot] == key)
			return tail->overlay_pages[slot];
		slot = (slot + 1) & mask;
	}
	return NULL;
}

static void
AtlOverlayInsert(AtlPackingTail *tail, int page_id, AtlPage *page)
{
	uint32		key = (uint32) page_id + 1;
	uint32		mask;
	uint32		slot;

	Assert(page_id >= tail->page_base && page_id < tail->n_pages);

	if (tail->overlay_cap == 0 ||
		(tail->n_overlays + 1) * 2 > tail->overlay_cap)
	{
		int			new_cap = (tail->overlay_cap == 0)
			? ATL_OVERLAY_MIN_CAP : tail->overlay_cap * 2;
		uint32	   *new_keys = palloc0((Size) new_cap * sizeof(uint32));
		AtlPage  **new_pages = palloc((Size) new_cap * sizeof(AtlPage *));

		for (int i = 0; i < tail->overlay_cap; i++)
		{
			uint32		old_key = tail->overlay_keys[i];

			if (old_key == 0)
				continue;
			mask = (uint32) new_cap - 1;
			slot = AtlOverlayHash(old_key) & mask;
			while (new_keys[slot] != 0)
				slot = (slot + 1) & mask;
			new_keys[slot] = old_key;
			new_pages[slot] = tail->overlay_pages[i];
		}

		if (tail->overlay_keys != NULL)
			pfree(tail->overlay_keys);
		if (tail->overlay_pages != NULL)
			pfree(tail->overlay_pages);
		tail->overlay_keys = new_keys;
		tail->overlay_pages = new_pages;
		tail->overlay_cap = new_cap;
	}

	mask = (uint32) tail->overlay_cap - 1;
	slot = AtlOverlayHash(key) & mask;
	while (tail->overlay_keys[slot] != 0)
	{
		Assert(tail->overlay_keys[slot] != key);
		slot = (slot + 1) & mask;
	}
	tail->overlay_keys[slot] = key;
	tail->overlay_pages[slot] = page;
	tail->n_overlays++;
}

AtlPage *
AtlPackingTailMaterialize(AtlPackingTail *tail, int page_id, uint32 tuple_id)
{
	AtlPage   *page;

	Assert(tail->arena != NULL);
	Assert(page_id >= tail->page_base && page_id < tail->n_pages);
	Assert(tail->overlay_cap == 0 ||
		   AtlPackingTailPage(tail, NULL, page_id) == NULL);

	page = AtlPackArenaAllocPage(tail->arena);
	page->page_id = page_id;
	page->n_tuples = 1;
	page->capacity = tail->capacity;
	page->tuple_ids = AtlPackArenaAllocIds(tail->arena);
	page->tuple_ids[0] = tuple_id;

	AtlOverlayInsert(tail, page_id, page);
	return page;
}

/* ----------------------------------------------------------------
 * AtlFreePacking
 *
 * Release packing output.  The page structs and their tuple_ids
 * arrays live inside arena blocks and are never freed per page;
 * only the page pointer array, the assignment array, the overlay
 * tables, and the arena blocks themselves go here.
 * ---------------------------------------------------------------- */
void
AtlFreePacking(AtlPage **pages, int *page_assignment,
				AtlPackArena *arena, AtlPackingTail *tail)
{
	AtlPackBlock *block;

	if (pages != NULL)
		pfree(pages);
	if (page_assignment != NULL)
		pfree(page_assignment);

	if (tail != NULL)
	{
		if (tail->overlay_keys != NULL)
			pfree(tail->overlay_keys);
		if (tail->overlay_pages != NULL)
			pfree(tail->overlay_pages);
		tail->overlay_keys = NULL;
		tail->overlay_pages = NULL;
		tail->overlay_cap = 0;
		tail->n_overlays = 0;
	}

	if (arena == NULL)
		return;

	block = arena->page_blocks;
	while (block != NULL)
	{
		AtlPackBlock *next = block->next;

		pfree(block);
		block = next;
	}

	block = arena->ids_blocks;
	while (block != NULL)
	{
		AtlPackBlock *next = block->next;

		pfree(block);
		block = next;
	}

	pfree(arena);
}

/* ----------------------------------------------------------------
 * AtlGreedyPackingInternal
 *
 * Greedy seed-and-grow packing over a row view (materialized matrix
 * rows or on-demand counter extraction -- see AtlRowView).  This is
 * the shared Phase 3 engine; the public matrix and counter entry
 * points below are thin wrappers.
 *
 * Algorithm:
 *   1. Sort all tuples by point_weight descending
 *      and link their sorted positions in an unplaced list.  Only the
 *      positive-weight prefix gets list nodes; the zero-weight suffix
 *      is an implicit ascending tail (D8).
 *   2. While unplaced tuples remain:
 *      a. If the max remaining weight <= 0, place each remaining
 *         tuple in its own singleton page and stop.  Those pages are
 *         left implicit (D8): page IDs follow ascending tuple ID, and
 *         a page ID >= out_tail->page_base stands for the singleton of
 *         the tuple whose page_assignment[] equals it.
 *      b. Select seed: either deterministic (first unplaced = max
 *         weight) or softmax-sampled from top seed_softmax candidates.
 *      c. Create a new page with the seed.
 *      d. Grow the page: enumerate the top candidates from the
 *         unplaced list (limit = 10*K or sqrt(unplaced)) and greedily
 *         add the one with highest sum-of-affinity to page members.
 *      e. Finalize the page.
 *   3. Output page_assignment[], pages[], n_pages and the tail
 *      descriptor.
 *
 * Page structs and tuple_ids arrays are carved from the arena (see
 * above), not palloc'd per page.
 *
 * Parameters:
 *   rv              - Row view (per-tuple top-K + point weights)
 *   N               - Tuple count of this side
 *   K               - Page capacity (max tuples per page)
 *   seed_softmax    - Softmax window for seed selection
 *                     0 = always pick max-weight unplaced tuple
 *   out_page_assignment - Output: page_assignment[t] = page_id
 *   out_pages       - Output: array of materialized AtlPage pointers
 *                     (length out_tail->page_base)
 *   out_n_pages     - Output: total logical page count (incl. implicit)
 *   out_arena       - Output: arena owning the pages' storage
 *                     (NULL when N == 0)
 *   out_tail        - Output: implicit-tail descriptor (page_base,
 *                     total page count, overlay state)
 * ---------------------------------------------------------------- */
static void
AtlGreedyPackingInternal(AtlRowView *rv, uint32 N, int K, int seed_softmax,
						  int **out_page_assignment, AtlPage ***out_pages,
						  int *out_n_pages, AtlPackArena **out_arena,
						  AtlPackingTail *out_tail)
{
	AtlWeightedTuple *sorted;
	AtlUnplacedList unplaced;
	int			n_pages = 0;
	int			page_base = -1;
	uint32		z0 = 0;
	AtlPage  **pages;
	int		   *page_assignment;
	int			pages_capacity = 64;
	AtlPackArena *arena;

	memset(out_tail, 0, sizeof(*out_tail));

	if (N == 0)
	{
		*out_page_assignment = NULL;
		*out_pages = NULL;
		*out_n_pages = 0;
		*out_arena = NULL;
		return;
	}
	if (K <= 0)
		elog(ERROR, "ATL Phase 3: page capacity must be positive (K=%d)", K);
	if ((Size) N > MaxAllocSize / sizeof(AtlWeightedTuple) ||
		(Size) N > MaxAllocSize / sizeof(uint32) ||
		(Size) N > MaxAllocSize / sizeof(int) ||
		(Size) K > MaxAllocSize / sizeof(uint32))
		elog(ERROR, "ATL Phase 3: packing allocation is too large "
			 "(n_tuples=%u, K=%d)", N, K);

	/* ---- Step 1: Sort all tuples by point_weight descending ---- */
	sorted = palloc(N * sizeof(AtlWeightedTuple));
	for (uint32 i = 0; i < N; i++)
	{
		sorted[i].tuple_id = i;
		sorted[i].weight = AtlRowViewRowWeight(rv, i);
	}
	qsort(sorted, N, sizeof(AtlWeightedTuple), compare_weighted_desc);

	/*
	 * First zero-weight sorted position.  Weights are sums of positive
	 * expf() decay terms, so a row's weight is zero exactly when it has
	 * no monitored slot; qsort's descending order puts all of them in
	 * sorted[z0..N).  D8: only sorted[0..z0) needs unplaced list nodes.
	 */
	z0 = 0;
	while (z0 < N && sorted[z0].weight > 0.0f)
		z0++;

	/* ---- Step 2: Link positive sorted positions; zero tail implicit ---- */
	unplaced.n_positions = N;
	unplaced.zero_start = z0;
	unplaced.zero_removed_words = ATL_BITMAP_WORDS(N - z0);
	unplaced.next = (z0 > 0) ? palloc((Size) z0 * sizeof(uint32)) : NULL;
	unplaced.prev = (z0 > 0) ? palloc((Size) z0 * sizeof(uint32)) : NULL;
	unplaced.zero_removed = (N > z0)
		? palloc0((Size) unplaced.zero_removed_words * sizeof(uint32))
		: NULL;
	unplaced.count = (int) N;
	unplaced.head = (z0 > 0) ? 0 : z0;

	for (uint32 i = 0; i < z0; i++)
	{
		unplaced.prev[i] = (i == 0) ? ATL_NO_POSITION : i - 1;
		unplaced.next[i] = (i + 1 == z0) ? ATL_NO_POSITION : i + 1;
	}

	/* ---- Allocate output arrays and the packing arena ---- */
	page_assignment = palloc(N * sizeof(int));
	for (uint32 i = 0; i < N; i++)
		page_assignment[i] = -1;

	pages = palloc(pages_capacity * sizeof(AtlPage *));

	arena = (AtlPackArena *) palloc0(sizeof(AtlPackArena));
	arena->K = K;

	/* ---- Main loop: seed-and-grow ---- */
	while (unplaced.count > 0)
	{
		AtlPage   *page;
		int			scan_limit;
		uint32		best_candidate_position;
		float		best_score;

		/* --------------------------------------------------------
		 * Check if all remaining tuples have zero/negative affinity.
		 * If so, place each in its own singleton page and exit the
		 * main loop — Section 3.4 Step 3.
		 * -------------------------------------------------------- */
		{
			uint32		first_unplaced = unplaced.head;

			if (first_unplaced != ATL_NO_POSITION &&
				sorted[first_unplaced].weight <= 0.0f)
			{
				/*
				 * D8: every remaining tuple has zero weight.  The old code
				 * gave each one a singleton AtlPage plus a K-slot
				 * tuple_ids array; at 100M that is 99.6% of all pages and
				 * the bulk of the packing arena.  Page IDs still follow
				 * ascending tuple ID -- the exact order the old zero-weight
				 * loop produced -- but the pages stay implicit: a page ID
				 * >= out_tail->page_base denotes the singleton of the tuple
				 * t whose page_assignment[t] equals that ID.
				 */
				int			n_assigned = 0;

				page_base = n_pages;
				for (uint32 i = 0; i < N; i++)
				{
					if (page_assignment[i] < 0)
					{
						page_assignment[i] = n_pages++;
						n_assigned++;
					}
				}
				Assert(n_assigned == unplaced.count);
				Assert(page_base + n_assigned == n_pages);
				unplaced.count = 0;
				break;
			}
		}

		/* === Seed Selection (§3.4 Step 2a) === */
		{
			uint32		seed_id;
			uint32		seed_position;

			if (seed_softmax > 0 && unplaced.count > 1)
			{
				/* Softmax-sample from top seed_softmax unplaced */
				int			n_cand = Min(seed_softmax, unplaced.count);
				AtlWeightedTuple *candidates;
				uint32	   *cand_positions;
				uint32		position = unplaced.head;
				int			selected;

				candidates = palloc(n_cand * sizeof(AtlWeightedTuple));
				cand_positions = palloc(n_cand * sizeof(uint32));

				for (int ci = 0; ci < n_cand; ci++)
				{
					Assert(position != ATL_NO_POSITION);
					candidates[ci] = sorted[position];
					cand_positions[ci] = position;
					position = AtlUnplacedNext(&unplaced, position);
				}

				selected = softmax_sample(candidates, n_cand, 1.0f);
				seed_id = candidates[selected].tuple_id;
				seed_position = cand_positions[selected];
				pfree(candidates);
				pfree(cand_positions);
			}
			else
			{
				/* Deterministic: pick first unplaced (max weight) */
				if (unplaced.head == ATL_NO_POSITION)
					break;	/* safety: all placed */

				seed_position = unplaced.head;
				seed_id = sorted[seed_position].tuple_id;
			}

			/* Create new page with seed (§3.4 Step 2b) */
			page = AtlPackArenaAllocPage(arena);
			page->page_id = n_pages;
			page->n_tuples = 1;
			page->capacity = K;
			page->tuple_ids = AtlPackArenaAllocIds(arena);
			page->tuple_ids[0] = seed_id;
			AtlRemoveUnplaced(&unplaced, seed_position);
		}

		/* === Grow Page (§3.4 Step 2c) === */
		while (page->n_tuples < K && unplaced.count > 0)
		{
			int			base_limit = Max(K, (int) sqrt((double) unplaced.count));

			scan_limit = (int) Min((int64) 10 * K, (int64) base_limit);

			best_score = 0.0f;
			best_candidate_position = ATL_NO_POSITION;

			/* Enumerate the top scan_limit live sorted positions. */
			{
				int			scanned = 0;
				uint32		position = unplaced.head;

				while (position != ATL_NO_POSITION && scanned < scan_limit)
				{
					uint32		candidate_position = position;
					uint32		cand_id = sorted[candidate_position].tuple_id;

					position = AtlUnplacedNext(&unplaced, candidate_position);
					scanned++;

					if (best_score > 0.0f &&
						sorted[candidate_position].weight == 0.0f)
					{
						/*
						 * Heuristic: if we already found a positive
						 * affinity candidate, skip zero-weight tuples
						 * as they cannot contribute positive affinity.
						 */
						continue;
					}

					{
						float		score = 0.0f;

						/* Extract the candidate's top-K once, then
						 * answer every member lookup from it */
						AtlRowViewSetRow(rv, cand_id);

						for (int m = 0; m < page->n_tuples; m++)
						{
							score += AtlRowViewLookup(rv,
													   page->tuple_ids[m]);
						}

						if (score > best_score)
						{
							best_score = score;
							best_candidate_position = candidate_position;
						}
					}
				}
			}

			/* If no candidate has positive affinity, stop growing */
			if (best_candidate_position == ATL_NO_POSITION)
				break;

			/* Add best candidate to page (§3.4 Step 2c cont.) */
			{
				uint32		cand_id = sorted[best_candidate_position].tuple_id;

				page->tuple_ids[page->n_tuples++] = cand_id;
				AtlRemoveUnplaced(&unplaced, best_candidate_position);
			}
		}

		/* === Finalize Page (§3.4 Step 2d) === */
		AtlEnsurePageCapacity(&pages, &pages_capacity, n_pages + 1);
		pages[n_pages] = page;

		for (int m = 0; m < page->n_tuples; m++)
			page_assignment[page->tuple_ids[m]] = n_pages;

		n_pages++;
	}

	*out_page_assignment = page_assignment;
	*out_pages = pages;
	*out_n_pages = n_pages;
	*out_arena = arena;

	out_tail->page_base = (page_base >= 0) ? page_base : n_pages;
	out_tail->n_pages = n_pages;
	out_tail->capacity = K;
	out_tail->arena = arena;

	pfree(sorted);
	if (unplaced.next != NULL)
		pfree(unplaced.next);
	if (unplaced.prev != NULL)
		pfree(unplaced.prev);
	if (unplaced.zero_removed != NULL)
		pfree(unplaced.zero_removed);
}

/* ----------------------------------------------------------------
 * AtlGreedyPackingFromCounters
 *
 * Phase 3 entry point over the bounded Space-Saving counters (the
 * P2 repack pipeline's route): every tuple's top-K partners and
 * point weight are computed on demand from its M counter slots, so
 * no affinity matrix is ever materialized.  Retained entries are
 * selected by weight, ties by the smaller partner ID; the only extra
 * memory is the row view's constant-budget extraction memo (see
 * AtlRowView), released before returning.
 * ---------------------------------------------------------------- */
void
AtlGreedyPackingFromCounters(const AtlBoundedCounters *counters,
							  int top_affinity, int K, int seed_softmax,
							  int **out_page_assignment, AtlPage ***out_pages,
							  int *out_n_pages, AtlPackArena **out_arena,
							  AtlPackingTail *out_tail)
{
	AtlRowView rv;

	AtlRowViewInitCounters(&rv, counters, top_affinity);
	AtlGreedyPackingInternal(&rv, counters->n_rows, K, seed_softmax,
							  out_page_assignment, out_pages,
							  out_n_pages, out_arena, out_tail);
	AtlRowViewFinish(&rv);
}

/* ----------------------------------------------------------------
 * AtlFlattenPacking
 *
 * Emit a packing result in page-major write order.  Materialized pages
 * are copied in page-ID order; implicit zero-weight pages (D8) follow
 * in ascending page ID, which is also ascending tuple ID, so one
 * monotone sweep over page_assignment[] recovers them without storing
 * their IDs.  Pages materialized by refinement into the overlay are
 * emitted from their tuple_ids[] like any other materialized page.
 * ---------------------------------------------------------------- */
void
AtlFlattenPacking(AtlPage **pages, const AtlPackingTail *tail,
				   const int *P, uint32 n_tuples, const char *label,
				   uint32 *order)
{
	uint32		idx = 0;
	uint32		cursor = 0;

	for (int p = 0; p < tail->page_base; p++)
	{
		AtlPage   *page = pages[p];

		for (int m = 0; m < page->n_tuples; m++)
			order[idx++] = page->tuple_ids[m];
	}

	for (int p = tail->page_base; p < tail->n_pages; p++)
	{
		AtlPage   *page = AtlPackingTailPage(tail, pages, p);

		if (page != NULL)
		{
			for (int m = 0; m < page->n_tuples; m++)
				order[idx++] = page->tuple_ids[m];
			continue;
		}

		while (cursor < n_tuples && P[cursor] != p)
			cursor++;

		if (cursor >= n_tuples)
			elog(ERROR, "ATL repack: %s packing placed %u of %u tuples",
				 label, idx, n_tuples);

		order[idx++] = cursor;
	}

	if (idx != n_tuples)
		elog(ERROR, "ATL repack: %s packing placed %u of %u tuples",
			 label, idx, n_tuples);
}

/* ==================================================================
 * Phase 4: Iterative BNF-style Refinement (§3.5, Algorithm 4)
 *
 * After greedy packing, each tuple is in a page with some set of
 * partners.  Phase 4 iteratively examines each tuple and considers
 * moving it to a better page — i.e., a page that contains more of
 * its affinity partners — using BNF-style (Best-Neighbor-First)
 * single-tuple moves.
 *
 * Algorithm (simplified):
 *   for iter = 1 to max_iterations:
 *     for each tuple t:
 *       current_score = sum affinities with current page members
 *       best_page = current_page, best_gain = 0
 *       for each candidate page p (where t has affinity partners
 *            AND has space):
 *         new_score = sum affinities with page p members
 *         gain = new_score - current_score
 *         if gain > best_gain: best_page = p, best_gain = gain
 *       if best_page != current_page: move t
 *     if no moves: converged
 *
 * Simplifications (per task spec):
 *   1. Only consider pages where t's affinity partners reside
 *      (candidate pages come straight from t's own top-K row -- the
 *      page->partners inverted index of the original design was built
 *      every iteration but never queried, so it is gone)
 *   2. Sequential processing (no shuffle)
 *   3. Early termination when n_moves == 0
 * ================================================================== */

/* ----------------------------------------------------------------
 * Page helper: remove a tuple from a page's tuple_ids array.
 * Shifts subsequent elements down to close the gap.
 * ---------------------------------------------------------------- */
static void
page_remove_tuple(AtlPage *page, uint32 tuple_id)
{
	int			idx = -1;

	for (int i = 0; i < page->n_tuples; i++)
	{
		if (page->tuple_ids[i] == tuple_id)
		{
			idx = i;
			break;
		}
	}

	if (idx < 0)
		return;					/* not found */

	for (int i = idx; i < page->n_tuples - 1; i++)
		page->tuple_ids[i] = page->tuple_ids[i + 1];

	page->n_tuples--;
}

/* ----------------------------------------------------------------
 * Page helper: add a tuple to a page's tuple_ids array.
 * Requires page->n_tuples < page->capacity (caller must check).
 * ---------------------------------------------------------------- */
static void
page_add_tuple(AtlPage *page, uint32 tuple_id)
{
	if (page->n_tuples >= page->capacity)
		elog(ERROR, "ATL Phase 4: page %d is full (n_tuples=%d, capacity=%d)",
			 page->page_id, page->n_tuples, page->capacity);

	page->tuple_ids[page->n_tuples++] = tuple_id;
}

/* ----------------------------------------------------------------
 * AtlIterativeRefinementInternal
 *
 * Main Phase 4 engine over a row view.  Iteratively examines each
 * tuple and considers moving it to a page with stronger total
 * affinity.
 *
 * Simplifications per the task specification:
 *   - Candidate pages: only pages where t has at least one affinity
 *     partner (determined by scanning t's top-K row), plus pages
 *     with empty slots (not full).  No pair-exchange between full
 *     pages.
 *   - Sequential processing: tuples are processed in order 0..N-1.
 *   - Convergence: stops when n_moves == 0.
 *
 * The page->partners inverted index of the original design was
 * rebuilt every iteration but never actually queried (candidate
 * pages always came from t's own row), so it is gone entirely.
 * ---------------------------------------------------------------- */

/*
 * D8 hot-path page lookup: materialized pages (the overwhelming
 * majority) are a plain array index, so keep the overlay/function
 * call out of the per-entry refinement loop.
 */
static inline AtlPage *
AtlRefinePage(AtlPage **pages, const AtlPackingTail *tail, int page_id)
{
	if (page_id < tail->page_base)
		return pages[page_id];
	return AtlPackingTailPage(tail, pages, page_id);
}

static void
AtlIterativeRefinementInternal(AtlRowView *rv, int *P, AtlPage **pages,
								AtlPackingTail *tail, int n_tuples,
								int max_iterations, int K)
{
	int			n_pages = tail->n_pages;

	if (n_tuples <= 0 || n_pages <= 0 || max_iterations <= 0)
		return;

	elog(INFO, "ATL Phase 4: starting iterative refinement "
		 "(max_iter=%d, n_tuples=%d, n_pages=%d, K=%d)",
		 max_iterations, n_tuples, n_pages, K);

	for (int iter = 0; iter < max_iterations; iter++)
	{
		int			n_moves = 0;
		uint32	   *page_seen_gen;
		uint32		gen;

		/*
		 * Generation counter for O(1) per-tuple dedup of candidate
		 * pages.  Allocated once per iteration, avoids memset of a
		 * potentially large array.
		 */
		page_seen_gen = palloc0(n_pages * sizeof(uint32));
		gen = 1;

		/* Process each tuple sequentially */
		for (uint32 t = 0; t < (uint32) n_tuples; t++)
		{
			int			current_page = P[t];
			float		current_score = 0.0f;
			AtlPage   *cur_page;
			int			best_page;
			float		best_gain;
			uint32		best_anchor = PG_UINT32_MAX;

			if (current_page < 0 || current_page >= n_pages)
				continue;

			cur_page = AtlRefinePage(pages, tail, current_page);

			/*
			 * D8: an implicit page only ever holds a zero-weight tuple,
			 * which has no affinity row.  The old code computed a zero
			 * current score, found no candidate pages, and never moved
			 * it; skipping the tuple is identical (I4).
			 */
			if (cur_page == NULL)
				continue;

			/* Sanity: tuple must be in its recorded page */
			{
				bool		found = false;

				for (int m = 0; m < cur_page->n_tuples; m++)
				{
					if (cur_page->tuple_ids[m] == t)
					{
						found = true;
						break;
					}
				}
				if (!found)
					continue;
			}

			/*
			 * Extract t's top-K once: both the current-score sum and
			 * all candidate-page lookups below address t's partners.
			 */
			AtlRowViewSetRow(rv, t);

			/* Compute current score */
			for (int m = 0; m < cur_page->n_tuples; m++)
			{
				uint32		u = cur_page->tuple_ids[m];

				if (u != t)
					current_score += AtlRowViewLookup(rv, u);
			}

			best_page = current_page;
			best_gain = 0.0f;

			/* Scan t's affinity entries to find candidate pages */
			for (uint32 k = 0; k < rv->n_entries; k++)
			{
				uint32		partner = rv->entries[k].tuple_id;
				int			pp = P[partner];
				AtlPage   *cand_page;

				if (pp < 0 || pp == current_page || pp >= n_pages)
					continue;

				/* Dedup: already considered this page for this tuple */
				if (page_seen_gen[pp] == gen)
					continue;
				page_seen_gen[pp] = gen;

				cand_page = AtlRefinePage(pages, tail, pp);

				if (cand_page == NULL)
				{
					float		new_score;
					float		gain;

					/*
					 * Implicit singleton page: its only tuple is the
					 * partner (implicit pages are numbered by tuple ID).
					 * Unreachable with the symmetric offer fold -- a
					 * positive-weight tuple's partner always has a
					 * non-empty counter row -- but keep the move
					 * semantics exact.
					 */
					if (K <= 1)
						continue;

					new_score = AtlRowViewLookup(rv, partner);
					gain = new_score - current_score;

					if (gain > best_gain)
					{
						best_gain = gain;
						best_page = pp;
						best_anchor = partner;
					}
					continue;
				}

				/* Skip full pages */
				if (cand_page->n_tuples >= K)
					continue;

				/* Compute new score */
				{
					float		new_score = 0.0f;
					float		gain;

					for (int m = 0; m < cand_page->n_tuples; m++)
						new_score += AtlRowViewLookup(rv,
													   cand_page->tuple_ids[m]);

					gain = new_score - current_score;

					if (gain > best_gain)
					{
						best_gain = gain;
						best_page = pp;
					}
				}
			}

			gen++;

			/* Move if beneficial */
			if (best_page != current_page)
			{
				AtlPage   *best;

				page_remove_tuple(cur_page, t);

				if (best_page < tail->page_base)
					best = pages[best_page];
				else
				{
					best = AtlRefinePage(pages, tail, best_page);
					if (best == NULL)
						best = AtlPackingTailMaterialize(tail, best_page,
														  best_anchor);
				}

				page_add_tuple(best, t);
				P[t] = best_page;
				n_moves++;
			}
		}

		pfree(page_seen_gen);

		elog(INFO, "ATL Phase 4: iteration %d/%d, n_moves=%d",
			 iter + 1, max_iterations, n_moves);

		if (n_moves == 0)
		{
			elog(INFO, "ATL Phase 4: converged after %d iterations",
				 iter + 1);
			break;
		}
	}
}

/* ----------------------------------------------------------------
 * AtlIterativeRefinementFromCounters
 *
 * Phase 4 entry point over the bounded Space-Saving counters (the
 * P2 repack pipeline's route): each tuple's top-K partner list is
 * re-extracted from its counter slots exactly once per tuple per
 * iteration (AtlRowViewSetRow), and all move-evaluation lookups
 * answer from that extraction.  No affinity matrix is materialized;
 * the only extra memory is the row view's constant-budget
 * extraction memo, released before returning.
 * ---------------------------------------------------------------- */
void
AtlIterativeRefinementFromCounters(const AtlBoundedCounters *counters,
									int top_affinity, int *P, AtlPage **pages,
									AtlPackingTail *tail, int n_tuples,
									int max_iterations, int K)
{
	AtlRowView rv;

	AtlRowViewInitCounters(&rv, counters, top_affinity);
	AtlIterativeRefinementInternal(&rv, P, pages, tail, n_tuples,
									max_iterations, K);
	AtlRowViewFinish(&rv);
}

/* ----------------------------------------------------------------
 * AtlPopulateConfig
 *
 * Populate an AtlConfig struct from GUC variables.
 * Called by the re-layout pipeline to snapshot GUC values at build
 * start time.
 * ---------------------------------------------------------------- */
void
AtlPopulateConfig(AtlConfig *cfg)
{
	cfg->sample_queries = atl_sample_queries;
	cfg->ef_search = atl_ef_search;
	cfg->window = atl_window;
	cfg->top_affinity = atl_top_affinity;
	cfg->refine_iterations = atl_refine_iterations;
	cfg->decay_lambda = atl_decay_lambda;
	cfg->seed_softmax = atl_seed_softmax;
	cfg->max_memory_mb = atl_max_memory;
	cfg->affinity_slots = atl_affinity_slots;
	cfg->affinity_slots_neighbor = atl_affinity_slots_neighbor;
}
